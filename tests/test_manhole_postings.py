from dataclasses import replace
import math

from gridmark.manhole_postings.postings import expand_aliases, rarity_weight, query_terms
from gridmark.manhole_postings.service import compile_index, retrieve
from gridmark.model import ContractError, Request, record
from tests.fixture import Base, QUERY, REGISTRY, SAMPLE


class _View:
    """与 Snapshot 同形状的轻量视图，供只依赖 rows/index/policy 的检索使用。"""

    def __init__(self, rows, index, policy, version=1):
        self.rows = rows
        self.index = index
        self.policy = policy
        self.version = version


class TestRetrieval(Base):
    def test_query_hits_curated_seed(self):
        self.publish()
        view = self.desk.catalog.read()
        hits = retrieve(view, Request.parse(QUERY))
        self.assertIn('first', {entry.key for entry in hits})
        self.assertTrue(all(hit.relevance > 0 for hit in hits))

    def test_empty_request_distinct_from_dirty_row(self):  # TRAP-43
        self.publish()
        self.assertEqual(retrieve(self.desk.catalog.read(), Request('', 12000)), [])

    def test_index_never_scores_unavailable_keys(self):
        self.publish()
        state = self.desk.catalog.read()
        hidden = replace(state, rows={'first': state.rows['first']})
        hits = retrieve(hidden, Request.parse(QUERY))
        self.assertEqual([hit.key for hit in hits], ['first'])

    def test_dictionary_cycle_keeps_active_generation(self):
        self.publish()
        with self.assertRaisesRegex(ContractError, 'ALIAS_CYCLE'):
            self.desk.catalog.promote({'expected_epoch': 1, 'policy': {'aliases': {'x': 'y', 'y': 'x'}}})
        self.assertEqual(self.desk.catalog.read().version, 1)

    def test_order_of_index_input_preserves_scores(self):
        self.publish()
        baseline = self.desk.catalog.read()
        shuffled = dict(reversed(list(baseline.rows.items())))
        rebuilt = compile_index(shuffled, baseline.policy, {}, set(shuffled))
        query = Request.parse(QUERY)
        define = lambda entries: {hit.key: round(hit.relevance, 12) for hit in entries}
        self.assertEqual(define(retrieve(baseline, query)),
                         define(retrieve(replace(baseline, index=rebuilt), query)))

    def test_upstream_dictionary_replacement(self):  # TRAP-54
        self.publish()
        before = self.desk.catalog.read()
        query = Request.parse(QUERY)
        self.assertTrue(retrieve(before, query))
        self.desk.catalog.promote({'expected_epoch': 1,
                                   'policy': {'aliases': {QUERY['query']: 'unmatched query'}}})
        after = self.desk.catalog.read()
        self.assertEqual(after.version, 2)
        self.assertEqual(retrieve(after, replace(query, facets={})), [])

    def test_delta_matches_full_snapshot(self):  # TRAP-53
        self.publish()
        start = self.desk.catalog.read()
        self.desk.catalog.promote({'expected_epoch': 1, 'remove': [{'key': 'first', 'revision': 2}]})
        current = self.desk.catalog.read()
        rebased = compile_index(current.rows, current.policy, {}, set(current.rows))
        self.assertEqual(current.index, rebased)
        self.assertIn('first', start.index['lengths'])
        self.assertNotIn('first', current.index['lengths'])
        self.assertFalse(any('first' in posting for posting in current.index['postings'].values()))


class TestEmbeddedAliasExpansion(Base):
    def setUp(self):
        super().setUp()
        self.publish()
        self.snapshot = self.desk.catalog.read()

    def test_alias_expands_inside_composite_query(self):
        request = Request.parse({**QUERY, 'query': '东巷老井复测', 'request_id': 'composite'})
        terms = query_terms(self.snapshot.index, request)
        # 老井别名被展开为东街管沟的双字词，而不是保留“东巷/巷老/老井”。
        self.assertIn('东街', terms)
        self.assertIn('管沟', terms)
        self.assertNotIn('东巷', terms)
        hits = retrieve(self.snapshot, request)
        self.assertTrue(hits)
        posting = next(item for item in hits[0].evidence if item['type'] == 'posting')
        self.assertEqual(posting['wanted'], len(terms))
        self.assertGreaterEqual(posting['covered'], max(1, (len(terms)+1)//2))

    def test_expansion_uses_longest_leftmost_alias(self):
        aliases = {'abc': 'zz', 'ab': 'xy'}
        self.assertEqual(expand_aliases('abcx', aliases), 'zzx')
        self.assertEqual(expand_aliases('普通短语', aliases), '普通短语')

    def test_unexpanded_alias_misses_index(self):
        request = Request.parse({**QUERY, 'query': '东巷老井复测', 'request_id': 'composite'})
        stripped = replace(self.snapshot, policy={**self.snapshot.policy, 'aliases': {}},
                           index={**self.snapshot.index, 'aliases': {}})
        self.assertEqual(retrieve(stripped, request), [])

    def test_majority_term_gate_rejects_weak_composite(self):
        # 展开后 8 个词只有 3 个命中，过半数门槛（4）拒绝该候选。
        request = Request.parse({**QUERY, 'query': '核查东巷老井停工段', 'request_id': 'weak'})
        self.assertEqual(retrieve(self.snapshot, request), [])


class TestTinyVisibleSetSmoothing(Base):
    def test_rarity_never_collapses_to_zero_on_single_visible_row(self):
        collapsed = rarity_weight(1, 1)  # 旧公式 log1p(0.5/1.5)=0
        self.assertGreater(collapsed, 0.5)
        self.assertAlmostEqual(collapsed, rarity_weight(1, 1))  # 纯函数，相同输入可复现

    def test_smoothing_fades_out_for_large_visible_sets(self):
        # 大可见集上收缩权重趋近于零，外部（非极小集）得分不受先验影响。
        self.assertLess(rarity_weight(10000, 10000), 0.002)
        rare = rarity_weight(10000, 0)
        self.assertGreater(rare, 7.0)

    def test_single_visible_row_still_scores_above_floor(self):
        self.publish()
        state = self.desk.catalog.read()
        only = replace(state, rows={'first': state.rows['first']})
        hits = retrieve(only, Request.parse(QUERY))
        self.assertEqual(len(hits), 1)
        self.assertGreater(hits[0].relevance, 0.08)
        self.assertTrue(math.isfinite(hits[0].relevance))

    def test_hidden_rows_never_enter_visible_statistics(self):
        self.publish()
        full = self.desk.catalog.read()
        request = Request.parse(QUERY)
        subset = {key: full.rows[key] for key in ('first', 'backup')}
        # 路径 A：全量索引在查询时按可见行过滤（生产路径）。
        via_full = {hit.key: round(hit.relevance, 12)
                    for hit in retrieve(replace(full, rows=subset), request)}
        # 路径 B：只用可见子集重建索引，不可见工单的数据结构上不可达。
        rebuilt = compile_index(subset, full.policy, {}, set(subset))
        via_rebuilt = {hit.key: round(hit.relevance, 12)
                       for hit in retrieve(_View(subset, rebuilt, full.policy), request)}
        self.assertEqual(via_full, via_rebuilt)

    def test_repeated_queries_are_deterministic(self):
        self.publish()
        view = self.desk.catalog.read()
        request = Request.parse(QUERY)
        first = [(hit.key, hit.relevance) for hit in retrieve(view, request)]
        second = [(hit.key, hit.relevance) for hit in retrieve(view, request)]
        self.assertEqual(first, second)


class TestFieldWeights(Base):
    def _view(self, short_body, long_body):
        base = record(SAMPLE)
        common = {'title': '通信待迁改', 'tags': [], 'starts': 1, 'ends': 2**32}
        rows = {
            'short': {**base, **common, 'key': 'short', 'body': short_body},
            'longy': {**base, **common, 'key': 'longy', 'body': long_body},
        }
        index = compile_index(rows, REGISTRY['policy'], {}, set(rows))
        return rows, _View(rows, index, REGISTRY['policy'])

    def test_long_body_cannot_backpressure_short_title_match(self):
        filler = '围挡公示排班考勤机具绕行疏导安全交底班组材料' * 10
        rows, view = self._view('东街管沟', '东街管沟' + filler)
        hits = {hit.key: hit.relevance for hit in retrieve(
            view, Request.parse({'query': '东街管沟', 'at': 12000, 'request_id': 'field'}))}
        self.assertGreaterEqual(hits['short'], hits['longy'])
        # 分字段长度统计被持久化进索引，供查询期按字段归一。
        self.assertIn('field_lengths', view.index)
        self.assertLess(view.index['field_lengths']['short']['body'],
                        view.index['field_lengths']['longy']['body'])

    def test_title_terms_keep_double_weight_in_postings(self):
        titled = record(SAMPLE)
        index = compile_index({'first': titled}, REGISTRY['policy'], {}, {'first'})
        entry = index['postings']['东街']['first']
        field_hits = entry['field_hits']
        # 原始字段频次：标题 1 次、标签 1 次（仅“东街管沟”含该词）、正文 1 次。
        self.assertEqual(field_hits['title'], 1)
        self.assertEqual(field_hits['tags'], 1)
        self.assertEqual(field_hits['body'], 1)
        # 倒排表的总频次保留标题/标签翻倍的加权口径（2+2+1=5）。
        self.assertEqual(entry['hits'], 5)
        self.assertEqual(entry['hits'],
                         2 * field_hits['title'] + 2 * field_hits['tags'] + field_hits['body'])

    def test_legacy_integer_postings_still_score(self):
        # 回滚到旧代际时，磁盘上可能是裸整数计数、无 field_lengths 的旧索引。
        row = record({**SAMPLE, 'body': '东街管沟现场封街公告'})
        legacy = {
            'settings': 'legacy', 'cap': 24, 'aliases': {},
            'lengths': {'first': 20}, 'terms': {'first': ['东街', '街管', '管沟']},
            'postings': {'东街': {'first': 3}, '街管': {'first': 3}, '管沟': {'first': 3}},
        }
        view = _View({'first': row}, legacy, REGISTRY['policy'])
        hits = retrieve(view, Request.parse({**QUERY, 'query': '东街管沟', 'request_id': 'legacy'}))
        self.assertEqual([hit.key for hit in hits], ['first'])
        self.assertTrue(math.isfinite(hits[0].relevance) and hits[0].relevance > 0)
