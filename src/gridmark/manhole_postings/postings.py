from collections import Counter, defaultdict
from math import log1p
import re

from ..model import Candidate, fingerprint
from .contracts import normalized


# BM25 形状参数（固定常量，不依赖任何工单内容；因此平滑对不可见工单零读取）。
BM25_K1 = 1.2
BM25_B = 0.75
BM25_MIN_NORM = 0.25
# 词项频率在各字段中的饱和权重。正文保持 1.0，标题/标签通过 2.0 加权，
# 配合分字段长度归一，避免长正文反压短标题。
FIELD_WEIGHT = {'title': 2.0, 'tags': 2.0, 'body': 1.0}
FIELD_ORDER = ('title', 'tags', 'body')
# 极小可见集（修订错配隐去后可能只剩 1~2 张单）的贝叶斯收缩参数。
# 仅以可见集大小决定信任度，先验是固定常量，全程不触碰不可见工单。
SMOOTH_SUPPORT = 8.0
PRIOR_DOC_FREQUENCY = 0.5
PRIOR_IDF = log1p(1.0 / PRIOR_DOC_FREQUENCY)
# 标题命中的展示加成，沿用既有口径。
TITLE_BOOST = 0.08


def lex(value):
    parts = re.findall(r'[a-z0-9]+|[㐀-鿿]+|[^\W\d_]+', normalized(value))
    found = []
    for part in parts:
        if re.fullmatch(r'[㐀-鿿]+', part):
            found.extend(part[i:i+2] for i in range(len(part)-1))
            if len(part) == 1:
                found.append(part)
        else:
            found.append(part)
    return found


def field_terms(row):
    return {
        'title': lex(row['title']),
        'tags': [token for tag in row['tags'] for token in lex(tag)],
        'body': lex(row['body'])[:350],
    }


def frequencies(row):
    fields = field_terms(row)
    return Counter(fields['title'] * 2 + fields['tags'] * 2 + fields['body'])


def build(rows, policy, previous, changed):
    settings = fingerprint([policy.aliases, policy.term_cap])
    if previous.get('settings') == settings:
        affected = changed
        lengths = previous['lengths'].copy()
        field_lengths = {key: value.copy() for key, value in previous.get('field_lengths', {}).items()}
        terms = previous['terms'].copy()
        old_postings = previous['postings']
    else:
        affected = rows.keys()
        lengths, field_lengths, terms, old_postings = {}, {}, {}, {}
    rebuilt = {}
    for key in sorted(affected):
        old_terms = terms.pop(key, [])
        lengths.pop(key, None)
        field_lengths.pop(key, None)
        for token in old_terms:
            matches = rebuilt.setdefault(token, old_postings[token].copy())
            matches.pop(key, None)
        if key not in rows:
            continue
        fields = field_terms(rows[key])
        raw_counts = {name: Counter(tokens) for name, tokens in fields.items()}
        counts = Counter(fields['title'] * 2 + fields['tags'] * 2 + fields['body'])
        per_field = {name: len(tokens) or 1 for name, tokens in fields.items()}
        per_field['total'] = sum(counts.values()) or 1
        for token, count in counts.items():
            entry = rebuilt.setdefault(token, old_postings.get(token, {}).copy())
            entry[key] = {
                'hits': count,
                'field_hits': {name: raw_counts[name].get(token, 0) for name in FIELD_ORDER},
                'lengths': per_field,
            }
        terms[key] = sorted(counts)
        lengths[key] = per_field['total']
        field_lengths[key] = per_field
    postings = old_postings.copy()
    for token, index in rebuilt.items():
        if index:
            postings[token] = index
        else:
            postings.pop(token, None)
    return {'settings': settings, 'postings': postings, 'terms': terms, 'lengths': lengths,
            'field_lengths': field_lengths,
            'aliases': policy.aliases, 'cap': policy.term_cap}


def expand_aliases(keyword, aliases):
    """复合查询里嵌入的老井别名按最长左匹配展开；无别名命中时原样返回。"""
    if not keyword:
        return keyword
    ordered = sorted(aliases, key=len, reverse=True)
    out = []
    cursor = 0
    while cursor < len(keyword):
        for source in ordered:
            if source and keyword.startswith(source, cursor):
                out.append(aliases[source])
                cursor += len(source)
                break
        else:
            out.append(keyword[cursor])
            cursor += 1
    return ''.join(out)


def query_terms(index, request):
    keyword = normalized(request.query)
    expanded = expand_aliases(keyword, index['aliases'])
    return list(dict.fromkeys(lex(expanded)))[:index['cap']]


def passages_for_key(terms, rows, key):
    source = rows[key]
    title = set(lex(source['title']))
    hit = title.intersection(terms)
    missing = sorted(set(terms)-hit)
    return {'type': 'title_alignment', 'title_terms': sorted(hit), 'not_in_title': missing,
            'boost': TITLE_BOOST*len(hit)/len(terms)}


def rarity_weight(count, matched):
    """可见集内 IDF；极小可见集向固定先验收缩，防止稀缺分塌缩为零。

    统计量只来自当前可见集（count、matched 均按 rows 过滤后得到），
    先验与支持度是与工单无关的常量，相同输入必然复现。
    """
    observed = log1p((count - matched + 0.5) / (matched + 0.5))
    trust = count / (count + SMOOTH_SUPPORT)
    return trust * observed + (1.0 - trust) * PRIOR_IDF


def field_norms(index, rows):
    count = len(rows)
    stats = index.get('field_lengths')
    result = {}
    for key in rows:
        if stats is None or key not in stats:  # 兼容旧代际遗留索引：退回整体长度归一。
            mean = sum(index['lengths'][candidate] for candidate in rows) / count
            overall = BM25_K1 * (BM25_MIN_NORM + (1-BM25_MIN_NORM) * index['lengths'][key] / mean)
            result[key] = {name: overall for name in FIELD_ORDER}
            continue
        result[key] = {}
        for name in FIELD_ORDER:
            mean = sum(stats[candidate][name] for candidate in rows) / count
            result[key][name] = BM25_K1 * (BM25_MIN_NORM + BM25_B * (stats[key][name] / mean - 1.0))
    return result


def term_contribution(entry, norm):
    # 兼容旧代际遗留索引：postings 值是裸整数计数，按整体词频饱和。
    if not isinstance(entry, dict):
        hits = entry
        return hits / (hits + norm['body'])
    field_hits = entry.get('field_hits')
    if field_hits is None:  # 兼容旧代际遗留索引：按整体词频饱和。
        hits = entry['hits']
        return hits / (hits + norm['body'])
    total = 0.0
    for name in FIELD_ORDER:
        hits = field_hits[name]
        if hits:
            total += FIELD_WEIGHT[name] * hits / (hits + norm[name])
    return total


def query(index, rows, request):
    terms = query_terms(index, request)
    if not terms or not rows:
        return []
    by_key, traced = defaultdict(float), defaultdict(list)
    count = len(rows)
    norms = field_norms(index, rows)
    for token in terms:
        # 倒排表按可见集过滤，统计量绝不纳入不可见工单。
        candidates = {key: entry for key, entry in index['postings'].get(token, {}).items() if key in rows}
        rarity = rarity_weight(count, len(candidates))
        for key, entry in candidates.items():
            by_key[key] += rarity * term_contribution(entry, norms[key])
            traced[key].append(token)
    minimum = max(1, (len(terms)+1)//2)
    shortlist = []
    for document, strength in by_key.items():
        evidence = traced[document]
        if len(evidence) < minimum:
            continue
        detail = passages_for_key(terms, rows, document)
        sources = ({'type': 'posting', 'terms': evidence, 'covered': len(evidence),
                    'wanted': len(terms)}, detail)
        shortlist.append(Candidate(document, rows[document], strength*(1+detail['boost']),
                                   sources, source='postings'))
    return shortlist
