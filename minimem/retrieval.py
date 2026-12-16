"""小型用户语料的 BM25 基线，以及两种候选融合策略。"""
import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing

from .vector_stores.base import Hit


def tokenize(text: str) -> list[str]:
    import jieba

    # 中文按词切分，技术标识保留连接符及版本号。
    terms = []
    for word in re.findall(r'[一-鿿]+|[a-z0-9]+(?:[_.-][a-z0-9]+)*', text.casefold()):
        if '一' <= word[0] <= '鿿':
            terms.extend(jieba.lcut(word))
        else:
            terms.append(word)
    return terms


def bm25(query: str, documents: Iterable[tuple[str, str]]) -> list[Hit]:
    terms = dict.fromkeys(tokenize(query))
    if not terms:
        return []
    # 仅索引该用户的有效正文。保留 Jieba 词边界及完整技术标识。
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute("""CREATE VIRTUAL TABLE docs USING fts5(
            id UNINDEXED, body UNINDEXED, tokens, tokenize="unicode61 tokenchars '-_.'"
        )""")
        db.executemany('INSERT INTO docs VALUES (?, ?, ?)', (
            (key, text, ' '.join(tokenize(text))) for key, text in documents
        ))
        # 词项用双引号标为字面量。FTS5 原分数越小越相关，取反统一为降序。
        match = ' OR '.join(f'"{term}"' for term in terms)
        rows = db.execute("""SELECT id, body, -bm25(docs) AS score FROM docs
                             WHERE docs MATCH ? ORDER BY score DESC, body, id""", (match,))
        return [Hit(key, text, score) for key, text, score in rows]


def rank(mode: str, semantic: list[Hit], lexical: list[Hit], top_k: int, explain: bool) -> list[Hit]:
    # 序号从 1 开始。未进入某一路的候选没有该路贡献。
    dense = {h.id: (i, h.score) for i, h in enumerate(semantic, 1)}
    sparse = {h.id: (i, h.score) for i, h in enumerate(lexical, 1)}
    candidates = {h.id: h for h in semantic}
    if mode in ('bm25', 'rrf'):
        candidates.update((h.id, h) for h in lexical)
    results = []
    for key, hit in candidates.items():
        sr, cosine = dense.get(key, (None, None))
        kr, raw = sparse.get(key, (None, 0.0))
        if mode == 'rrf':
            semantic_part = 1 / (60 + sr) if sr else 0.0
            lexical_part = 1 / (60 + kr) if kr else 0.0
        else:
            semantic_part = cosine or 0.0
            # 仅在语义候选内加分。压缩 BM25 到 [0, 1)，保持零匹配为零。
            lexical_part = raw / (1 + raw) if mode == 'boost' else raw
        details = dict(cosine=cosine, bm25=raw, semantic_rank=sr, keyword_rank=kr,
                       semantic_part=semantic_part, lexical_part=lexical_part) if explain else None
        results.append(Hit(key, hit.text, semantic_part + lexical_part, details))
    # 稳定排序使同分时优先保持语义召回顺序。
    return sorted(results, key=lambda h: -h.score)[:top_k]
