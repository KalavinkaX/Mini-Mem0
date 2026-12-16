"""单进程教学基线：JSONL 持久化，逐条精确计算余弦相似度。"""
import json
import math
from heapq import nlargest
from pathlib import Path

from .base import BaseVectorStore, Hit, Record


class LocalVectorStore(BaseVectorStore):
    def __init__(self, path, model: str, dimensions: int):
        super().__init__(model, dimensions)
        self.file = Path(path) / f'{self.collection}.jsonl'
        self.file.parent.mkdir(parents=True, exist_ok=True)
        if self.file.exists() and self.file.stat().st_size:
            with self.file.open(encoding='utf-8') as f:
                if len(json.loads(next(f))['vector']) != dimensions:
                    raise ValueError('已有集合维度不匹配')

    def _insert_batch(self, rows):
        with self.file.open('a', encoding='utf-8') as f:
            for key, payload, vector in rows:
                f.write(json.dumps(dict(id=key, vector=vector, **payload), ensure_ascii=False) + '\n')

    def _rows(self, user_id):
        if self.file.exists():
            with self.file.open(encoding='utf-8') as f:
                for line in f:
                    row = json.loads(line)
                    if row['user_id'] == user_id:
                        yield row

    def _lookup(self, user_id, hashes):
        found = {}
        for row in self._rows(user_id):
            digest = row.get('hash') or Record(row['text']).digest
            if digest in hashes:
                found[digest] = row['id']
        return found

    def _search(self, user_id, vector, top_k, day):
        norm = math.hypot(*vector)

        def hits():
            for row in self._rows(user_id):
                if row.get('expiry_day') is not None and row['expiry_day'] < day:
                    continue
                other = row['vector']
                score = math.sumprod(vector, other) / (norm * math.hypot(*other))
                yield Hit(row['id'], row['text'], score)

        return nlargest(top_k, hits(), key=lambda hit: hit.score)
