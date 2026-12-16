"""单进程教学基线：JSONL 持久化，逐条精确计算余弦相似度。"""
import json
import math
from heapq import nlargest
from pathlib import Path
from tempfile import NamedTemporaryFile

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

    def _get(self, memory_id, user_id):
        for row in self._rows(user_id):
            if row['id'] == memory_id:
                row.pop('vector')
                return row
        return None

    def _rewrite(self, memory_id, user_id, payload=None, vector=None):
        if not self.file.exists():
            return False
        found = False
        temp = NamedTemporaryFile('w', dir=self.file.parent, encoding='utf-8', delete=False)
        try:
            with temp, self.file.open(encoding='utf-8') as source:
                for line in source:
                    row = json.loads(line)
                    if row['id'] != memory_id or row['user_id'] != user_id:
                        temp.write(line)
                        continue
                    found = True
                    if payload is not None:
                        row.update(payload)
                        if vector is not None:
                            row['vector'] = vector
                        temp.write(json.dumps(row, ensure_ascii=False) + '\n')
            if found:
                Path(temp.name).replace(self.file)
            return found
        finally:
            Path(temp.name).unlink(missing_ok=True)

    def _replace(self, memory_id, user_id, payload, vector):
        if not self._rewrite(memory_id, user_id, payload, vector):
            raise KeyError('记忆不存在')

    def _delete(self, memory_id, user_id):
        return self._rewrite(memory_id, user_id)

    def _lookup(self, user_id, hashes):
        found = {}
        for row in self._rows(user_id):
            digest = row.get('hash') or Record(row['text']).digest
            if digest in hashes:
                found[digest] = row['id']
        return found

    def _active(self, user_id, day):
        for row in self._rows(user_id):
            if row.get('expiry_day') is None or row['expiry_day'] >= day:
                yield row

    def _documents(self, user_id, day):
        for row in self._active(user_id, day):
            yield row['id'], row['text']

    def _search(self, user_id, vector, top_k, day):
        norm = math.hypot(*vector)

        def hits():
            for row in self._active(user_id, day):
                other = row['vector']
                score = math.sumprod(vector, other) / (norm * math.hypot(*other))
                yield Hit(row['id'], row['text'], score)

        return nlargest(top_k, hits(), key=lambda hit: hit.score)
