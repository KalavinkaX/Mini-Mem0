import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, date, datetime
from hashlib import sha256
from uuid import uuid4


@dataclass(frozen=True)
class Record:
    text: str
    expires_on: date | None = None

    @property
    def digest(self) -> str:
        # 同一句临时事实在不同截止日可以再次发生。
        expiry = self.expires_on.isoformat() if self.expires_on else ''
        return sha256(f'{expiry}\0{self.text.strip()}'.encode()).hexdigest()

    def payload(self, user_id: str) -> dict:
        return dict(user_id=user_id, text=self.text, hash=self.digest,
                    attributed_to='user', created_at=datetime.now(UTC).isoformat(),
                    memory_type='temporary' if self.expires_on else 'long_term',
                    expires_on=self.expires_on.isoformat() if self.expires_on else None,
                    expiry_day=self.expires_on.toordinal() if self.expires_on else None)


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    score: float
    explanation: dict[str, float | int | None] | None = None


class BaseVectorStore(ABC):
    def __init__(self, model: str, dimensions: int):
        if not model.strip() or dimensions < 1:
            raise ValueError('需要模型标识和正整数维度')
        self.dimensions = dimensions
        # 不同模型用不同Collection：同维度的两个模型也不一定共享向量空间。
        self.collection = 'mem_' + sha256(model.encode()).hexdigest()[:24]

    def _validate(self, user_id: str, vector: list[float]):
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError('缺少 user_id')
        if len(vector) != self.dimensions or not any(vector) or not all(map(math.isfinite, vector)):
            raise ValueError('向量维度不匹配、为零或包含非有限值')

    def add(self, *, user_id: str, text: str, vector: list[float]) -> str:
        return self.add_batch(user_id=user_id, records=[Record(text)], vectors=[vector])[0]

    def add_batch(self, *, user_id: str, records: list[Record], vectors: list[list[float]]) -> list[str]:
        rows = []
        for record, vector in zip(records, vectors, strict=True):
            self._validate(user_id, vector)
            if not record.text.strip():
                raise ValueError('文本不能为空')
            rows.append((str(uuid4()), record.payload(user_id), vector))
        if rows:
            self._insert_batch(rows)
        return [row[0] for row in rows]

    def lookup(self, user_id: str, hashes: set[str]) -> dict[str, str]:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError('缺少 user_id')
        return self._lookup(user_id, hashes) if hashes else {}

    def documents(self, *, user_id: str, as_of: date):
        """词法检索只能访问当前用户在指定日期未过期的正文。"""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError('缺少 user_id')
        return self._documents(user_id, as_of.toordinal())

    def _documents(self, user_id, day):
        raise NotImplementedError('该存储未实现词法检索')

    def search(self, *, user_id: str, vector: list[float], top_k: int = 5,
               as_of: date | None = None) -> list[Hit]:
        self._validate(user_id, vector)
        if top_k < 1:
            raise ValueError('top_k 必须为正数')
        day = as_of or datetime.now(UTC).date()
        return self._search(user_id, vector, top_k, day.toordinal())

    @abstractmethod
    def _insert_batch(self, rows): ...

    @abstractmethod
    def _lookup(self, user_id, hashes) -> dict[str, str]: ...

    @abstractmethod
    def _search(self, user_id, vector, top_k, day) -> list[Hit]: ...

    @staticmethod
    def _check_key(memory_id: str, user_id: str):
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError('缺少 user_id')
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError('缺少 memory_id')

    def get(self, memory_id: str, *, user_id: str) -> dict | None:
        self._check_key(memory_id, user_id)
        return self._get(memory_id, user_id)

    def update(self, memory_id: str, *, user_id: str, record: Record,
               vector: list[float] | None = None) -> dict:
        current = self.get(memory_id, user_id=user_id)
        if current is None:
            raise KeyError('记忆不存在')
        if not record.text.strip() or (record.text != current['text'] and vector is None):
            raise ValueError('修改正文需要非空文本和新向量')
        if vector is not None:
            self._validate(user_id, vector)
        payload = record.payload(user_id)
        payload['created_at'] = current.get('created_at')
        payload['updated_at'] = datetime.now(UTC).isoformat()
        self._replace(memory_id, user_id, payload, vector)
        return dict(id=memory_id, **payload)

    def delete(self, memory_id: str, *, user_id: str) -> bool:
        self._check_key(memory_id, user_id)
        return self._delete(memory_id, user_id)

    @abstractmethod
    def _get(self, memory_id, user_id): ...

    @abstractmethod
    def _replace(self, memory_id, user_id, payload, vector): ...

    @abstractmethod
    def _delete(self, memory_id, user_id): ...

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
