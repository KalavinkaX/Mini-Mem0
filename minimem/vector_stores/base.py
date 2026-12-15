import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from hashlib import sha256
from uuid import uuid4


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    score: float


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
        self._validate(user_id, vector)
        if not text.strip():
            raise ValueError('文本不能为空')
        memory_id = str(uuid4())
        self._insert(memory_id, user_id, text, vector)
        return memory_id

    def search(self, *, user_id: str, vector: list[float], top_k: int = 5) -> list[Hit]:
        self._validate(user_id, vector)
        if top_k < 1:
            raise ValueError('top_k 必须为正数')
        return self._search(user_id, vector, top_k)

    @abstractmethod
    def _insert(self, memory_id, user_id, text, vector): ...

    @abstractmethod
    def _search(self, user_id, vector, top_k) -> list[Hit]: ...

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
