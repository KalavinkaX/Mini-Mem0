from contextlib import ExitStack

from .config import MemoryConfig
from .embeddings import BaseEmbedding
from .factory import create_embedder, create_store
from .vector_stores.base import BaseVectorStore, Hit


class MiniMemory:
    """存取已确认的事实。from_config 创建的资源由此实例管理。"""

    def __init__(self, embedder: BaseEmbedding, store: BaseVectorStore):
        self.embedder = embedder
        self.store = store
        self._resources = ExitStack()
        self._closed = False

    @classmethod
    def from_config(cls, config: MemoryConfig | dict) -> 'MiniMemory':
        settings = MemoryConfig.model_validate(config)
        with ExitStack() as stack:
            embedder = create_embedder(settings.embedder, stack)
            store = stack.enter_context(create_store(settings))
            instance = cls(embedder, store)
            instance._resources = stack.pop_all()
            return instance

    def _encode(self, text: str, user_id: str) -> list[float]:
        if self._closed:
            raise RuntimeError('MiniMemory 已关闭')
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError('缺少 user_id')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('文本不能为空')
        return self.embedder.embed(text)

    def add(self, text: str, *, user_id: str) -> str:
        vector = self._encode(text, user_id)
        return self.store.add(user_id=user_id, text=text, vector=vector)

    def search(self, query: str, *, user_id: str, top_k: int = 5) -> list[Hit]:
        if top_k < 1:
            raise ValueError('top_k 必须为正数')
        vector = self._encode(query, user_id)
        return self.store.search(user_id=user_id, vector=vector, top_k=top_k)

    def close(self):
        self._closed = True
        self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
