from contextlib import ExitStack
from datetime import UTC, date, datetime

from .config import MemoryConfig
from .embeddings import BaseEmbedding
from .extraction import FactExtractor, Message
from .factory import create_embedder, create_store
from .llms import BaseLLM, create_llm
from .vector_stores.base import BaseVectorStore, Hit, Record


class MiniMemory:
    """直存已确认事实或从对话中增量提取。仅管理 from_config 创建的资源。"""

    def __init__(self, embedder: BaseEmbedding, store: BaseVectorStore, llm: BaseLLM | None = None):
        self.embedder = embedder
        self.store = store
        self.extractor = FactExtractor(llm) if llm is not None else None
        self._resources = ExitStack()
        self._closed = False

    @classmethod
    def from_config(cls, config: MemoryConfig | dict) -> 'MiniMemory':
        settings = MemoryConfig.model_validate(config)
        with ExitStack() as stack:
            embedder = create_embedder(settings.embedder, stack)
            llm = create_llm(settings.llm, stack) if settings.llm else None
            store = stack.enter_context(create_store(settings))
            instance = cls(embedder, store, llm)
            instance._resources = stack.pop_all()
            return instance

    def _check_scope(self, user_id: str):
        if self._closed:
            raise RuntimeError('MiniMemory 已关闭')
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError('缺少 user_id')

    def add(self, text: str | None = None,
            *,
            user_id: str,
            infer: bool = False,
            messages: list[Message | dict] | None = None, # 新会话内容
            observed_on: date | None = None,
            recent: tuple[Message | dict, ...] = () # 近期会话内容
            ) -> str | list[str]:
        """直存返回已有或新建 ID。推理仅返回新增 ID，recent 由调用方按用户隔离。"""
        self._check_scope(user_id)
        if not infer:
            if messages is not None or recent or observed_on is not None:
                raise ValueError('对话参数需要 infer=True')
            if not isinstance(text, str) or not text.strip():
                raise ValueError('文本不能为空')
            return self._persist(user_id, [Record(text)], include_existing=True)[0]

        if self.extractor is None or text is not None or not isinstance(messages, list):
            raise ValueError('infer=True 需要配置 llm 并且只使用 messages 传入新对话')
        current = [Message.model_validate(m) for m in messages]
        context = tuple(Message.model_validate(m) for m in recent)
        if not any(m.role == 'user' for m in current):
            return []
        day = observed_on or datetime.now(UTC).date()
        query = '\n'.join(f'{m.role}: {m.content}' for m in current)
        # 当前recent新会话内容 search检索existing已有历史记忆内容
        hits = self.search(query, user_id=user_id, top_k=10, as_of=day)
        facts = self.extractor.extract(current, observed_on=day, recent=context,
                                       existing=tuple(hit.text for hit in hits))
        return self._persist(user_id, [Record(f.text, f.expires_on) for f in facts])

    def _persist(self, user_id: str, records: list[Record], *, include_existing=False) -> list[str]:
        # 语义候选只用于提示模型。精确去重覆盖本批和用户整个集合。
        unique = {record.digest: record for record in records} # 当前批次内Hash去重(topK范围内)
        known = self.store.lookup(user_id, set(unique)) # 用户已有存量记忆集合内Hash去重(当前user全部事实)
        pending = [record for key, record in unique.items() if key not in known] # 仅当前新会话新增的记忆内容，去除已有记忆
        if not pending:
            return list(known.values()) if include_existing else []
        vectors = self.embedder.embed_batch([record.text for record in pending]) # 对新增记忆内容进行向量化
        return self.store.add_batch(user_id=user_id, records=pending, vectors=vectors)

    def search(self, query: str, *, user_id: str, top_k: int = 5,
               as_of: date | None = None) -> list[Hit]:
        self._check_scope(user_id)
        if top_k < 1:
            raise ValueError('top_k 必须为正数')
        if not isinstance(query, str) or not query.strip():
            raise ValueError('文本不能为空')
        vector = self.embedder.embed(query)
        return self.store.search(user_id=user_id, vector=vector, top_k=top_k, as_of=as_of)

    def close(self):
        self._closed = True
        self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
