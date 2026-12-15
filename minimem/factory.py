import os
from contextlib import ExitStack

from openai import OpenAI

from .config import EmbeddingConfig, MemoryConfig
from .embeddings import BaseEmbedding, OpenAICompatibleEmbedding
from .vector_stores.base import BaseVectorStore
from .vector_stores.local import LocalVectorStore


def create_embedder(config: EmbeddingConfig, resources: ExitStack) -> BaseEmbedding:
    # 根据配置创建对应的provider实例
    if config.provider == 'openai_compatible':
        # OpenAI 兼容的编码器需要 SILICONFLOW_API_KEY 环境变量
        key = os.getenv('SILICONFLOW_API_KEY', '').strip()
        if not key:
            raise ValueError('缺少环境变量 SILICONFLOW_API_KEY')
        client = resources.enter_context(OpenAI(
            api_key=key,
            base_url=os.getenv('SILICONFLOW_BASE_URL', 'https://api.siliconflow.cn/v1'),
        ))
        return OpenAICompatibleEmbedding(client, config.model)
    raise ValueError(f'未知编码器 {config.provider}')


def create_store(config: MemoryConfig) -> BaseVectorStore:
    store = config.vector_store
    if store.provider == 'qdrant':
        from .vector_stores.qdrant import QdrantVectorStore
        backend = QdrantVectorStore
    elif store.provider == 'local':
        backend = LocalVectorStore
    else:
        raise ValueError(f'未知存储后端 {store.provider}')
    return backend(store.path, config.embedder.model, config.embedder.dimensions)
