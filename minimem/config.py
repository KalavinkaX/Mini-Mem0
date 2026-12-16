from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# 公共config配置要求
class _Config(BaseModel):
    model_config = ConfigDict(
        extra='forbid', # 禁止传入未定义的配置字段
        frozen=True,    # 实例创建后禁止直接重新赋值
        str_strip_whitespace=True # 自动去掉字符串首尾空白
        )


class EmbeddingConfig(_Config):
    provider: Literal['openai_compatible'] = 'openai_compatible'
    model: str = Field(min_length=1)
    dimensions: int = Field(gt=0, strict=True)


class VectorStoreConfig(_Config):
    provider: Literal['local', 'qdrant']
    path: Path


class LLMConfig(_Config):
    provider: Literal['openai_compatible'] = 'openai_compatible'
    model: str = Field(min_length=1)


class MemoryConfig(_Config):
    embedder: EmbeddingConfig
    vector_store: VectorStoreConfig
    llm: LLMConfig | None = None
