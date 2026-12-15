import os
from contextlib import ExitStack
from typing import Literal

from openai import OpenAI
from pydantic import Field

from ..config import _Config
from .base import BaseLLM
from .openai_compatible import OpenAICompatibleLLM


class LLMConfig(_Config):
    provider: Literal['openai_compatible'] = 'openai_compatible'
    model: str = Field(min_length=1)


def create_llm(config: LLMConfig, resources: ExitStack) -> BaseLLM:
    key = os.getenv('SILICONFLOW_API_KEY', '').strip()
    if not key:
        raise ValueError('缺少环境变量 SILICONFLOW_API_KEY')
    client = resources.enter_context(OpenAI(
        api_key=key,
        base_url=os.getenv('SILICONFLOW_BASE_URL', 'https://api.siliconflow.cn/v1'),
    ))
    return OpenAICompatibleLLM(client, config.model)
