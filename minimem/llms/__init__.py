import os
from contextlib import ExitStack

from openai import OpenAI

from ..config import LLMConfig
from .base import BaseLLM
from .openai_compatible import OpenAICompatibleLLM


def create_llm(config: LLMConfig, resources: ExitStack) -> BaseLLM:
    key = os.getenv('SILICONFLOW_API_KEY', '').strip()
    if not key:
        raise ValueError('缺少环境变量 SILICONFLOW_API_KEY')
    client = resources.enter_context(OpenAI(
        api_key=key,
        base_url=os.getenv('SILICONFLOW_BASE_URL', 'https://api.siliconflow.cn/v1'),
    ))
    return OpenAICompatibleLLM(client, config.model)
