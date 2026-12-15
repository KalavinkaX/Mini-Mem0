from openai import OpenAI

from .base import BaseLLM


class OpenAICompatibleLLM(BaseLLM):
    def __init__(self, client: OpenAI, model: str):
        self.client = client
        self.model = model

    def generate_json(self, *, system: str, data: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': data}],
            response_format={'type': 'json_object'},
            temperature=0,
        )
        if not response.choices:
            raise RuntimeError('模型未返回候选响应')
        choice = response.choices[0]
        if choice.finish_reason != 'stop' or getattr(choice.message, 'refusal', None):
            raise RuntimeError('模型拒绝或未完成生成')
        content = choice.message.content
        if not content or not content.strip():
            raise RuntimeError('模型返回空内容')
        return content
