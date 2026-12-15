from openai import OpenAI

from .base import BaseEmbedding


class OpenAICompatibleEmbedding(BaseEmbedding):
    def __init__(self, client: OpenAI, model: str):
        self.client = client
        self.model = model

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError('输入不能包含空白文本')
        response = self.client.embeddings.create(input=texts, model=self.model)
        rows = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in rows] != list(range(len(texts))):
            raise ValueError('返回的向量索引与输入不一致')
        return [item.embedding for item in rows]
