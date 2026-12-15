from abc import ABC, abstractmethod


class BaseEmbedding(ABC):
    """每段输入对应一个向量，顺序必须一致。"""

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """空列表返回 []，空白文本抛出 ValueError。"""
