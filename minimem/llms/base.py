from abc import ABC, abstractmethod


class BaseLLM(ABC):
    @abstractmethod
    def generate_json(self, *, system: str, data: str) -> str:
        """返回完整的 JSON 文本。请求失败或响应不完整时抛出异常。"""
