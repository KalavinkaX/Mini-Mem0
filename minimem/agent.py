"""会话窗口按用户和线程隔离；跨线程事实由 MiniMemory 持久化。"""
import json
from collections.abc import Callable
from typing import TypedDict

from .memory import MiniMemory

# 类似State，按用户和线程隔离会话窗口，跨线程事实由 MiniMemory 持久化。
class Turn(TypedDict, total=False):
    user_id: str
    query: str          # 当前用户query问题
    history: list[dict] # 当前线程近期对话：理解当前会话连贯性(比如指代词等内容)
    facts: list[str]    # 本轮召回的长期记忆：提供个性化记忆内容
    answer: str         # 当前轮助手回答
    added: list[str]    # 本轮新增的记忆ID


class MemoryAgent:
    def __init__(self, memory: MiniMemory, respond: Callable, *, threshold=None, graph=False):
        self.memory = memory
        self.respond = respond
        self.threshold = threshold
        self.windows = {}
        self.graph = self._compile() if graph else None

    def recall(self, state: Turn) -> Turn:
        # 长期记忆召回
        hits = self.memory.search(state['query'], user_id=state['user_id'], top_k=3,
                                  threshold=self.threshold)
        return {'facts': [h.text for h in hits]}

    def reply(self, state: Turn) -> Turn:
        # reply记忆增强回答
        answer = self.respond(query=state['query'], recent=tuple(state.get('history', [])),
                              facts=tuple(state['facts']))
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError('回答不能为空')
        return {'answer': answer}

    def remember(self, state: Turn) -> Turn:
        # remember增量记忆写入
        recent = state.get('history', [])
        current = {'role': 'user', 'content': state['query']}
        added = self.memory.add(user_id=state['user_id'], infer=True,
                                messages=[current], recent=tuple(recent))
        history = recent + [current, {'role': 'assistant', 'content': state['answer']}]
        return {'added': added, 'history': history[-10:]}

    def _compile(self):
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(Turn)
        builder.add_node('recall', self.recall)
        builder.add_node('reply', self.reply)
        builder.add_node('remember', self.remember)
        builder.add_edge(START, 'recall')
        builder.add_edge('recall', 'reply')
        builder.add_edge('reply', 'remember')
        builder.add_edge('remember', END)
        return builder.compile(checkpointer=InMemorySaver())

    def chat(self, query: str, *, user_id: str, thread_id: str) -> Turn:
        if not all(isinstance(v, str) and v.strip() for v in (user_id, thread_id, query)):
            raise ValueError('user_id、thread_id 和 query 均需非空')
        key = json.dumps([user_id, thread_id], separators=(',', ':'))
        state: Turn = {'user_id': user_id, 'query': query}
        if self.graph is not None:
            return self.graph.invoke(state, config={'configurable': {'thread_id': key}})
        state['history'] = self.windows.get(key, [])
        for node in (self.recall, self.reply, self.remember):
            state.update(node(state))
        self.windows[key] = state['history']
        return state
