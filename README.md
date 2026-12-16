# Mini-Mem0

面向多用户 Agent 的跨会话记忆检索组件。应用提供要保存的事实和可信用户标识，Mini-Mem0 将文本与向量一起持久化，在新会话中按用户范围召回相关事实。

`MiniMemory` 支持直接保存已确认的事实，也支持从对话中增量提取用户事实。推理模式先召回同一用户的 10 条相关有效记忆，再调用兼容 OpenAI JSON 模式的对话模型。系统校验来源和期限，按用户去重后批量编码写入。核心模块可独立使用，无需安装 Mem0 SDK。

## 整体流程

`MemoryAgent` 在一轮对话中检索两次。回答前，`recall` 取回与问题相关的事实。回答后，`remember` 用本轮用户原文检索已有记忆，帮助提取器判断哪些事实值得新增。

```mermaid
flowchart TD
    Q["用户消息 · user_id + thread_id"] --> R["recall · 召回当前用户的有效记忆 Top-3"]
    R --> A["reply · 结合当前问题、近期对话和长期事实生成回答"]
    H["短期窗口 · 按用户和线程隔离"] -.-> A
    A --> W["remember · 用本轮用户原文召回历史候选 Top-10"]
    W --> E["LLM 增量提取 · 区分长期事实与临时事件"]
    H -.->|消解指代| E
    E --> V["校验结构、用户原文证据与截止日期"]
    V --> D["批次内去重 + 用户范围内 SHA-256 查重"]
    F["应用直接提交已确认事实"] --> D
    D --> N{"有新增事实？"}
    N -->|有| B["批量编码并写入向量与元数据"]
    N -->|无| S["跳过事实编码与写入"]
    B --> DB[("长期记忆 · Qdrant 或 JSONL")]
    DB -.->|同一用户跨会话召回| R
    DB -.->|提供已有事实| W
```

实线表示处理顺序，虚线表示上下文来源。切换 `thread_id` 后，新线程可以通过同一 `user_id` 召回长期事实。应用可独立调用 `ConflictResolver` 审查冲突，确认提案后再执行更新。默认写入流程不会自动覆盖旧事实。

## 增量写入

在配置的 `embedder`、`vector_store` 之外提供 `llm` 即可启用提取。运行下例需要配置 `SILICONFLOW_API_KEY`、`SILICONFLOW_EMBEDDING_MODEL` 和 `SILICONFLOW_LLM_MODEL`，并按实际模型设置向量维度。对话和召回的历史文本会发送至模型服务。

```python
import os
from dotenv import load_dotenv
from minimem import MiniMemory

load_dotenv()
config = {
    'embedder': {'model': os.environ['SILICONFLOW_EMBEDDING_MODEL'], 'dimensions': 1024},
    'vector_store': {'provider': 'qdrant', 'path': './data/agent'},
    'llm': {'model': os.environ['SILICONFLOW_LLM_MODEL']},
}
with MiniMemory.from_config(config) as memory:
    ids = memory.add(user_id='u1', infer=True, messages=[
        {'role': 'user', 'content': '我在上海工作，本周在北京出差到周日。'},
    ])
    print(ids, memory.search('工作地点', user_id='u1'))
```

`MiniMemory.add(text, user_id=...)` 直存返回已有或新建 ID。推理模式仅返回新增 ID，空列表表示没有新增，提取失败会抛出异常。`recent` 由应用按用户提供。SHA-256 摘要覆盖首尾去空白的正文与截止日，同义改写依赖模型判断。查重和写入分步执行，不保证并发唯一性。临时事实在截止日当天仍可检索，默认按 UTC 日期过滤。

## 记忆生命周期

所有操作均需传入可信的 `user_id`。`memory.get(key, user_id=uid)` 返回不含向量的记录，允许管理过期事实。无权访问和记录不存在均返回 `None`。`memory.delete(key, user_id=uid)` 仅删除当前集合的记录，首次成功返回 `True`，再次调用返回 `False`。

`memory.update(key, user_id=uid, text='用户在上海工作')` 保留 ID 和创建时间。省略 `expires_on` 保留期限，传入 `datetime.date` 设置截止日，传 `None` 清除期限。仅改日期时复用向量。找不到记录时抛出 `KeyError`，与其他记录重复时抛出 `ValueError`。本地后端按单写者使用，更新不保留历史版本。

`memory.search(query, user_id=uid, threshold=0.7)` 可按余弦相似度下限筛选，包含边界。阈值需根据实际模型和标注样本校准。

## 检索策略

`memory.search('BGE-M3', user_id='u1', mode='rrf', top_k=3, candidate_k=60, explain=True)` 返回带 `hit.explanation` 的结果。明细提供两路排名、余弦分、BM25 原始分及各自对最终分数的贡献。不同模式的分数尺度不同。

| mode | 候选与评分 |
| --- | --- |
| `semantic`（默认） | 余弦相似度，保留原检索行为 |
| `bm25` | 用户有效记忆中的关键词匹配，无需调用 Embedding |
| `boost` | 仅重排语义候选，得分为 `cosine + bm25 / (1 + bm25)` |
| `rrf` | 合并两路候选，每路命中贡献 `1 / (60 + rank)`，排名从 1 开始，同分优先语义顺序 |

混合模式候选数默认 `max(60, 4 * top_k)`。`threshold` 只限制语义分支，RRF 仍可通过关键词独立召回。纯 BM25 不接受余弦阈值。两路共用用户和有效期过滤。BM25 使用 Jieba 切分中文，完整保留 `BGE-M3` 等技术标识。每次查询仅对该用户的有效正文建立临时内存索引，调用 SQLite FTS5 的 `bm25()`，分数取反后越大越相关。需要 Python 的 SQLite 支持 FTS5，适合小规模语料。

## 设计决策

| 问题 | 实现 | 取舍 |
| --- | --- | --- |
| 其他用户的记录得分更高时，当前用户还能拿到自己的结果吗？ | Qdrant 将 `user_id` 作为查询过滤条件，本地实现先过滤再取 Top-K | 业务层必须从已认证的上下文传入用户标识 |
| 更换 Embedding 模型后能否复用旧索引？ | 根据模型标识生成集合名，打开已有集合时检查维度 | 同维度也可能属于不同向量空间。迁移时需用新模型重新编码历史文本 |
| 批量请求的响应顺序变化怎么办？ | 按返回的 `index` 恢复顺序，拒绝缺项和重复索引 | 在写入前阻止文本与向量错配 |

## 接入 Agent

在项目根目录使用 Python 3.12+ 和 [uv](https://docs.astral.sh/uv/) 安装锁定版本的依赖。

```powershell
uv sync --locked
```

下例展示在两个会话间传递同一用户的项目偏好。将代码保存为根目录下的 `recall.py`。使用 `.env.example` 中的变量在本地配置兼容 OpenAI 的 Embedding 服务。运行时会发送示例文本并消耗模型额度。

```python
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from minimem.embeddings import OpenAICompatibleEmbedding
from minimem.vector_stores.qdrant import QdrantVectorStore

load_dotenv()
model = os.environ['SILICONFLOW_EMBEDDING_MODEL']
client = OpenAI(
    api_key=os.environ['SILICONFLOW_API_KEY'],
    base_url=os.environ['SILICONFLOW_BASE_URL'],
)
encoder = OpenAICompatibleEmbedding(client, model)
path = Path('data/agent')
user_id = 'u-42'  # 线上由认证上下文提供

# 会话 A：保存已确认的项目决策
fact = '人才评估项目采用 LangGraph Send 并行处理多个候选人。'
vector = encoder.embed(fact)
with QdrantVectorStore(path, model, len(vector)) as store:
    store.add(user_id=user_id, text=fact, vector=vector)

# 会话 B：重新打开持久化集合，召回上下文
query = encoder.embed('之前决定如何并行评估候选人？')
with QdrantVectorStore(path, model, len(query)) as store:
    hits = store.search(user_id=user_id, vector=query, top_k=3)
    context = '\n'.join(hit.text for hit in hits)
    print(context)
```

```powershell
uv run --locked python recall.py
```

直接调用底层 `store.add` 会跳过 `MiniMemory` 的查重步骤，每次写入都生成新的 UUID。Qdrant Local 同一数据目录应由一个客户端持有，使用 `with` 可在结束时释放文件锁。

## 模块边界

- [BaseEmbedding](minimem/embeddings/base.py) 统一单条与批量编码。[OpenAICompatibleEmbedding](minimem/embeddings/openai_compatible.py) 接收外部客户端，模型服务地址与认证配置由调用方管理。
- [BaseVectorStore](minimem/vector_stores/base.py) 校验用户、向量维度和数值，检索统一返回 `Hit(id, text, score)`。
- [QdrantVectorStore](minimem/vector_stores/qdrant.py) 使用 Qdrant Local 持久化和过滤检索。[LocalVectorStore](minimem/vector_stores/local.py) 使用 JSONL 和精确扫描，适合小数据集的离线对照。两者共享 `add` 和 `search` 接口。

## 验证隔离与持久化

无需模型密钥。在项目根目录的 Python 环境中执行以下检查。另一个用户拥有与查询完全匹配的记录，如果先取全局第一名再过滤，当前用户将拿不到任何结果。

```python
from tempfile import TemporaryDirectory
from minimem.vector_stores.qdrant import QdrantVectorStore

with TemporaryDirectory() as path:
    with QdrantVectorStore(path, 'fixture-v1', 2) as store:
        store.add(user_id='other', text='其他用户的记录', vector=[1.0, 0.0])
        key = store.add(user_id='owner', text='当前用户的记录', vector=[0.8, 0.6])

    with QdrantVectorStore(path, 'fixture-v1', 2) as store:
        hits = store.search(user_id='owner', vector=[1.0, 0.0], top_k=1)
        assert [hit.id for hit in hits] == [key]
        assert store.search(user_id='unknown', vector=[1.0, 0.0]) == []
```
