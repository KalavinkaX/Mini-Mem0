# Mini-Mem0

面向多用户 Agent 的跨会话记忆检索组件。应用提供要保存的事实和可信用户标识，Mini-Mem0 将文本与向量一起持久化，在新会话中按用户范围召回相关事实。

`MiniMemory` 支持直接保存已确认的事实，也支持从对话中增量提取用户事实。推理模式先召回同一用户的 10 条相关有效记忆，再调用兼容 OpenAI JSON 模式的对话模型。系统校验来源和期限，按用户去重后批量编码写入。核心模块可独立使用，无需安装 Mem0 SDK。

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
