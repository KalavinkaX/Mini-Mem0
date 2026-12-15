from qdrant_client import QdrantClient, models

from .base import BaseVectorStore, Hit


class QdrantVectorStore(BaseVectorStore):
    def __init__(self, path, model: str, dimensions: int):
        super().__init__(model, dimensions)
        self.client = QdrantClient(path=str(path))
        try:
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE),
                )
            params = self.client.get_collection(self.collection).config.params.vectors
            if not isinstance(params, models.VectorParams) or params.size != dimensions or params.distance != models.Distance.COSINE:
                raise ValueError('已有集合维度或距离度量不匹配')
        except Exception:
            self.close()
            raise

    def _insert(self, memory_id, user_id, text, vector):
        point = models.PointStruct(id=memory_id, vector=vector, payload={'user_id': user_id, 'text': text})
        self.client.upsert(collection_name=self.collection, points=[point], wait=True)

    def _search(self, user_id, vector, top_k):
        scope = models.FieldCondition(key='user_id', match=models.MatchValue(value=user_id))
        result = self.client.query_points(
            collection_name=self.collection, query=vector, limit=top_k,
            query_filter=models.Filter(must=[scope]), with_payload=True,
        )
        return [Hit(str(p.id), p.payload['text'], p.score) for p in result.points]

    def close(self):
        self.client.close()
