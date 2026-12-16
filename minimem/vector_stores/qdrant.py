from qdrant_client import QdrantClient, models

from .base import BaseVectorStore, Hit, Record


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

    def _insert_batch(self, rows):
        points = [models.PointStruct(id=key, vector=v, payload=p) for key, p, v in rows]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

    @staticmethod
    def _scope(user_id):
        return models.FieldCondition(key='user_id', match=models.MatchValue(value=user_id))

    def _lookup(self, user_id, hashes):
        # 旧版只有 text，按需补算摘要，不需要重建集合。
        selector = models.Filter(must=[self._scope(user_id)], should=[
            models.FieldCondition(key='hash', match=models.MatchAny(any=list(hashes))),
            models.IsEmptyCondition(is_empty=models.PayloadField(key='hash')),
        ])
        found = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, scroll_filter=selector, offset=offset, limit=128,
                with_payload=['hash', 'text'], with_vectors=False,
            )
            for point in points:
                digest = point.payload.get('hash') or Record(point.payload['text']).digest
                if digest in hashes:
                    found[digest] = str(point.id)
            if offset is None:
                return found

    def _search(self, user_id, vector, top_k, day):
        expired = models.FieldCondition(key='expiry_day', range=models.Range(lt=day))
        result = self.client.query_points(
            collection_name=self.collection, query=vector, limit=top_k,
            query_filter=models.Filter(must=[self._scope(user_id)], must_not=[expired]), with_payload=True,
        )
        return [Hit(str(p.id), p.payload['text'], p.score) for p in result.points]

    def close(self):
        self.client.close()
