import hashlib

from qdrant_client import QdrantClient
from qdrant_client.http import models

from trading_agent.config import get_settings


def embed(text: str) -> list[float]:
    digest = hashlib.sha256(text.lower().encode()).digest()
    # 64-dimensional deterministic local embedding; replace with an embedding model for production.
    return [((digest[i % len(digest)] / 255) * 2 - 1) for i in range(64)]


class VectorMemory:
    def __init__(self) -> None:
        settings = get_settings()
        self.client = (
            QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
            if settings.qdrant_url
            else QdrantClient(location=settings.qdrant_local_location)
        )
        self.collection = "trading_agent"
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=64, distance=models.Distance.COSINE),
            )

    def add(self, text: str) -> None:
        point_id = int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)
        self.client.upsert(
            self.collection,
            points=[models.PointStruct(id=point_id, vector=embed(text), payload={"text": text})],
        )

    def search(self, query: str, limit: int = 3) -> list[str]:
        hits = self.client.query_points(
            collection_name=self.collection,
            query=embed(query),
            limit=limit,
        ).points
        return [hit.payload["text"] for hit in hits if hit.payload]
