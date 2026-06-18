from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

client = QdrantClient(
    path="./qdrant_db"
)

def retrieve_context(query: str):

    query_vector = embedding_model.encode(query)

    results = client.query_points(
        collection_name="knowledge",
        query=query_vector.tolist(),
        limit=1
    )

    contexts = []

    for point in results.points:
        contexts.append(
            point.payload["text"]
        )

    return "\n".join(contexts)