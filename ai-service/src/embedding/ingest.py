from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct
)

import os

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

client = QdrantClient(
    path="./qdrant_db"
)

COLLECTION_NAME = "knowledge"

# tạo collection

try:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=384,
            distance=Distance.COSINE
        )
    )
except:
    pass

documents = []

folder = "../data"

for file in os.listdir(folder):

    path = os.path.join(folder, file)

    with open(path, "r", encoding="utf-8") as f:

        text = f.read()

        documents.append(text)

points = []

for idx, doc in enumerate(documents):

    vector = model.encode(doc)

    points.append(
        PointStruct(
            id=idx,
            vector=vector.tolist(),
            payload={
                "text": doc
            }
        )
    )

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)

print("DONE")