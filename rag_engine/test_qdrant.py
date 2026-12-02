
from qdrant_client import QdrantClient, models
from config import QDRANT_PATH, DEMO_COLLECTION_NAME as COLLECTION_NAME


# 1. Connect to local Qdrant
client = QdrantClient(path=str(QDRANT_PATH))

# 2. Create the collection if it does not exist
if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=3,
            distance=models.Distance.COSINE
        )
    )
    print("Collection created successfully!")

# 3. Insert example documents
client.upsert(
    collection_name=COLLECTION_NAME,
    points=[
        models.PointStruct(
            id=1,
            vector=[0.1, 0.8, 0.2],
            payload={
                "text": "Example cardiac document",
                "source": "demo"
            }
        ),
        models.PointStruct(
            id=2,
            vector=[0.9, 0.1, 0.1],
            payload={
                "text": "Example unrelated document",
                "source": "demo"
            }
        )
    ]
)

print("Documents inserted successfully!")

# 4. Search for similar vectors
results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=[0.1, 0.7, 0.3],
    limit=2
).points

print("\nSearch results:")

for result in results:
    print("Document:", result.payload["text"])
    print("Similarity score:", round(result.score, 4))
    print("-------------------")

client.close()
