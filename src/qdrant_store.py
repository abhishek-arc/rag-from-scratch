from qdrant_client import QdrantClient, models
import json
import numpy as np
from pathlib import Path

if __name__  == "__main__":

    data_dir = Path(__file__).parent.parent/"data"

    records = json.loads((data_dir/"index"/"records.json").read_text(encoding="utf-8"))
    embeddings = np.load(data_dir/"index"/"embeddings.npy")

    client = QdrantClient(path= str(data_dir/"qdrant_dir"))

    name = "rbi_guidance"
    
    if client.collection_exists(name):
        client.delete_collection(name)
    
    client.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(
            size= embeddings.shape[1],
            distance= models.Distance.COSINE
        )   
    )

    points = []
    for rec, vec in zip(records, embeddings):
        points.append(
            models.PointStruct(
                id= rec["chunk_id"],
                vector= vec.tolist(),
                payload= rec
            )
        )

    client.upsert(collection_name= name, points= points)

    print(client.count(collection_name= name))
