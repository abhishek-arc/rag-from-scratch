import os
from qdrant_client import QdrantClient, models
import json
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from minimal_rag import embed_texts

def ingest_to_qdrant(
    qdrant: QdrantClient,
    collection_name: str,
    records: list[dict], embeddings: np.ndarray
) -> None:
    
    qdrant.create_collection(
        collection_name= collection_name,
        vectors_config= models.VectorParams(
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
    
    qdrant.upsert(collection_name= collection_name, points= points)

def qdrant_search(
    qdrant: QdrantClient,
    collection_name: str,
    query_vec: np.ndarray, 
    top_k: int = 3, 
    query_filter: models.Filter | None = None
) -> list[tuple[dict, float]]:

    hits = qdrant.query_points(
        collection_name= collection_name,
        query= query_vec.tolist(),
        query_filter= query_filter, limit= top_k,
        with_payload=True
    )

    results = []

    for hit in hits.points:
        results.append((hit.payload, float(hit.score)))

    return results

if __name__  == "__main__":
    load_dotenv()

    genai_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    data_dir = Path(__file__).parent.parent/"data"

    records = json.loads((data_dir/"index"/"records.json").read_text(encoding="utf-8"))
    embeddings = np.load(data_dir/"index"/"embeddings.npy")

    qdrant_client = QdrantClient(path= str(data_dir/"qdrant_dir"))

    name = "rbi_guidance"
    
    if not qdrant_client.collection_exists(name):
        ingest_to_qdrant(qdrant_client, name, records, embeddings)
    
    query = "What are the Seven Sutras or objectives?"

    query_vec = embed_texts(client= genai_client, texts=[query], 
                            task_type="RETRIEVAL_QUERY")[0]

    # print(qdrant_client.count(collection_name= name))

    results = qdrant_search(
        qdrant=qdrant_client,
        collection_name=name,
        query_vec= query_vec,
        query_filter= models.Filter(
            must= [models.FieldCondition(
                key="chunk_id",
                range= models.Range(lte=5)
            )]
        )
    )

    for rec, score in results:
        print(f'chunk_id: {rec["chunk_id"]}, score: {score}')

    qdrant_client.close()

