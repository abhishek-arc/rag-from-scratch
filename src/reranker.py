from sentence_transformers import CrossEncoder
import numpy as np
import json
from pathlib import Path
from google import genai
from dotenv import load_dotenv
import os


def rerank(
    query: str, 
    candidates: list[tuple[dict,float]],
    reranker: CrossEncoder,
    top_k: int =3
) -> list[tuple[dict, float]]:

    if not candidates:
        return []
    
    pairs = []
    for rec, score in candidates:
        pairs.append((query, rec["contextual_text"]))
    
    scores = reranker.predict(pairs)
    idx_order = np.argsort(scores)[::-1][:top_k]

    result = []
    for idx in idx_order:
        result.append((candidates[idx][0], float(scores[idx])))

    return result

if __name__ == "__main__":

    from rag_app import hybrid_retriever
    from bm25 import build_bm25_stats

    load_dotenv()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    index_dir = Path(__file__).parent.parent/"data"/"index"
    records = json.loads((index_dir/"records.json").read_text(encoding="utf-8"))
    embeddings = np.load(index_dir/"embeddings.npy")

    docs = []
    for record in records:
        # docs.append(record["text"])
        docs.append(record["contextual_text"])

    bm25_stats = build_bm25_stats(docs)

    ask = input("What is you question? ").strip()

    results_hybrid = hybrid_retriever(ask, client, records, embeddings,bm25_stats,top_k=10)

    # print(results_hybrid[0][0]["chunk_id"])
    # print(results_hybrid[1][0]["chunk_id"])
    # print(results_hybrid[2][0]["chunk_id"])

    for rec, score in results_hybrid:
        print({f'chunk id: {rec["chunk_id"]}'})

    print("\n-------------------------\n")

    results_rerank = rerank(ask, results_hybrid, model)

    for rec, score in results_rerank:
        print({f'chunk id: {rec["chunk_id"]}'})

    pairs = []
    for rec, score in results_hybrid:
        pairs.append((ask, rec["contextual_text"]))
    
    scores = model.predict(pairs)

    for idx in range(len(results_hybrid)):
        print(f'chunk id: {results_hybrid[idx][0]["chunk_id"]} | score: {scores[idx]}')
