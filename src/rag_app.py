import os
import json
import numpy as np
from pathlib import Path
from google import genai
from google.genai import types
from google.genai import errors
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder
from minimal_rag import embed_texts, cosine_similarity
from hybrid import rrf_merge
from bm25 import bm25_search, build_bm25_stats
from reranker import rerank
from query_rewrite import rewrite_query
from collections import Counter


def retrieve_record(
    query: str, client: genai.Client,
    records: list[dict], embeddings: np.ndarray,
    top_k: int =3, min_score: float = 0.0
    ) -> list[tuple[dict, float]]:

    query_vec = embed_texts(client, texts=[query], task_type="RETRIEVAL_QUERY")[0]

    scores = cosine_similarity(query_vec, embeddings)
    top_score_index = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_score_index:
        if scores[idx] >= min_score:
            block = (records[idx], float(scores[idx]))
            results.append(block)

    return results

def hybrid_retriever(
    query: str, client: genai.Client,
    records: list[dict], embeddings: np.ndarray,
    bm25_stats: tuple[list[Counter], Counter, float],
    top_k: int =3, min_score: float = 0.0
) -> list[tuple[dict,float]]:

    dense_retrieval = retrieve_record(query, client, records, embeddings, 10, 0)

    doc_tfs, doc_freqs, avg_dl = bm25_stats
    bm25_retrieval = bm25_search(query, records, doc_tfs, doc_freqs, avg_dl, 10)

    ranked_lists = [dense_retrieval, bm25_retrieval]

    results = rrf_merge(ranked_lists, top_k=top_k)

    return results

def generate_answer(
    query: str, retrieved: list[tuple[dict, float]],
    client: genai.Client
) -> str:

    if not retrieved:
        return "I do not know based on the provided context!"
    context = ""
    for record, score in retrieved:
        context += "source: " + record["source"] + "\n"
        context += "section: " + record["section"] + "\n"
        context += record["text"] + "\n\n"
    
    prompt = f"""
    Question: {query}
    Here is the question. Answer the question by the following given context
    strictly. If you can't find answer in the given context, just tell
    "I do not know based on the provided context".
    You must also cite the source(s) and section(s) used while answering

    Here is the context:
    {context}"""

    models = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
    
    for model in models:
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config= types.GenerateContentConfig(temperature=0.0)
            )
            return response.text or ""
        except errors.ServerError:
            print("Model Unavailable! Trying with another model...")
    
    raise RuntimeError("All given models unavailable right now")

if __name__ == "__main__":
    load_dotenv()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    reranker_model = CrossEncoder("BAAI/bge-reranker-base")

    index_dir = Path(__file__).parent.parent/"data"/"index"
    records = json.loads((index_dir/"records.json").read_text(encoding="utf-8"))
    embeddings = np.load(index_dir/"embeddings.npy")

    docs = []
    for record in records:
        # docs.append(record["text"])
        docs.append(record["contextual_text"])

    bm25_stats = build_bm25_stats(docs)


    history = []

    while True:
        raw_query = input("What is your question? ").strip()
        if not raw_query:
            continue
        if raw_query == "exit":
            break

        search_query = rewrite_query(raw_query,history,client)

        results_hybrid = hybrid_retriever(search_query, client, records, embeddings,bm25_stats, top_k=10)

        retrieved = rerank(search_query, results_hybrid, reranker_model)

        answer = generate_answer(search_query, retrieved, client)
        print(answer + "\n\n")

        history.append({"role": "user", "content": raw_query})
        history.append({"role": "assistant", "content": answer})



