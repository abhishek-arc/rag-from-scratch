import os
import json
import numpy as np
from pathlib import Path
from google import genai
from dotenv import load_dotenv
from google.genai import errors
from google.genai import types
from sentence_transformers import CrossEncoder



def rewrite_query(
    query: str,
    history: list[dict],
    client: genai.Client
) -> str:

    if not history:
        return query


    instructions = f"""
    given is the chat history and latest query from the user
    rewrite the latest question into standalone search query using the 
    conversation history.
    DO NOT ANSWER THE QUESTION
    if the latest question is already standalone, return as-is.

    chat history = {history[-6:]}
    latest question: {query}

    """

    response = client.models.generate_content(
        model = "gemini-3.5-flash-lite",
        contents = instructions,
        config=types.GenerateContentConfig(temperature=0.0)
    )

    return (response.text or query).strip()


if __name__ == "__main__":

    from rag_app import generate_answer, hybrid_retriever
    from reranker import rerank
    from bm25 import build_bm25_stats

    load_dotenv()

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    reranker_model = CrossEncoder("BAAI/bge-reranker-base")

    index_dir = Path(__file__).parent.parent/"data"/"index"
    records = json.loads((index_dir/"records.json").read_text(encoding="utf-8"))
    embeddings = np.load(index_dir/"embeddings.npy")

    history = []

    docs = []
    for record in records:
        docs.append(record["contextual_text"])

    bm25_stats = build_bm25_stats(docs)

    while True:

        raw_query = input("What is your question? ").strip()

        if not raw_query:
            continue
        if raw_query == "exit":
            break

        search_query = rewrite_query(raw_query, history, client)
        print(search_query)

        results_hybrid = hybrid_retriever(search_query, client, records, embeddings, bm25_stats, top_k=10)

        retrieved = rerank(search_query, results_hybrid, reranker_model)

        answer = generate_answer(
            query= search_query,
            retrieved=retrieved,
            client=client
        )

        print(answer)

        history.append({"role": "user", "content": raw_query})
        history.append({"role": "assistant", "content": answer})

        # print(history)


    