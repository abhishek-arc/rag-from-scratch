import os
import json
import numpy as np
from pathlib import Path
from google import genai
from google.genai import types
from google.genai import errors
from dotenv import load_dotenv
from minimal_rag import embed_texts, cosine_similarity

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

    index_dir = Path(__file__).parent.parent/"data"/"index"
    records = json.loads((index_dir/"records.json").read_text(encoding="utf-8"))
    embeddings = np.load(index_dir/"embeddings.npy")



    # print(len(results))
    # print(results[0][1])
    # print(results[0][0]["text"][:80])

    while True:
        ask = input("What is you question? ").strip()
        if not ask:
            continue
        if ask == "exit":
            break

        results = retrieve_record(ask, client, records, embeddings)

        answer = generate_answer(ask, results, client)

        print(answer + "\n\n")


