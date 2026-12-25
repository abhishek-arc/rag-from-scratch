from tenacity import retry
import os
from pathlib import Path
import time
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors


# Step 1: Load and chunk the source document.
# Each clause in is456_sample.txt is separated by a blank line, so splitting on
# "\n\n" keeps each rule intact instead of cutting mid-sentence.
def load_chunks(file_path: Path) -> list[str]:
    text = file_path.read_text(encoding="utf-8")
    chunks=[]
    for chunk in text.split("\n\n"):
        if chunk.strip():
            chunks.append(chunk.strip())
    return chunks


# Step 2: Embed text chunks into a 2D NumPy array (num_chunks x embedding_dim).
# Using task_type="RETRIEVAL_DOCUMENT" for stored chunks and "RETRIEVAL_QUERY"
# for questions helps the embedding model align answers with questions.
def embed_texts(
    client: genai.Client,
    texts: list[str],
    task_type: str,
    batch_size: int = 50
) -> np.ndarray:
    if not texts:
        return np.empty((0,0), dtype=np.float32)

    all_batches = []
    for start in range(0, len(texts), batch_size):
        for attempt in range(5):
            try:
                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=texts[start:start+batch_size],
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                for emb in response.embeddings:
                    all_batches.append(emb.values)
                break
            except(errors.ClientError, errors.ServerError) as exc:
                if "429" in str(exc) or isinstance(exc, errors.ServerError):
                    time.sleep(20* (attempt+1))
                else:
                    raise
        else:
            raise RuntimeError("Failed after 5 attempts")
    
    return np.vstack(all_batches).astype(np.float32)

def cosine_similarity(
    query_vec : np.ndarray, doc_matrix: np.ndarray
) -> np.ndarray:

    temp = np.dot(doc_matrix, query_vec)
    mag_doc_matrix = np.linalg.norm(doc_matrix,axis=1)
    mag_query_vec = np.linalg.norm(query_vec)
    cosim_score = (temp/mag_query_vec)/mag_doc_matrix

    return cosim_score

def retrieve(
    query: str, client: genai.Client, 
    chunks: list[str], chunk_embeddings: np.ndarray,
    top_k: int=2, min_score: float = 0.0
) -> list[tuple[str,float]]:

    query_vec = embed_texts(client,texts=[query], task_type="RETRIEVAL_QUERY")[0]
    score = cosine_similarity(query_vec, chunk_embeddings)
    top_indices = np.argsort(score)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if score[idx] >= min_score:
            results.append((chunks[idx], float(score[idx])))
    
    return results

def generate_answer(
    query: str, retrieved: list[tuple[str,float]],
    client: genai.Client
    ) -> str:

    if not retrieved:
        return "I don't know based on the provided context."
    
    context = ""
    for chunk, score in retrieved:
        context += chunk + "\n\n"

    prompt = f"""
    Question : {query}
    answer the question using only provided context, cite the clause 
    and say "I don't know based on the provided context" if the answer
    is not there

    here is the context:
    {context}"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config= types.GenerateContentConfig(temperature=0.2)
    )

    return response.text or ""
    


if __name__ == "__main__":
    load_dotenv()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    data_path = Path(__file__).parent.parent / "data" / "is456_sample.txt"
    chunks = load_chunks(data_path)

    # print(f"Loaded {len(chunks)} chunks:")
    # for i, chunk in enumerate(chunks):
    #     print(f"  [{i}] {chunk[:50]}...")

    chunk_embeddings = embed_texts(client, chunks, task_type="RETRIEVAL_DOCUMENT")
    # print(f"\nEmbeddings shape: {chunk_embeddings.shape}")
    # print(f"Chunk 0: {chunk_embeddings[0]}")

    question1 = "What is the minimum nominal cover for a 200 mm column with 12 mm bars?"
    # query_vec = embed_texts(client, texts = [question],task_type="RETRIEVAL_QUERY")[0]

    # scores = cosine_similarity(query_vec, chunk_embeddings)
    # print(scores)

    ans1 = retrieve(question1,client,chunks,chunk_embeddings,3,0.7)
    # for chunk, score in ans:
    #     print(chunk[:50] + "...,", score)

    # print(generate_answer(question1, ans1, client))

    question2 = "WHat is my name?"
    ans2 = retrieve(question2, client, chunks, chunk_embeddings, 3)

    # print(generate_answer(question2,ans2,client))

    r1 = client.models.embed_content(
        model="gemini-embedding-001",
        contents= ["HELLO","MY LADY"],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )

    print(r1.embeddings[0].values[:5])
    print(type(r1.embeddings[0].values))



