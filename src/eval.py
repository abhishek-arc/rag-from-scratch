import os
import json
import numpy as np
from pathlib import Path
from google import genai
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder
from rag_app import retrieve_record, hybrid_retriever
from bm25 import bm25_search, build_bm25_stats
from reranker import rerank


def evaluate(
    search_fun, 
    eval_set: list[dict],
    top_k: int = 3,
    verbose: bool = False
) -> tuple[float, float]:

    rr_sums = 0
    hits = 0

    for item in eval_set:
        ranked_list = search_fun(item["question"], top_k)
        matched_rank = None
        for rank, (rec, score) in enumerate(ranked_list, start=1):
            if rec["chunk_id"] in item["expected_ids"]:
                hits += 1
                rr_sums += 1/rank
                matched_rank = rank
                break
        if verbose and matched_rank != 1:
            retrieved = [(rec["chunk_id"], round(score,3)) for rec, score in ranked_list]
            print(f'Q: {item["question"]}')
            print(f"  expected={item['expected_ids']}, matched_rank={matched_rank}, retrieved={retrieved}\n")


    mrr = rr_sums/len(eval_set)
    hit_k = hits/len(eval_set)

    return (hit_k, mrr)

if __name__ == "__main__":
    load_dotenv()
    genai_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    reranker_model1 = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranker_model2 = CrossEncoder("BAAI/bge-reranker-base")

    data_dir = Path(__file__).parent.parent/"data"
    main_dir = Path(__file__).parent.parent

    records = json.loads((data_dir/"index"/"records.json").read_text(encoding="utf-8"))
    embeddings = np.load(data_dir/"index"/"embeddings.npy")
    eval_set = json.loads((main_dir/"evals"/"rbi_eval.json").read_text(encoding="utf-8"))


    docs = []
    for record in records:
        docs.append(record["contextual_text"])

    doc_tfs, doc_freqs, avg_dl = build_bm25_stats(docs=docs)
    bm25_stats = (doc_tfs, doc_freqs, avg_dl)
    
    dense_fn = lambda q, k: retrieve_record(
        query=q, client=genai_client, records=records,
        embeddings=embeddings, top_k=k, min_score=0.0
    )

    bm25_fn = lambda q, k: bm25_search(
        query= q, records=records,
        doc_tfs=doc_tfs , doc_freqs= doc_freqs, avg_dl=avg_dl ,
        top_k=k
    )
    
    hybrid_fn = lambda q, k: hybrid_retriever(
        query=q, client=genai_client,
        records=records, embeddings=embeddings,
        bm25_stats=bm25_stats,
        top_k=k, min_score=0.0
    )

    rerank_fn1 = lambda q, k: rerank(
        query=q, candidates=hybrid_retriever(
            query=q, client=genai_client,
            records=records,embeddings=embeddings,
            bm25_stats=bm25_stats,top_k=10
        ),
        reranker=reranker_model1,
        top_k=k
    )
    rerank_fn2 = lambda q, k: rerank(
        query=q, candidates=hybrid_retriever(
            query=q, client=genai_client,
            records=records,embeddings=embeddings,
            bm25_stats=bm25_stats,top_k=10
        ),
        reranker=reranker_model2,
        top_k=k
    )

    


    # hit_k, mrr = evaluate(dense_fn, eval_set=eval_set,top_k=3)
    # print(f'dense_retrieval: {hit_k}, {mrr}')
    # hit_k, mrr = evaluate(bm25_fn, eval_set=eval_set,top_k=3)
    # print(f'bm25_retrieval: {hit_k}, {mrr}')
    # hit_k, mrr = evaluate(hybrid_fn, eval_set=eval_set,top_k=3)
    # print(f'hybrid_retrieval: {hit_k}, {mrr}')
    # hit_k, mrr = evaluate(rerank_fn1, eval_set=eval_set,top_k=3)
    # print(f'rerankmodel1_retrieval: {hit_k}, {mrr}')
    hit_k, mrr = evaluate(rerank_fn2, eval_set=eval_set,top_k=3,  verbose=True)
    print(f'rerankmodel2_retrieval: {hit_k}, {mrr}')
    