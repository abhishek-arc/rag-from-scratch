from pathlib import Path
import json
import re
from collections import Counter
import numpy as np
import math

def tokenize(text: str) -> list[str]:

    tokens = re.findall(r"[a-z0-9]+", text.lower())

    return tokens

def build_bm25_stats(docs: list[str]
) -> tuple[list[Counter], Counter, float]:

    if not docs:
        return ([], Counter(), 0.0)

    # tokens = []
    # for doc in docs:
    #     tokens.append(tokenize(doc))

    # doc_tfs = []
    # for token in tokens:
    #     counts = Counter(token)
    #     doc_tfs.append(counts)

    # words_doc_wise = []
    # for token in tokens:
    #     unique = set(token)
    #     words_doc_wise.extend(unique)
    
    # doc_frqs = Counter(words_doc_wise)

    # total_tokens = 0
    # for doc_token in tokens:
    #     total_tokens += len(doc_token)

    total_words = 0
    doc_tfs = []
    doc_freqs = Counter()

    for doc in docs:
        tokens = tokenize(doc)
        doc_tfs.append(Counter(tokens))
        doc_freqs.update(set(tokens))
        total_words += len(tokens)


    avg_dl = total_words/ len(docs)

    return (doc_tfs, doc_freqs, avg_dl)

def bm25_scores(
    query: str,
    doc_tfs: list[Counter], doc_freqs: Counter, avg_dl: float,
    k1: float = 1.5, b: float = 0.75
) -> np.ndarray:

    if not doc_tfs or avg_dl == 0:
        return np.zeros(len(doc_tfs), dtype= np.float32)

    n_docs = len(doc_tfs)
    query_tokens = tokenize(query)

    scores = np.zeros(n_docs, dtype=np.float32)

    for i, tf_map in enumerate(doc_tfs):
        doc_length = tf_map.total()
        score =  0.0
        for q in query_tokens:
            tf = tf_map[q]
            if tf == 0:
                continue
            df = doc_freqs[q]
            idf = math.log(((n_docs-df+0.5)/(df + 0.5)) + 1)
            term_score = idf* tf*(k1+1)/(tf + k1* (1-b+ b* doc_length/avg_dl))
            score += term_score
        scores[i] = score

    return scores

def bm25_search(
    query: str, records: list[dict],
    doc_tfs: list[Counter], doc_freqs: Counter, avg_dl: float,
    top_k : int = 3
) -> list[tuple[dict,float]]:

    scores = bm25_scores(query, doc_tfs, doc_freqs, avg_dl)
    top_idx = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_idx:
        if scores[idx] > 0:
            results.append((records[idx], float(scores[idx])))

    return results


if __name__ == "__main__":

    index_dir = Path(__file__).parent.parent /"data"/"index"

    records = json.loads((index_dir/"records.json").read_text(encoding="utf-8"))

    chunks = []
    for record in records:
        chunks.append(record["contextual_text"])

    doc_tfs, doc_freqs, avg_dl = build_bm25_stats(chunks)

    # print(avg_dl)
    # print(doc_freqs["guidance"])
    # print(doc_freqs["sutras"])

    query = "cgmfintech email suggestions"
    results = bm25_search(query, records, doc_tfs, doc_freqs, avg_dl)

    for record, score in results:
        print(score)
        print(record["section"])
        print(record["text"][:80])

    score1 = np.sort(bm25_scores(query, doc_tfs, doc_freqs, avg_dl))
    print(score1)

    query = "Seven Sutras FREE-AI"
    results = bm25_search(query, records, doc_tfs, doc_freqs, avg_dl)

    for record, score in results:
        print(score)
        print(record["section"])
        print(record["text"][:80])

    


    