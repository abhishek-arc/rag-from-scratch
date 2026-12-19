from pathlib import Path
import json
import re
from collections import Counter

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



if __name__ == "__main__":

    index_dir = Path(__file__).parent.parent /"data"/"index"

    records = json.loads((index_dir/"records.json").read_text(encoding="utf-8"))

    chunks = []
    for record in records:
        chunks.append(record["text"])

    doc_tfs, doc_freqs, avg_dl = build_bm25_stats(chunks)

    print(avg_dl)
    print(doc_freqs["guidance"])
    print(doc_freqs["sutras"])


    