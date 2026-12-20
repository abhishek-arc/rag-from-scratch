from collections import defaultdict

def rrf_merge(
    ranked_lists: list[list[tuple[dict,float]]],
    k: int =60, top_k: int = 3
) -> list[tuple[dict, float]]:

    rrf_scores = defaultdict(float)
    record_by_cid = {}

    for ranked_list in ranked_lists:
        for rank, (record, score) in enumerate(ranked_list, start=1):
            rrf_scores[record["chunk_id"]] += 1/(k+rank)
            record_by_cid[record["chunk_id"]] = record

    top_pairs = sorted(rrf_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]

    results = []
    for cid, score in top_pairs:
        results.append((record_by_cid[cid], score))

    return results


if __name__ == "__main__":

    list_a = [({"chunk_id": 0, "text": "A"}, 0.9), ({"chunk_id": 1, "text": "B"}, 0.7)]

  
    list_b = [({"chunk_id": 1, "text": "B"}, 8.0), ({"chunk_id": 2, "text": "C"}, 4.0)]

    ranked_lists = [list_a, list_b]

    results = rrf_merge(ranked_lists)
    print(results)

    



    
