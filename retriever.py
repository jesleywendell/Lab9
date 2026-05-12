import numpy as np
from data.documents import DOCUMENTS


def retrieve_top_k(index, query_vector: np.ndarray, k: int = 10) -> list[tuple[int, float, str]]:
    distances, indices = index.search(query_vector, k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx != -1:
            results.append((idx, float(dist), DOCUMENTS[idx]))

    return results


def print_retrieval_results(results: list[tuple[int, float, str]]):
    print("\n" + "=" * 60)
    print("BI-ENCODER RETRIEVAL — TOP-10 RESULTS")
    print("=" * 60)
    for rank, (idx, score, doc) in enumerate(results, start=1):
        print(f"\nRank {rank} | Doc #{idx} | Score: {score:.4f}")
        print(f"  {doc[:120]}...")
    print("=" * 60)
