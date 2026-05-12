import numpy as np
import hnswlib
from data.documents import DOCUMENTS


def retrieve_top_k(index: hnswlib.Index, query_vector: np.ndarray, k: int = 10) -> list[tuple[int, float, str]]:
    labels, distances = index.knn_query(query_vector, k=k)

    results = []
    for idx, dist in zip(labels[0], distances[0]):
        similarity = 1.0 - float(dist)
        results.append((int(idx), similarity, DOCUMENTS[int(idx)]))

    return results


def print_retrieval_results(results: list[tuple[int, float, str]]):
    print("\n" + "=" * 60)
    print("BI-ENCODER RETRIEVAL — TOP-10 RESULTS")
    print("=" * 60)
    for rank, (idx, score, doc) in enumerate(results, start=1):
        print(f"\nRank {rank} | Doc #{idx} | Score: {score:.4f}")
        print(f"  {doc[:120]}...")
    print("=" * 60)
