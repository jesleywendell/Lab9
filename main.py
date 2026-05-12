import os
from indexer import build_index, load_index, INDEX_PATH
from hyde import generate_hypothetical_document, embed_text
from retriever import retrieve_top_k, print_retrieval_results
from reranker import rerank, print_reranked_results
from data.documents import DOCUMENTS

TOP_K_RETRIEVE = 10
TOP_K_FINAL = 3


def run_pipeline(query: str):
    print(f"\nUser query: \"{query}\"")

    if os.path.exists(INDEX_PATH):
        index = load_index()
        print(f"Loaded existing index from '{INDEX_PATH}'.")
    else:
        index, _ = build_index(DOCUMENTS)

    print("\n[Step 2] Generating hypothetical document via HyDE...")
    hypothetical_doc = generate_hypothetical_document(query)
    print(f"Hypothetical document:\n  {hypothetical_doc}")

    hyde_vector = embed_text(hypothetical_doc)

    print("\n[Step 3] Retrieving top-10 via bi-encoder + HNSW...")
    candidates = retrieve_top_k(index, hyde_vector, k=TOP_K_RETRIEVE)
    print_retrieval_results(candidates)

    print("\n[Step 4] Re-ranking with cross-encoder...")
    final_results = rerank(query, candidates, top_k=TOP_K_FINAL)
    print_reranked_results(final_results)


if __name__ == "__main__":
    query = "dor de cabeça latejante e luz incomodando"
    run_pipeline(query)
