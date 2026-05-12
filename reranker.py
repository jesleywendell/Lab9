from sentence_transformers import CrossEncoder

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_cross_encoder = None


def _load_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
    return _cross_encoder


def rerank(query: str, candidates: list[tuple[int, float, str]], top_k: int = 3) -> list[tuple[int, float, str]]:
    model = _load_cross_encoder()

    pairs = [(query, doc) for _, _, doc in candidates]
    scores = model.predict(pairs)

    scored = [(candidates[i][0], float(scores[i]), candidates[i][2]) for i in range(len(candidates))]
    scored.sort(key=lambda x: x[1], reverse=True)

    return scored[:top_k]


def print_reranked_results(results: list[tuple[int, float, str]]):
    print("\n" + "=" * 60)
    print("CROSS-ENCODER RE-RANKING — TOP-3 FINAL RESULTS")
    print("=" * 60)
    for rank, (idx, score, doc) in enumerate(results, start=1):
        print(f"\nRank {rank} | Doc #{idx} | Cross-Encoder Score: {score:.4f}")
        print(f"  {doc}")
    print("=" * 60)
    print("\nThese documents would be injected into the LLM context.")
