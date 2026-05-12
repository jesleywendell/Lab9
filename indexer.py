import hnswlib
import numpy as np
from sentence_transformers import SentenceTransformer
from data.documents import DOCUMENTS

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
INDEX_PATH = "hnsw_index.bin"


def build_index(documents: list[str]) -> hnswlib.Index:
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(documents, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    index = hnswlib.Index(space="cosine", dim=EMBEDDING_DIM)
    index.init_index(max_elements=len(documents), ef_construction=HNSW_EF_CONSTRUCTION, M=HNSW_M)
    index.add_items(embeddings, list(range(len(documents))))
    index.save_index(INDEX_PATH)

    print(f"Index built with {index.element_count} vectors and saved to '{INDEX_PATH}'.")
    return index


def load_index() -> hnswlib.Index:
    index = hnswlib.Index(space="cosine", dim=EMBEDDING_DIM)
    index.load_index(INDEX_PATH)
    return index


if __name__ == "__main__":
    build_index(DOCUMENTS)
