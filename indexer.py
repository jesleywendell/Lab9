import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from data.documents import DOCUMENTS

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
INDEX_PATH = "hnsw_index.faiss"


def build_index(documents: list[str]) -> tuple[faiss.IndexHNSWFlat, np.ndarray]:
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(documents, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    index = faiss.IndexHNSWFlat(EMBEDDING_DIM, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    print(f"Index built with {index.ntotal} vectors and saved to '{INDEX_PATH}'.")

    return index, embeddings


def load_index() -> faiss.IndexHNSWFlat:
    return faiss.read_index(INDEX_PATH)


if __name__ == "__main__":
    build_index(DOCUMENTS)
