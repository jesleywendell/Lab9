import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
import numpy as np

GENERATOR_MODEL = "google/flan-t5-small"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_tokenizer = None
_generator_model = None
_embedding_model = None


def _load_generator():
    global _tokenizer, _generator_model
    if _generator_model is None:
        _tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
        _generator_model = AutoModelForSeq2SeqLM.from_pretrained(GENERATOR_MODEL)
        _generator_model.eval()
    return _tokenizer, _generator_model


def _load_embedder():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def generate_hypothetical_document(query: str) -> str:
    tokenizer, model = _load_generator()

    prompt = (
        f"You are a medical manual. Write a technical paragraph that answers "
        f"the following patient question using precise medical terminology: {query}"
    )

    inputs = tokenizer(prompt, return_tensors="pt", max_length=256, truncation=True)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def embed_text(text: str) -> np.ndarray:
    embedder = _load_embedder()
    vector = embedder.encode([text], normalize_embeddings=True)
    return np.array(vector, dtype=np.float32)
