from transformers import T5ForConditionalGeneration, T5Tokenizer
from sentence_transformers import SentenceTransformer
import numpy as np

GENERATOR_MODEL = "google/flan-t5-base"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_generator_model = None
_tokenizer = None
_embedding_model = None


def _load_generator():
    global _generator_model, _tokenizer
    if _generator_model is None:
        _tokenizer = T5Tokenizer.from_pretrained(GENERATOR_MODEL)
        _generator_model = T5ForConditionalGeneration.from_pretrained(GENERATOR_MODEL)
    return _generator_model, _tokenizer


def _load_embedder():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def generate_hypothetical_document(query: str) -> str:
    model, tokenizer = _load_generator()

    prompt = (
        f"You are a medical manual. Write a technical paragraph that answers the following "
        f"patient question using precise medical terminology: {query}"
    )

    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        num_beams=4,
        early_stopping=True,
    )

    hypothetical_doc = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return hypothetical_doc


def embed_text(text: str) -> np.ndarray:
    embedder = _load_embedder()
    vector = embedder.encode([text], normalize_embeddings=True)
    return np.array(vector, dtype=np.float32)
