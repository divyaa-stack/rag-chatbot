"""Embedding model. OpenAI embeddings when a key is set; otherwise a local
hashing-based embedding so the app works with no API key or downloads."""
import os

import numpy as np
from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import HashingVectorizer


class LocalHashEmbeddings(Embeddings):
    def __init__(self, n_features: int = 2**12):
        self.vectorizer = HashingVectorizer(n_features=n_features, ngram_range=(1, 2),
                                            alternate_sign=False, norm="l2", stop_words="english")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return np.asarray(self.vectorizer.transform(texts).todense()).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def get_embeddings() -> Embeddings:
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model="text-embedding-3-small")
    return LocalHashEmbeddings()
