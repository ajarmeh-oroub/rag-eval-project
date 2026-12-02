from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def embed(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode(texts)
        return embeddings

    def embed_one(self, text: str) -> np.ndarray:
        return self.model.encode([text])[0]