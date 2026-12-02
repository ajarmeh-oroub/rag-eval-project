from typing import List

import numpy as np


class VectorStore:
    def __init__(self):
        self.chunks = []
        self.embeddings = []

    def search(self, query_embedding, top_k=3) -> List:
        results = []
        a = np.array(query_embedding)
        similarity_arr = []

        for index, embed in enumerate(self.embeddings):
            b = np.array(embed)
            similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            similarity_arr.append((index, similarity))

        sorted_sims = sorted(similarity_arr, key=lambda x: x[1], reverse=True)
        top_k_elements = sorted_sims[:top_k]

        for ele in top_k_elements:
            results.append(self.chunks[ele[0]])

        return results

    def store(self, chunks: List[str], embeddings: np.ndarray):
        self.chunks.extend(chunks)
        self.embeddings = embeddings