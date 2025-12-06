import faiss
import numpy as np
from app.utils import env

TOP_K = int(env("TOP_K_RETRIEVAL", 5))

class Retriever:
    def __init__(self, embeddings, metadata):
        self.metadata = metadata
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

    def query(self, query_embedding, top_k=TOP_K):
        distances, indices = self.index.search(np.array([query_embedding]), top_k)
        
        return [
            { "metadata": self.metadata[idx], "score": float(distances[0][i]) }
            for i, idx in enumerate(indices[0])
        ]
