from sentence_transformers import SentenceTransformer
from app.utils import env

HF_MODEL = env("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

class Embedder:
    def __init__(self, model_name=HF_MODEL):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts):
        return self.model.encode(texts, convert_to_numpy=True)

    def embed_query(self, query):
        return self.model.encode([query], convert_to_numpy=True)[0]
