# run_rag_demo.py
from app.chunker import load_and_chunk_corpus
from app.embedder import Embedder
from app.retriever import Retriever
from app.llm import LLM
from app.rag import RAGPipeline

def main():
    print("Loading chunks...")
    chunks = load_and_chunk_corpus("data/")
    texts = [c["text"] for c in chunks]

    print(f"Total chunks loaded: {len(chunks)}")

    # Embeddings
    embedder = Embedder()
    embeddings = embedder.embed(texts)

    # Build retriever
    retriever = Retriever(embeddings, chunks)

    # LLM
    llm = LLM()

    # RAG pipeline
    rag = RAGPipeline(retriever, llm)

    # Example query
    query = "What are the key benefits of balancing Pitta dosha?"
    print("\nQUERY:", query, "\n")

    result = rag.answer(query)

    print("\n=== ANSWER ===\n")
    print(result["answer"])
    print("\n=== CITATIONS (top contexts used in prompt) ===\n")
    for c in result["citations"]:
        print(f"- {c['doc_name']} :: {c['chunk_id']}  (score: {c['score']})")

if __name__ == "__main__":
    main()
