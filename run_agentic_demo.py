from app.chunker import load_and_chunk_corpus
from app.embedder import Embedder
from app.retriever import Retriever
from app.llm import LLM
from app.rag import RAGPipeline
from app.agents import OutlineAgent, WriterAgent, FactCheckerAgent, ToneAgent

# Load corpus
chunks = load_and_chunk_corpus("data/")
texts = [c["text"] for c in chunks]

embedder = Embedder()
embeddings = embedder.embed(texts)
retriever = Retriever(embeddings, chunks)
llm = LLM()
rag = RAGPipeline(retriever, llm)

# Agents
outline_agent = OutlineAgent()
writer = WriterAgent(rag)
fact_checker = FactCheckerAgent()
tone = ToneAgent()

brief = "Calming Pitta imbalance"
outline = outline_agent.run(brief)

draft = writer.run(outline)
checked = fact_checker.run(draft)
final = tone.run(draft)

print("\n=== FINAL ARTICLE ===\n")
print(final)

print("\n=== FACT CHECK ===\n", checked)
