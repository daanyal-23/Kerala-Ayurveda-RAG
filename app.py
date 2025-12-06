# app.py  — Streamlit UI for Kerala Ayurveda RAG + Agentic System
import streamlit as st
from app.rag import RAGPipeline
from app.retriever import Retriever
from app.llm import LLM
from app.agents import OutlineAgent, WriterAgent, FactCheckerAgent, ToneAgent

# new imports
from app.chunker import load_and_chunk_corpus
from app.embedder import Embedder
import numpy as np

# ---------------------------
# Initialize RAG + Agents (fixed)
# ---------------------------
@st.cache_resource
def init_system():
    # 1) Load and chunk corpus
    chunks = load_and_chunk_corpus("data/")

    # 2) Prepare texts for embedding (list of chunk texts)
    texts = [c["text"] for c in chunks]

    # 3) Embeddings
    embedder = Embedder()
    embeddings = embedder.embed(texts)  # numpy array shape (N, D)

    # 4) Build retriever with embeddings + metadata (chunks)
    retriever = Retriever(embeddings, chunks)

    # attach helpful attributes for the UI
    retriever.chunks = chunks

    def index_info():
        return {
            "n_chunks": len(chunks),
            "embedding_dim": int(embeddings.shape[1]) if len(embeddings.shape) > 1 else None,
        }

    retriever.index_info = index_info

    # 5) LLM and RAG pipeline
    llm = LLM()
    rag = RAGPipeline(retriever, llm)

    # 6) Agents
    outline_agent = OutlineAgent()
    writer_agent = WriterAgent(rag)
    fact_agent = FactCheckerAgent()
    tone_agent = ToneAgent()

    return rag, outline_agent, writer_agent, fact_agent, tone_agent


# create system
rag, outline_agent, writer_agent, fact_agent, tone_agent = init_system()

st.set_page_config(page_title="Kerala Ayurveda RAG System", layout="wide")
st.title("🌿 Kerala Ayurveda — RAG & Agentic Content Generator")


# ---------------------------
# Sidebar Navigation
# ---------------------------
page = st.sidebar.selectbox(
    "Select Mode",
    ["RAG Q&A", "Generate Article (Agentic)", "Browse Corpus Info"]
)


# ---------------------------
# PAGE 1 — Strict RAG Q&A
# ---------------------------
if page == "RAG Q&A":
    st.header("🔍 Ask a Question (Strict RAG)")

    query = st.text_input("Enter an Ayurvedic question:", "")

    if st.button("Get Answer") and query.strip():
        with st.spinner("Retrieving information from the Ayurveda corpus..."):
            result = rag.answer(query)

        st.subheader("Answer")
        st.write(result["answer"])

        st.subheader("Citations (Top Retrieved Chunks)")
        for c in result["citations"]:
            score = c.get("score", None)
            score_str = f"{score:.4f}" if isinstance(score, (float, int)) else str(score)
            st.markdown(
                f"- **{c['doc_name']}** — `{c['chunk_id']}` (score: {score_str})"
            )

        st.subheader("Retrieved Chunks (Full Text)")
        for item in result.get("retrieved_full", []):
            meta = item["metadata"]
            st.markdown(f"### 📄 {meta['doc_name']} — `{meta['chunk_id']}`")
            st.write(meta["text"])
            st.markdown("---")


# ---------------------------
# PAGE 2 — Agentic Article Generator
# ---------------------------
elif page == "Generate Article (Agentic)":
    st.header("📝 Generate a Grounded Ayurveda Article")

    brief = st.text_input("Enter article brief/topic:", "Calming Pitta Imbalance")

    if st.button("Generate Article"):
        with st.spinner("Running multi-agent Ayurveda content pipeline..."):

            # Step 1 — Outline Agent
            outline = outline_agent.run(brief)

            # Step 2 — Extractive Writer Agent
            draft = writer_agent.run(outline)

            # Step 3 — Fact Checker
            fact_check = fact_agent.run(draft)

            # Step 4 — Tone Agent (light modification)
            polished = tone_agent.run(draft)

        st.subheader("🧾 Final Grounded Article")
        st.write(polished)

        st.subheader("🔍 Fact-Check Summary")
        st.info(fact_check)

        st.subheader("📋 Outline Used")
        st.json(outline)


# ---------------------------
# PAGE 3 — Corpus Browser
# ---------------------------
elif page == "Browse Corpus Info":
    st.header("📚 Corpus Browser")

    st.markdown("""
    Browse the loaded Ayurveda corpus to understand where the RAG system pulls its answers from.
    Useful for debugging retrieval or verifying grounding.
    """)

    retriever = rag.retriever
    index_info = retriever.index_info()

    st.subheader("Index Statistics")
    st.json(index_info)

    st.subheader("Sample of Loaded Chunks")
    all_chunks = retriever.chunks

    for i, ch in enumerate(all_chunks[:20]):  # show first 20 chunks

    # Handle two possible chunk formats:
    # Format A: ch = {"text": "...", "metadata": {...}}
    # Format B: ch = {"text": "...", "doc_name": "...", "chunk_id": "..."}

        if "metadata" in ch:
            meta = ch["metadata"]
            doc_name = meta.get("doc_name", "unknown_doc")
            chunk_id = meta.get("chunk_id", f"chunk_{i}")
            text = meta.get("text", ch.get("text", ""))
        else:
            doc_name = ch.get("doc_name", "unknown_doc")
            chunk_id = ch.get("chunk_id", f"chunk_{i}")
            text = ch.get("text", "")

        st.markdown(f"### {i+1}. {doc_name} — `{chunk_id}`")
        st.write(text)
        st.markdown("---")

