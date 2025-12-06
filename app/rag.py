# app/rag.py
import re
import textwrap
from app.embedder import Embedder
from app.utils import env

TOP_K_FOR_PROMPT = int(env("TOP_K_FOR_PROMPT", 4))


class RAGPipeline:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self.embedder = Embedder()

    def build_prompt(self, query, contexts):
        """
        Build a strict prompt that forces the model to use ONLY the provided contexts.
        The model must NOT infer or extrapolate. If unsupported, reply exactly:
        "I don't know – not enough information in the corpus."
        Also instruct the model to put inline citations for each factual sentence.
        """
        ctx = ""
        for i, c in enumerate(contexts, start=1):
            meta = c["metadata"]
            ctx += f"[{i}] {meta['doc_name']} :: {meta['chunk_id']}\n{meta['text']}\n\n"

        prompt = textwrap.dedent(
            f"""
            You are a STRICT Kerala Ayurveda RAG assistant.

            RULES YOU MUST FOLLOW:
            1. You may ONLY answer using the exact facts stated in the CONTEXT BLOCKS below.
            2. If the answer is not explicitly stated in the context, respond EXACTLY:
               "I don't know – not enough information in the corpus."
            3. Every factual sentence MUST include a citation in the form: [n] where n is the context number.
            4. YOU MUST NOT:
               - Infer benefits or claims not explicitly mentioned in the contexts,
               - Combine or link different contexts unless that link is explicitly present in the texts,
               - Reinterpret product marketing as clinical or dosha theory unless the corpus does so.

            QUESTION:
            {query}

            CONTEXT BLOCKS:
            {ctx}

            TASK:
            - If the answer can be fully supported by the context blocks, provide a concise answer (max ~300 words),
              and ensure each factual sentence has at least one citation [n].
            - Otherwise, output exactly:
              I don't know – not enough information in the corpus.
            """
        )

        return prompt

    def enforce_citation_rules(self, answer_text):
        """
        Post-processing: ensure each substantive sentence has a numeric citation [n].
        If any substantive sentence lacks a citation, return the fallback response.
        """
        fallback = "I don't know – not enough information in the corpus."

        # Split into sentences (simple heuristic)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer_text) if s.strip()]

        for s in sentences:
            # Skip very short sentences (headers, one-word replies)
            if len(s.split()) < 4:
                continue
            # Require a citation like [1], [2], etc.
            if not re.search(r"\[\d+\]", s):
                return fallback

        return answer_text

    def answer(self, query):
        # embed query
        query_emb = self.embedder.embed_query(query)

        # retrieve a candidate set (we ask for more but only include top N in the prompt)
        retrieved = self.retriever.query(query_emb, top_k=max(TOP_K_FOR_PROMPT, 8))

        # select top contexts to include in the prompt
        contexts_for_prompt = retrieved[:TOP_K_FOR_PROMPT]

        # build strict prompt and call LLM
        prompt = self.build_prompt(query, contexts_for_prompt)
        raw_answer = self.llm.generate(prompt)

        # enforce citation rules (falls back to safe response if violated)
        final_answer = self.enforce_citation_rules(raw_answer.strip())

        # prepare concise citation list for UI/printing
        citations = []
        for r in contexts_for_prompt:
            m = r["metadata"]
            citations.append({
                "doc_name": m.get("doc_name"),
                "chunk_id": m.get("chunk_id"),
                "score": r.get("score", None)
            })

        return {
            "answer": final_answer,
            "citations": citations,
            "retrieved_full": retrieved  # useful for debugging / UI
        }
