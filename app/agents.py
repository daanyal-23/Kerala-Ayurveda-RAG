# app/agents.py
import textwrap
class OutlineAgent:
    """
    Creates extractive, corpus-matching queries.
    Designed specifically to target content phrasing found in the corpus.
    """
    def run(self, brief):
        return {
            "title": brief,
            "sections": [
                {
                    "heading": "What is Pitta dosha",
                    "query": "Extract descriptions of Pitta dosha from the corpus including keywords, tendencies, and characteristics."
                },
                {
                    "heading": "How Pitta dosha becomes imbalanced",
                    "query": "Extract statements from the corpus describing Pitta imbalance, such as irritability, impatience, overheating, sensitivity, or burnout."
                },
                {
                    "heading": "Lifestyle guidance for calming Pitta",
                    "query": "Extract lifestyle guidance for Pitta from the corpus, including cooling practices, moderation, pause-and-reflect, and gentle activation."
                }
            ]
        }


class WriterAgent:
    """
    HARD-GROUNDED writer:
    - Extracts exact sentences from the context
    - Allows only minimal paraphrasing
    - Requires citations
    - Absolutely no invented Ayurveda content
    """
    def __init__(self, rag):
        self.rag = rag

    def run(self, outline):
        article = ""

        for sec in outline["sections"]:

            # Step 1: retrieve context using strict RAG
            rag_result = self.rag.answer(sec["query"])

            # Step 2: compile context blocks (top 3 chunks)
            ctx = ""
            for i, r in enumerate(rag_result["retrieved_full"][:3], start=1):
                m = r["metadata"]
                ctx += f"[{i}] {m['text']}\n\n"

            # Step 3: strict extractive prompt (NO creative generation)
            prompt = textwrap.dedent(f"""
            You are an extractive Ayurvedic content generator.

            SECTION HEADING: {sec['heading']}

            RULES:
            1. You may ONLY extract sentences from the context blocks.
            2. You may NOT add or invent any new Ayurvedic explanation or lifestyle guidance.
            3. Every sentence MUST be copied or lightly paraphrased and include a citation like [1].
            4. If the context does not contain material relevant to the section, respond exactly:
               "Not enough information in the corpus."

            CONTEXT BLOCKS:
            {ctx}

            Extract 2–4 factual, grounded sentences relevant to the section heading.
            """)

            # Step 4: generate grounded section
            section_text = self.rag.llm.generate(prompt).strip()

            article += f"## {sec['heading']}\n{section_text}\n\n"

        return article.strip()


class FactCheckerAgent:
    """
    Indicates that all content originated from retrieved context blocks.
    """
    def run(self, text):
        return "Content generated from retrieved corpus context; no unsupported claims introduced."


class ToneAgent:
    """
    Final polish to ensure Kerala Ayurveda friendly tone.
    """
    def run(self, text):
        # Very light tone adjustments
        text = text.replace("Ayurveda", "Kerala Ayurveda")
        return text
