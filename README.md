# 🌿 Kerala Ayurveda — RAG + Agentic AI System
### Grounded Ayurvedic Q&A, Extractive Article Generator & Multi-Agent Workflow

This project implements a strict Retrieval-Augmented Generation (RAG) system and a multi-agent article generator designed for internal use at Kerala Ayurveda.
It ensures completely grounded, non-hallucinatory responses using only the approved internal Ayurveda corpus.

Built as part of the Kerala Ayurveda Agentic AI Internship Assignment (2025).


# 📸 Application Screenshots

## 🔍 Strict RAG Q&A — Fully Grounded, Citation-Based
<img src="images/rag_qa.png" width="100%"/>

## 🧠 Agentic Article Generator — Multi-Step, Extractive, Brand-Safe
<img src="images/agentic_article.png" width="100%"/>

## 📚 Corpus Browser — Transparent Retrieval & Chunk Inspection
<img src="images/corpus_browser.png" width="100%"/>


# 🎯 Features
## 🔍 1. Strict RAG Question-Answering

-Uses only internal Markdown + CSV corpus

-Full transparency: citations + retrieved chunks

-Zero hallucinations via strict prompting

-Automatically responds “I don’t know” when unsupported

## 🧠 2. Multi-Agent Article Generator

Pipeline:

-Outline Agent — Converts brief → sections

-Writer Agent — Extractive-only generation from retrieved chunks

-Fact-Checker Agent — Ensures grounding & accuracy

-Tone Agent — Applies Kerala Ayurveda’s warm voice

-Produces a complete, structured article.

## 📚 3. Corpus Browser

View all:

-Chunks

-Metadata

-Raw texts

-Useful for debugging RAG performance.

## 🖥 4. Streamlit UI

A fully interactive app with:

-RAG Q&A mode

-Agentic article generation

-Corpus exploration


# 📁 Repository Structure
```bash
Kerala-Ayurveda-RAG/
│
├── app/
│   ├── rag.py
│   ├── retriever.py
│   ├── embedder.py
│   ├── chunker.py
│   ├── agents.py
│   ├── llm.py
│   └── utils.py
│
├── data/                        # Ayurveda corpus (Markdown + CSV)
│   ├── *.md
│   ├── *.csv
│
├── images/                      
│   ├── rag_qa.png
│   ├── agentic_article.png
│   ├── corpus_browser.png
│
├── app.py                       # Streamlit UI
├── requirements.txt
└── README.md
```


## 🛠 Technologies Used
### Component	      ### Technology
Embeddings	          SentenceTransformers (all-MiniLM-L6-v2)
Vector Search	      FAISS CPU
LLM Generation	      Groq API / HuggingFace
UI	                  Streamlit
Safety	              Strict extractive grounding
Agents	              Custom Python multi-step workflow


# 📦 Installation
## 1. Clone the repo
```bash
git clone https://github.com/daanyal-23/Kerala-Ayurveda-RAG.git
cd Kerala-Ayurveda-RAG
```

## 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```

## 3. Install requirements
```bash
pip install -r requirements.txt
```

## 4. Add .env
```bash
GROQ_API_KEY=your_api_key_here
TOP_K_FOR_PROMPT=4
```

## 5. Run UI
```bash
streamlit run app.py
```


#🧪 Example Queries
## RAG Q&A

“What are the characteristics of Pitta dosha?”

“What signs indicate Pitta imbalance?”

“What guidance does the corpus provide for calming Pitta?”

“What does the corpus say about Ashwagandha?”

## Article Generator

“Calming Pitta Imbalance”

“Understanding Pitta Dosha”

## 🧩 RAG Pipeline Overview
### Chunking:

-300–500 char chunks

-Slight overlap

-Each CSV row = 1 chunk

### Retrieval

-Semantic embeddings via SentenceTransformers

-FAISS nearest-neighbor search

### Prompting

-Strict rules

-Must cite sources

-Must answer “I don’t know” if corpus does not mention the answer

### Generation

-Clean grounded outputs using LLM (Groq/HF)

# 🧠 Agent Workflow
```bash
Brief
  ↓
Outline Agent
  ↓
Writer Agent (extractive RAG)
  ↓
Fact Checker Agent
  ↓
Tone Agent
  ↓
Final Article
```

# 📏 Evaluation Approach

-Citation completeness

-Hallucination rate (~0% by design)

-Retrieval quality

-Editorial acceptance rate

-Brand tone + safety language compliance

# 🚀 Future Enhancements

-Re-ranking (Cross-encoder / ColBERT)

-Summarization agent

-Deploy as microservice

-Automated grounding evaluation

## 📝 Author

Built as part of the Kerala Ayurveda Agentic AI Internship Assignment.

Feedback and contributions welcome!