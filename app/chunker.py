# app/chunker.py
import pandas as pd
import os
from app.utils import env

CHUNK_SIZE = int(env("CHUNK_SIZE", 350))
CHUNK_OVERLAP = int(env("CHUNK_OVERLAP", 150))

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        start += (chunk_size - overlap)

    return chunks

def csv_row_to_text(row: pd.Series) -> str:
    """Convert a DataFrame row to a readable multi-line text string."""
    parts = []
    for col in row.index:
        val = row[col]
        if pd.isna(val):
            continue
        parts.append(f"{col}: {val}")
    return "\n".join(parts)

def load_and_chunk_corpus(data_dir="data/"):
    chunks = []
    
    for fname in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, fname)

        if fname.lower().endswith(".md") or fname.lower().endswith(".txt"):
            text = open(path, encoding="utf-8").read()
            text_chunks = chunk_text(text)
            for i, c in enumerate(text_chunks):
                chunks.append({
                    "doc_name": fname,
                    "chunk_id": f"{fname}_chunk_{i}",
                    "text": c
                })

        elif fname.lower().endswith(".csv"):
            df = pd.read_csv(path)
            for idx, row in df.iterrows():
                readable = csv_row_to_text(row)
                chunks.append({
                    "doc_name": fname,
                    "chunk_id": f"{fname}_row_{idx}",
                    "text": readable
                })

    return chunks
