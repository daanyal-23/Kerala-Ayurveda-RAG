import os
import requests
from groq import Groq
from app.utils import env

BACKEND = env("LLM_BACKEND", "groq")

GROQ_MODEL = env("GROQ_MODEL", "mixtral-8x7b-32768")
OLLAMA_MODEL = env("OLLAMA_MODEL", "mistral")

class LLM:
    def __init__(self):
        self.backend = BACKEND

        if self.backend == "groq":
            self.client = Groq(api_key=env("GROQ_API_KEY"))
        # Ollama requires no setup

    def generate(self, prompt):
        if self.backend == "groq":
            completion = self.client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}]
            )
            return completion.choices[0].message.content

        elif self.backend == "ollama":
            resp = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}
            )
            return resp.json()["response"]

        else:
            raise ValueError(f"Unsupported backend: {self.backend}")
