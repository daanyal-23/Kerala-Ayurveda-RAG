import os
from dotenv import load_dotenv
import json

# Load .env automatically
load_dotenv()

def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

# Config getters
def env(key, default=None):
    return os.getenv(key, default)
