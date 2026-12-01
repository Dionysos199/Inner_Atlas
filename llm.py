"""Thin client for a local Ollama server. Swap `chat` for a mock in tests."""
import requests
from config import OLLAMA_URL, LLM_MODEL


def chat(messages, schema=None, model=None, temperature=0.0, timeout=600):
    """messages: [{"role": "system"|"user"|"assistant", "content": str}].
    schema: optional JSON schema; Ollama then forces valid JSON in that shape."""
    payload = {
        "model": model or LLM_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if schema:
        payload["format"] = schema
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"]


def check_ollama():
    """Returns the list of installed model names, or raises if Ollama is down."""
    r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]
