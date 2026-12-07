"""Central settings. Everything runs locally: Ollama for the language model,
sentence-transformers for embeddings. No health text leaves your machine."""
import math
import os
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.1")

try:
    EXTRACTION_REQUEST_DELAY_SECONDS = float(
        os.environ.get("EXTRACTION_REQUEST_DELAY_SECONDS", "1.0")
    )
except ValueError as exc:
    raise ValueError(
        "EXTRACTION_REQUEST_DELAY_SECONDS must be a non-negative number."
    ) from exc
if (
    not math.isfinite(EXTRACTION_REQUEST_DELAY_SECONDS)
    or EXTRACTION_REQUEST_DELAY_SECONDS < 0
):
    raise ValueError("EXTRACTION_REQUEST_DELAY_SECONDS must be a non-negative number.")

# Multilingual (Arabic, French, German, English). The course notebook used
# all-MiniLM-L6-v2, which is English-only.
EMBED_MODEL = os.environ.get(
    "EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
TOP_K = 5
