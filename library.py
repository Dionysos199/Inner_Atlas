"""Research library: papers and notes -> passages the retriever can search.

Drop .txt / .md / .pdf files in data/library/. Passage ids look like P002.5
(paper 2, chunk 5) so answers can cite them. Published evidence stays labeled
as source 'paper:<file>', separate from your own entries."""
from pathlib import Path


def _read(path):
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # pip install pypdf
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_words(text, size=180, overlap=40):
    words = text.split()
    step = max(size - overlap, 1)
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words), 1), step) if words[i:i + size]]


def load_library(folder, size=180, overlap=40):
    docs = []
    files = sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in (".txt", ".md", ".pdf"))
    for n, f in enumerate(files, 1):
        for c, chunk in enumerate(chunk_words(_read(f), size, overlap), 1):
            docs.append({"id": f"P{n:03d}.{c}", "text": chunk, "date": "", "source": f"paper:{f.name}"})
    return docs
