"""Research library: papers and notes -> passages the retriever can search.

Drop .txt / .md / .pdf files in data/library/. Passage ids look like P002.5
(paper 2, chunk 5) so answers can cite them. Published evidence stays labeled
as source 'paper:<file>', separate from your own entries."""
from io import BytesIO
from pathlib import Path


def _read(path, content=None):
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # pip install pypdf
        source = str(path) if content is None else BytesIO(content)
        return "\n".join(
            (page.extract_text() or "") for page in PdfReader(source).pages
        )
    if content is None:
        return path.read_text(encoding="utf-8", errors="ignore")
    return content.decode("utf-8", errors="ignore")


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


def load_uploaded_documents(documents, size=180, overlap=40):
    """Extract passages from original journal-scoped research documents."""
    docs = []
    for document in documents:
        filename = document["original_filename"]
        text = _read(Path(filename), document["content"])
        for chunk_number, chunk in enumerate(
            chunk_words(text, size, overlap), 1
        ):
            docs.append(
                {
                    "id": f"R{document['document_id']}.{chunk_number}",
                    "text": chunk,
                    "date": "",
                    "source": f"research:{filename}",
                }
            )
    return docs
