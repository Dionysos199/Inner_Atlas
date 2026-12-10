from pathlib import Path
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import library


def test_load_uploaded_text_and_markdown_documents_as_research_passages():
    documents = [
        {
            "document_id": "doc-text",
            "original_filename": "reference.txt",
            "content": b"Text reference passage.",
        },
        {
            "document_id": "doc-markdown",
            "original_filename": "notes.md",
            "content": b"Markdown reference passage.",
        },
    ]

    passages = library.load_uploaded_documents(documents)

    assert [passage["id"] for passage in passages] == [
        "Rdoc-text.1",
        "Rdoc-markdown.1",
    ]
    assert [passage["text"] for passage in passages] == [
        "Text reference passage.",
        "Markdown reference passage.",
    ]
    assert [passage["source"] for passage in passages] == [
        "research:reference.txt",
        "research:notes.md",
    ]


def test_load_uploaded_pdf_uses_existing_pdf_text_extraction(monkeypatch):
    received_bytes = []

    class Page:
        def extract_text(self):
            return "Extracted PDF reference."

    class Reader:
        def __init__(self, source):
            received_bytes.append(source.read())
            self.pages = [Page()]

    pypdf = ModuleType("pypdf")
    pypdf.PdfReader = Reader
    monkeypatch.setitem(sys.modules, "pypdf", pypdf)
    passages = library.load_uploaded_documents(
        [
            {
                "document_id": "doc-pdf",
                "original_filename": "paper.pdf",
                "content": b"%PDF test bytes",
            }
        ]
    )

    assert received_bytes == [b"%PDF test bytes"]
    assert passages[0]["text"] == "Extracted PDF reference."
    assert passages[0]["source"] == "research:paper.pdf"
