import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import retrieve


def _docs(text="headache and sleep"):
    return [
        {
            "id": "N001",
            "text": text,
            "date": "2026-01-01",
            "source": "journal",
        },
        {
            "id": "P001.1",
            "text": "research notes",
            "date": "",
            "source": "paper:note.txt",
        },
    ]


def _encoder(calls):
    def encode(texts):
        calls.append(list(texts))
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([
                float("headache" in lowered),
                float("sleep" in lowered),
                float("research" in lowered),
                1.0,
            ])
        return np.asarray(vectors, dtype=np.float32)

    return encode


def test_cached_vectors_are_reused_but_isolated_by_journal_and_content(tmp_path):
    calls = []
    assert retrieve.index_status(
        _docs(), "journal-one", cache_dir=tmp_path
    ) == "missing"
    first = retrieve.Retriever(
        _docs(),
        encode_fn=_encoder(calls),
        cache_dir=tmp_path,
        journal_id="journal-one",
    )
    first_path = first.emb.cache_path

    reopened = retrieve.Retriever(
        _docs(),
        cache_dir=tmp_path,
        journal_id="journal-one",
    )
    other_journal = retrieve.Retriever(
        _docs(),
        encode_fn=_encoder(calls),
        cache_dir=tmp_path,
        journal_id="journal-two",
    )
    assert retrieve.index_status(
        _docs(), "journal-one", cache_dir=tmp_path
    ) == "ready"
    assert retrieve.index_status(
        _docs("changed source"), "journal-one", cache_dir=tmp_path
    ) == "outdated"
    changed_source = retrieve.Retriever(
        _docs("changed source"),
        encode_fn=_encoder(calls),
        cache_dir=tmp_path,
        journal_id="journal-one",
    )
    assert reopened.emb.cache_status == "ready"
    assert reopened.emb.cache_path == first_path
    assert other_journal.emb.cache_path != first_path
    assert changed_source.emb.cache_path != first_path
    assert len(calls) == 3


def test_invalid_cache_and_explicit_rebuild_recompute_vectors(tmp_path):
    calls = []
    docs = _docs()
    initial = retrieve.Retriever(
        docs,
        encode_fn=_encoder(calls),
        cache_dir=tmp_path,
        journal_id="journal-one",
    )
    initial.emb.cache_path.write_bytes(b"not an npz file")

    assert retrieve.index_status(
        docs, "journal-one", cache_dir=tmp_path
    ) == "outdated"
    rebuilt = retrieve.Retriever(
        docs,
        encode_fn=_encoder(calls),
        cache_dir=tmp_path,
        journal_id="journal-one",
        force_rebuild=True,
    )

    assert rebuilt.emb.cache_status == "rebuilt"
    assert retrieve.index_status(
        docs, "journal-one", cache_dir=tmp_path
    ) == "ready"
    assert len(calls) == 2
