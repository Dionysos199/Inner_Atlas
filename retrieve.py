"""Keyword (BM25), semantic (embeddings) and hybrid (rank fusion) search."""
import hashlib
import json
import re
import zipfile

import numpy as np
from rank_bm25 import BM25Okapi

from config import EMBED_MODEL, OUT


_INDEX_CACHE_VERSION = 1


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class BM25Index:
    def __init__(self, docs):
        self.ids = [d["id"] for d in docs]
        self.bm25 = BM25Okapi([tokenize(d["text"]) or ["_"] for d in docs])

    def search(self, query, k=10):
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens or ["_"])
        order = np.argsort(-scores)
        if k is not None:
            order = order[:k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


def _cache_details(docs, journal_id, cache_dir, model_name=None):
    model_name = model_name or EMBED_MODEL
    content = json.dumps(
        [
            {
                "id": doc["id"],
                "text": doc["text"],
                "date": doc.get("date", ""),
                "source": doc.get("source", ""),
            }
            for doc in docs
        ],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    fingerprint = hashlib.sha256(
        f"{_INDEX_CACHE_VERSION}\n{model_name}\n{content}".encode("utf-8")
    ).hexdigest()
    journal_key = hashlib.sha256(
        (journal_id or "unscoped").encode("utf-8")
    ).hexdigest()[:20]
    directory = (cache_dir or OUT) / "retrieval_indexes" / journal_key
    metadata = {
        "cache_version": _INDEX_CACHE_VERSION,
        "journal_id": journal_id,
        "fingerprint": fingerprint,
        "embed_model": model_name,
        "doc_ids": [doc["id"] for doc in docs],
    }
    return directory / f"{fingerprint}.npz", metadata


def _load_cached_vectors(path, expected_metadata):
    if not path.is_file():
        return "missing", None
    try:
        with np.load(path, allow_pickle=False) as archive:
            vectors = np.asarray(archive["vectors"], dtype=np.float32)
            metadata = json.loads(str(archive["metadata"].item()))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return "invalid", None
    if (
        not isinstance(metadata, dict)
        or any(metadata.get(key) != value for key, value in expected_metadata.items())
        or vectors.ndim != 2
        or vectors.shape[0] != len(expected_metadata["doc_ids"])
        or vectors.shape[1] == 0
        or not np.isfinite(vectors).all()
    ):
        return "invalid", None
    return "ready", vectors


def index_status(docs, journal_id, cache_dir=None):
    """Return ready, outdated, or missing for this journal's semantic index."""
    path, metadata = _cache_details(docs, journal_id, cache_dir)
    status, _ = _load_cached_vectors(path, metadata)
    if status == "ready":
        return "ready"
    if status == "invalid" or any(path.parent.glob("*.npz")):
        return "outdated"
    return "missing"


def index_cache_path(docs, journal_id, cache_dir=None):
    """Return the deterministic artifact path for one journal's current documents."""
    path, _ = _cache_details(docs, journal_id, cache_dir)
    return path


def _save_cached_vectors(path, vectors, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".npz.tmp")
    try:
        with temporary_path.open("wb") as stream:
            np.savez_compressed(
                stream,
                vectors=vectors,
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
            )
        temporary_path.replace(path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


class EmbeddingIndex:
    def __init__(
        self,
        docs,
        encode_fn=None,
        cache_dir=None,
        journal_id=None,
        force_rebuild=False,
    ):
        """encode_fn(list[str]) -> np.ndarray; the default encoder loads on demand."""
        self.ids = [doc["id"] for doc in docs]
        self._encode_fn = encode_fn
        texts = [doc["text"] for doc in docs]
        if cache_dir is None:
            self.cache_path = None
            self.cache_metadata = None
            self.vecs = self._encode(texts)
            self.cache_status = "uncached"
            return
        self.cache_path, self.cache_metadata = _cache_details(
            docs, journal_id, cache_dir
        )
        cached_status, cached_vectors = _load_cached_vectors(
            self.cache_path, self.cache_metadata
        )
        if cached_status == "ready" and not force_rebuild:
            self.vecs = cached_vectors
            self.cache_status = "ready"
        else:
            self.vecs = self._encode(texts)
            self.cache_status = "rebuilt"
            _save_cached_vectors(self.cache_path, self.vecs, self.cache_metadata)

    def _encoder(self):
        if self._encode_fn is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(EMBED_MODEL)
            self._encode_fn = lambda texts: model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return self._encode_fn

    def _encode(self, texts):
        vectors = np.asarray(self._encoder()(texts), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Embedding model returned an invalid vector shape.")
        if vectors.shape[1] == 0 or not np.isfinite(vectors).all():
            raise ValueError("Embedding model returned invalid vector values.")
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
        return vectors

    def search(self, query, k=10):
        query_vector = self._encode([query])[0]
        if query_vector.shape[0] != self.vecs.shape[1]:
            raise ValueError("Query embedding dimension does not match the index.")
        scores = self.vecs @ query_vector
        order = np.argsort(-scores)
        if k is not None:
            order = order[:k]
        return [(self.ids[i], float(scores[i])) for i in order]


def rrf(rankings, k=60, top=10):
    """Reciprocal rank fusion: each ranked list votes 1/(k+rank) for its items."""
    fused = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, 1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    ranked = sorted(fused.items(), key=lambda item: -item[1])
    return ranked if top is None else ranked[:top]


class Retriever:
    METHODS = ("keyword", "semantic", "hybrid")

    def __init__(
        self,
        docs,
        encode_fn=None,
        cache_dir=None,
        journal_id=None,
        force_rebuild=False,
    ):
        self.docs = {doc["id"]: doc for doc in docs}
        self.bm25 = BM25Index(docs)
        self.emb = EmbeddingIndex(
            docs,
            encode_fn=encode_fn,
            cache_dir=cache_dir,
            journal_id=journal_id,
            force_rebuild=force_rebuild,
        )

    def search(self, query, method="hybrid", k=5):
        if method == "keyword":
            result = self.bm25.search(query, k)
        elif method == "semantic":
            result = self.emb.search(query, k)
        elif method == "hybrid":
            candidate_count = max(20, k) if k is not None else None
            result = rrf(
                [
                    self.bm25.search(query, candidate_count),
                    self.emb.search(query, candidate_count),
                ],
                top=k,
            )
        else:
            raise ValueError(f"method must be one of {self.METHODS}")
        return [(doc_id, score, self.docs[doc_id]) for doc_id, score in result]
