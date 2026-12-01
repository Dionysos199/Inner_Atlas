"""Keyword (BM25), semantic (embeddings) and hybrid (reciprocal rank fusion) search.

Documents are dicts: {"id": str, "text": str, ...}. Entries and research-paper
chunks live in the same index; `source` tells them apart.
"""
import hashlib
import re
import numpy as np
from rank_bm25 import BM25Okapi
from config import EMBED_MODEL


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class BM25Index:
    def __init__(self, docs):
        self.ids = [d["id"] for d in docs]
        self.bm25 = BM25Okapi([tokenize(d["text"]) or ["_"] for d in docs])

    def search(self, query, k=10):
        scores = self.bm25.get_scores(tokenize(query) or ["_"])
        order = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]


class EmbeddingIndex:
    def __init__(self, docs, encode_fn=None, cache_dir=None):
        """encode_fn(list[str]) -> np.ndarray. Defaults to a local sentence-transformers model."""
        self.ids = [d["id"] for d in docs]
        self.encode = encode_fn or self._default_encoder()
        texts = [d["text"] for d in docs]
        self.vecs = self._embed_cached(texts, cache_dir)

    @staticmethod
    def _default_encoder():
        from sentence_transformers import SentenceTransformer  # heavy import, only when needed
        model = SentenceTransformer(EMBED_MODEL)
        return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def _embed_cached(self, texts, cache_dir):
        if cache_dir:
            key = hashlib.md5((EMBED_MODEL + "|".join(texts)).encode()).hexdigest()[:12]
            f = cache_dir / f"emb_{key}.npy"
            if f.exists():
                return np.load(f)
        vecs = np.asarray(self.encode(texts), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
        if cache_dir:
            np.save(f, vecs)
        return vecs

    def search(self, query, k=10):
        q = np.asarray(self.encode([query]), dtype=np.float32)[0]
        q /= np.linalg.norm(q) + 1e-9
        scores = self.vecs @ q
        order = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in order]


def rrf(rankings, k=60, top=10):
    """Reciprocal rank fusion: each ranked list votes 1/(k+rank) for its items."""
    fused = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, 1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])[:top]


class Retriever:
    METHODS = ("keyword", "semantic", "hybrid")

    def __init__(self, docs, encode_fn=None, cache_dir=None):
        self.docs = {d["id"]: d for d in docs}
        self.bm25 = BM25Index(docs)
        self.emb = EmbeddingIndex(docs, encode_fn=encode_fn, cache_dir=cache_dir)

    def search(self, query, method="hybrid", k=5):
        if method == "keyword":
            res = self.bm25.search(query, k)
        elif method == "semantic":
            res = self.emb.search(query, k)
        elif method == "hybrid":
            res = rrf([self.bm25.search(query, 20), self.emb.search(query, 20)], top=k)
        else:
            raise ValueError(f"method must be one of {self.METHODS}")
        return [(i, s, self.docs[i]) for i, s in res]
