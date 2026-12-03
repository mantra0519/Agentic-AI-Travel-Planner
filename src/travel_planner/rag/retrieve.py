import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import bm25s
import numpy as np
import pandas as pd

INDEX_DIR = Path("data/rag")
CHUNKS_FILE = "chunks.parquet"
EMBEDDINGS_FILE = "embeddings.npy"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60
FUSION_DEPTH = 40
Method = Literal["bm25", "dense", "hybrid"]


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    page: str
    section: str
    url: str
    text: str


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def tokens(texts: list[str]) -> list[list[str]]:
    return bm25s.tokenize(texts, stopwords="en", return_ids=False, show_progress=False)


def top(scores: np.ndarray, pool: np.ndarray, k: int) -> list[int]:
    order = np.argsort(-scores[pool], kind="stable")[:k]
    return pool[order].tolist()


def reciprocal_rank_fusion(rankings: Sequence[list[int]], k: int, rrf_k: int = RRF_K) -> list[int]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, index in enumerate(ranking):
            fused[index] = fused.get(index, 0.0) + 1.0 / (rrf_k + position + 1)
    return sorted(fused, key=lambda index: -fused[index])[:k]


def page_matches(page: str, place: str) -> bool:
    return page == place or page.startswith((f"{place} ", f"{place}("))


class Retriever:
    def __init__(self, chunks: pd.DataFrame, embeddings: np.ndarray) -> None:
        self.chunks = chunks.reset_index(drop=True)
        self.embeddings = embeddings.astype(np.float32)
        self.bm25 = bm25s.BM25()
        self.bm25.index(tokens(self.chunks["text"].tolist()), show_progress=False)
        self.folded_pages = [fold(page) for page in self.chunks["page"]]

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR, dense: bool = True) -> "Retriever":
        chunks = pd.read_parquet(index_dir / CHUNKS_FILE)
        if not dense:
            return cls(chunks, np.zeros((len(chunks), 0), dtype=np.float32))
        return cls(chunks, np.load(index_dir / EMBEDDINGS_FILE))

    @cached_property
    def embedder(self):
        from fastembed import TextEmbedding

        return TextEmbedding(DENSE_MODEL)

    @cached_property
    def reranker(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(RERANK_MODEL)

    def pool(self, place: str | None) -> np.ndarray:
        if not place:
            return np.arange(len(self.chunks))
        wanted = fold(place).split(",")[0].strip()
        return np.array(
            [i for i, page in enumerate(self.folded_pages) if page_matches(page, wanted)], dtype=int
        )

    def bm25_scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokens([query])[0])

    def dense_scores(self, query: str) -> np.ndarray:
        vector = next(iter(self.embedder.embed([QUERY_PREFIX + query])))
        return self.embeddings @ np.asarray(vector, dtype=np.float32)

    def ranking(self, query: str, method: Method, k: int, pool: np.ndarray) -> list[int]:
        if len(pool) == 0:
            return []
        if method == "bm25":
            return top(self.bm25_scores(query), pool, k)
        if method == "dense":
            return top(self.dense_scores(query), pool, k)
        depth = max(k, FUSION_DEPTH)
        lists = [
            top(self.bm25_scores(query), pool, depth),
            top(self.dense_scores(query), pool, depth),
        ]
        return reciprocal_rank_fusion(lists, k)

    def rerank(self, query: str, indices: list[int], k: int) -> list[int]:
        texts = self.chunks.loc[indices, "text"].tolist()
        scores = np.asarray(list(self.reranker.rerank(query, texts)))
        return [indices[i] for i in np.argsort(-scores, kind="stable")[:k]]

    def search_ids(
        self,
        query: str,
        k: int = 5,
        place: str | None = None,
        method: Method = "hybrid",
        rerank: bool = False,
    ) -> list[int]:
        indices = self.ranking(query, method, max(k * 4, 20) if rerank else k, self.pool(place))
        return self.rerank(query, indices, k) if rerank and indices else indices

    def search(
        self,
        query: str,
        k: int = 5,
        place: str | None = None,
        method: Method = "dense",
        rerank: bool = False,
    ) -> list[Hit]:
        rows = self.chunks.loc[self.search_ids(query, k, place, method, rerank)]
        return [Hit(r.chunk_id, r.page, r.section, r.url, r.text) for r in rows.itertuples()]
