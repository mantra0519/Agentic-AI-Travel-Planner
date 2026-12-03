import time

import numpy as np
import pandas as pd
from fastembed import TextEmbedding

from travel_planner.rag.retrieve import CHUNKS_FILE, DENSE_MODEL, EMBEDDINGS_FILE, INDEX_DIR


def embed_chunks(texts: list[str], batch_size: int = 64) -> np.ndarray:
    model = TextEmbedding(DENSE_MODEL)
    vectors = list(model.embed(texts, batch_size=batch_size))
    return np.asarray(vectors, dtype=np.float32)


def main() -> None:
    chunks = pd.read_parquet(INDEX_DIR / CHUNKS_FILE)
    started = time.perf_counter()
    embeddings = embed_chunks(chunks["text"].tolist())
    np.save(INDEX_DIR / EMBEDDINGS_FILE, embeddings.astype(np.float16))
    print(f"embedded {len(chunks)} chunks in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
