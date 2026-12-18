"""混合检索：BM25 内存索引 + Milvus 向量检索 + RRF 融合。"""

import threading

from rank_bm25 import BM25Okapi

from app.config import RRF_K, TOP_K_RECALL, TOP_N_FINAL
from app.embedder import bm25_tokenize, embed_query
from app.vector_store import vector_search


class ChunkIndex:
    """内存中的分块元数据与 BM25 索引，与 Milvus 中的分块保持同步。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._chunks: dict[str, dict] = {}
        self._ids: list[str] = []
        self._bm25: BM25Okapi | None = None

    def _rebuild_bm25_locked(self) -> None:
        self._ids = list(self._chunks.keys())
        if not self._ids:
            self._bm25 = None
            return
        corpus = [bm25_tokenize(self._chunks[chunk_id]["text"]) for chunk_id in self._ids]
        self._bm25 = BM25Okapi(corpus)

    def rebuild(self, rows: list[dict]) -> None:
        with self._lock:
            self._chunks = {
                row["id"]: {
                    "id": row["id"],
                    "text": row.get("text", ""),
                    "source": row.get("source", ""),
                    "doc_type": row.get("doc_type", ""),
                    "doc_md5": row.get("doc_md5", ""),
                    "chunk_index": row.get("chunk_index", 0),
                }
                for row in rows
            }
            self._rebuild_bm25_locked()

    def add(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        with self._lock:
            for chunk in chunks:
                self._chunks[chunk["id"]] = {
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "doc_type": chunk["doc_type"],
                    "doc_md5": chunk["doc_md5"],
                    "chunk_index": chunk.get("chunk_index", 0),
                }
            self._rebuild_bm25_locked()

    def remove_doc(self, doc_md5: str) -> None:
        with self._lock:
            self._chunks = {
                chunk_id: chunk
                for chunk_id, chunk in self._chunks.items()
                if chunk["doc_md5"] != doc_md5
            }
            self._rebuild_bm25_locked()

    def sparse_search(self, query: str, limit: int = TOP_K_RECALL) -> list[dict]:
        with self._lock:
            if self._bm25 is None or not self._ids:
                return []
            scores = self._bm25.get_scores(bm25_tokenize(query))
            ranked = sorted(range(len(self._ids)), key=lambda i: scores[i], reverse=True)[:limit]
            results = []
            for idx in ranked:
                if scores[idx] <= 0:
                    continue
                results.append({**self._chunks[self._ids[idx]], "score": float(scores[idx])})
            return results

    def get(self, chunk_id: str) -> dict | None:
        with self._lock:
            return self._chunks.get(chunk_id)

    def count(self) -> int:
        with self._lock:
            return len(self._chunks)


chunk_index = ChunkIndex()


def hybrid_search(query: str, top_n: int = TOP_N_FINAL) -> tuple[list[dict], float]:
    """BM25 + 向量混合检索，RRF 按排名融合。返回 (结果列表, 向量 Top1 相似度)。"""
    query_vector = embed_query(query)
    dense_hits = vector_search(query_vector, TOP_K_RECALL)
    sparse_hits = chunk_index.sparse_search(query, TOP_K_RECALL)

    top1_score = dense_hits[0]["score"] if dense_hits else 0.0

    rrf_scores: dict[str, float] = {}
    for rank, hit in enumerate(dense_hits, start=1):
        rrf_scores[hit["id"]] = rrf_scores.get(hit["id"], 0.0) + 1.0 / (RRF_K + rank)
    for rank, hit in enumerate(sparse_hits, start=1):
        rrf_scores[hit["id"]] = rrf_scores.get(hit["id"], 0.0) + 1.0 / (RRF_K + rank)

    dense_by_id = {hit["id"]: hit for hit in dense_hits}
    results: list[dict] = []
    for chunk_id, rrf_score in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]:
        hit = dense_by_id.get(chunk_id) or chunk_index.get(chunk_id)
        if not hit:
            continue
        results.append({
            "id": chunk_id,
            "text": hit.get("text", ""),
            "source": hit.get("source", ""),
            "doc_type": hit.get("doc_type", ""),
            "doc_md5": hit.get("doc_md5", ""),
            "rrf_score": rrf_score,
            "score": dense_by_id.get(chunk_id, {}).get("score", 0.0),
        })
    return results, top1_score


def format_hits(hits: list[dict]) -> str:
    blocks = []
    for index, hit in enumerate(hits, start=1):
        blocks.append(f"[{index}] 来源：{hit['source']}\n{hit['text']}")
    return "\n\n".join(blocks)
