"""Milvus 向量库访问层：集合初始化与分块读写。"""

from pymilvus import DataType, MilvusClient

from app.config import (
    CHUNKS_COLLECTION,
    CONVERSATION_COLLECTION,
    HNSW_EF_CONSTRUCTION,
    HNSW_M,
    MEMORY_COLLECTION,
    MILVUS_URI,
    RECALL_LIMIT,
    SEARCH_EF,
    logger,
)

_client: MilvusClient | None = None


def init_vector_store() -> MilvusClient:
    global _client
    logger.info("正在连接 Milvus：%s", MILVUS_URI)
    _client = MilvusClient(uri=MILVUS_URI)
    from app.embedder import get_dimension

    ensure_collections(get_dimension())
    return _client


def get_client() -> MilvusClient:
    if _client is None:
        raise RuntimeError("Milvus 客户端尚未初始化")
    return _client


def _add_hnsw_index(client: MilvusClient, index_params) -> None:
    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": HNSW_M, "efConstruction": HNSW_EF_CONSTRUCTION},
    )


def ensure_collections(dim: int) -> None:
    client = get_client()

    if not client.has_collection(CHUNKS_COLLECTION):
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field("text", DataType.VARCHAR, max_length=65535)
        schema.add_field("source", DataType.VARCHAR, max_length=1024)
        schema.add_field("doc_type", DataType.VARCHAR, max_length=16)
        schema.add_field("doc_md5", DataType.VARCHAR, max_length=64)
        schema.add_field("chunk_index", DataType.INT64)
        schema.add_field("created_at", DataType.INT64)
        index_params = client.prepare_index_params()
        _add_hnsw_index(client, index_params)
        client.create_collection(
            collection_name=CHUNKS_COLLECTION,
            schema=schema,
            index_params=index_params,
        )
        logger.info(
            "已创建 Milvus 集合 %s（HNSW, M=%d, efConstruction=%d, COSINE）",
            CHUNKS_COLLECTION, HNSW_M, HNSW_EF_CONSTRUCTION,
        )
    else:
        client.load_collection(CHUNKS_COLLECTION)

    if not client.has_collection(MEMORY_COLLECTION):
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("user_id", DataType.VARCHAR, max_length=64)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field("content", DataType.VARCHAR, max_length=2048)
        schema.add_field("created_at", DataType.INT64)
        index_params = client.prepare_index_params()
        _add_hnsw_index(client, index_params)
        client.create_collection(
            collection_name=MEMORY_COLLECTION,
            schema=schema,
            index_params=index_params,
        )
        logger.info("已创建 Milvus 集合 %s（用户长期偏好）", MEMORY_COLLECTION)
    else:
        client.load_collection(MEMORY_COLLECTION)

    if not client.has_collection(CONVERSATION_COLLECTION):
        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field("user_id", DataType.VARCHAR, max_length=64)
        schema.add_field("thread_id", DataType.VARCHAR, max_length=64)
        schema.add_field("role", DataType.VARCHAR, max_length=16)
        schema.add_field("content", DataType.VARCHAR, max_length=65535)
        schema.add_field("tools", DataType.VARCHAR, max_length=2048)
        schema.add_field("sources", DataType.VARCHAR, max_length=16384)
        schema.add_field("message_index", DataType.INT64)
        schema.add_field("created_at", DataType.INT64)
        index_params = client.prepare_index_params()
        _add_hnsw_index(client, index_params)
        client.create_collection(
            collection_name=CONVERSATION_COLLECTION,
            schema=schema,
            index_params=index_params,
        )
        logger.info("已创建 Milvus 集合 %s（会话历史）", CONVERSATION_COLLECTION)
    else:
        client.load_collection(CONVERSATION_COLLECTION)


def doc_md5_exists(doc_md5: str) -> bool:
    rows = get_client().query(
        collection_name=CHUNKS_COLLECTION,
        filter=f'doc_md5 == "{doc_md5}"',
        output_fields=["id"],
        limit=1,
    )
    return len(rows) > 0


def insert_chunks(chunks: list[dict], vectors: list[list[float]]) -> None:
    rows = [
        {
            "id": chunk["id"],
            "vector": vector,
            "text": chunk["text"],
            "source": chunk["source"],
            "doc_type": chunk["doc_type"],
            "doc_md5": chunk["doc_md5"],
            "chunk_index": chunk["chunk_index"],
            "created_at": chunk["created_at"],
        }
        for chunk, vector in zip(chunks, vectors)
    ]
    client = get_client()
    client.insert(collection_name=CHUNKS_COLLECTION, data=rows)
    client.flush(CHUNKS_COLLECTION)


def load_all_chunks() -> list[dict]:
    rows = get_client().query(
        collection_name=CHUNKS_COLLECTION,
        filter="",
        output_fields=["id", "text", "source", "doc_type", "doc_md5", "chunk_index", "created_at"],
        limit=RECALL_LIMIT,
    )
    return list(rows)


def vector_search(query_vector: list[float], limit: int) -> list[dict]:
    result = get_client().search(
        collection_name=CHUNKS_COLLECTION,
        data=[query_vector],
        anns_field="vector",
        limit=limit,
        output_fields=["text", "source", "doc_type", "doc_md5", "chunk_index"],
        search_params={"metric_type": "COSINE", "params": {"ef": SEARCH_EF}},
    )
    hits = []
    if result and result[0]:
        for item in result[0]:
            entity = item.get("entity", {})
            hits.append({
                "id": item["id"],
                "score": float(item["distance"]),
                "text": entity.get("text", ""),
                "source": entity.get("source", ""),
                "doc_type": entity.get("doc_type", ""),
                "doc_md5": entity.get("doc_md5", ""),
                "chunk_index": entity.get("chunk_index", 0),
            })
    return hits


def search_user_memories(user_id: str, query_vector: list[float], limit: int) -> list[dict]:
    """按 user_id 标量过滤 + 向量相似度检索用户长期记忆。"""
    result = get_client().search(
        collection_name=MEMORY_COLLECTION,
        data=[query_vector],
        anns_field="vector",
        filter=f'user_id == "{user_id}"',
        limit=limit,
        output_fields=["content", "created_at"],
        search_params={"metric_type": "COSINE", "params": {"ef": SEARCH_EF}},
    )
    hits = []
    if result and result[0]:
        for item in result[0]:
            entity = item.get("entity", {})
            content = entity.get("content", "")
            if content:
                hits.append({
                    "content": content,
                    "score": float(item.get("distance", 0.0)),
                    "created_at": int(entity.get("created_at", 0)),
                })
    return hits


def delete_chunks_by_md5(doc_md5: str) -> None:
    client = get_client()
    client.delete(collection_name=CHUNKS_COLLECTION, filter=f'doc_md5 == "{doc_md5}"')
    client.flush(CHUNKS_COLLECTION)


def ping_milvus() -> bool:
    try:
        get_client().list_collections()
        return True
    except Exception:
        return False
