"""长期记忆：用户偏好按 user_id 存入 Milvus。"""

import hashlib
import time

from app import vector_store
from app.config import MEMORY_COLLECTION, logger
from app.embedder import embed_query, embed_texts


def list_user_memory_items(user_id: str) -> list[dict]:
    rows = vector_store.get_client().query(
        collection_name=MEMORY_COLLECTION,
        filter=f'user_id == "{user_id}"',
        output_fields=["id", "content", "created_at"],
        limit=50,
    )
    ordered = sorted(rows, key=lambda row: row.get("created_at", 0))
    return [
        {
            "id": row.get("id", ""),
            "content": row.get("content", ""),
            "created_at": int(row.get("created_at", 0)),
        }
        for row in ordered
        if row.get("content")
    ]


def list_user_memories(user_id: str) -> list[str]:
    return [item["content"] for item in list_user_memory_items(user_id)]


def retrieve_user_memories(user_id: str, query: str, limit: int = 5) -> list[str]:
    """按 user_id 过滤 + 向量检索与当前问题相关的长期记忆，复用现有 embedding 服务。"""
    if not (query or "").strip():
        return list_user_memories(user_id)[:limit]
    try:
        query_vector = embed_query(query)
        hits = vector_store.search_user_memories(user_id, query_vector, limit)
        if hits:
            return [hit["content"] for hit in hits]
    except Exception:
        logger.exception("向量检索用户长期记忆失败，降级为按 user_id 查询 user_id=%s", user_id)
    return list_user_memories(user_id)[:limit]


def delete_user_memory(user_id: str, memory_id: str) -> bool:
    client = vector_store.get_client()
    expression = f'id == "{memory_id}" and user_id == "{user_id}"'
    existing = client.query(
        collection_name=MEMORY_COLLECTION,
        filter=expression,
        output_fields=["id"],
        limit=1,
    )
    if not existing:
        return False
    client.delete(collection_name=MEMORY_COLLECTION, filter=expression)
    client.flush(MEMORY_COLLECTION)
    return True


def save_user_memory(user_id: str, content: str) -> bool:
    content = " ".join(content.split())[:500]
    if not content:
        return False
    memory_id = hashlib.md5(f"{user_id}:{content}".encode("utf-8")).hexdigest()
    client = vector_store.get_client()
    existing = client.query(
        collection_name=MEMORY_COLLECTION,
        filter=f'id == "{memory_id}"',
        output_fields=["id"],
        limit=1,
    )
    if existing:
        return False
    client.insert(
        collection_name=MEMORY_COLLECTION,
        data=[{
            "id": memory_id,
            "user_id": user_id,
            "vector": embed_texts([content])[0],
            "content": content,
            "created_at": int(time.time()),
        }],
    )
    client.flush(MEMORY_COLLECTION)
    return True
