"""会话历史：按 user_id + thread_id 存入 Milvus，供前端选择历史对话与重启后恢复上下文。"""

import hashlib
import json
import time

from app import vector_store
from app.config import CONVERSATION_COLLECTION
from app.embedder import embed_texts

_OUTPUT_FIELDS = [
    "id", "user_id", "thread_id", "role", "content",
    "tools", "sources", "message_index", "created_at",
]


def _parse_json(raw, default):
    try:
        value = json.loads(raw) if raw else default
        return value if isinstance(value, type(default)) else default
    except Exception:
        return default


def _query_rows(expression: str, limit: int = 10000) -> list[dict]:
    rows = vector_store.get_client().query(
        collection_name=CONVERSATION_COLLECTION,
        filter=expression,
        output_fields=_OUTPUT_FIELDS,
        limit=limit,
    )
    return sorted(
        rows,
        key=lambda row: (int(row.get("message_index", 0)), int(row.get("created_at", 0))),
    )


def get_thread_owner(thread_id: str) -> str | None:
    rows = _query_rows(f'thread_id == "{thread_id}"', limit=1)
    return rows[0].get("user_id") if rows else None


def save_exchange(
    user_id: str,
    thread_id: str,
    question: str,
    answer: str,
    tools: list[str] | None = None,
    sources: list[dict] | None = None,
) -> None:
    owner = get_thread_owner(thread_id)
    if owner and owner != user_id:
        raise PermissionError("thread_id 不属于当前用户")

    existing = _query_rows(f'user_id == "{user_id}" and thread_id == "{thread_id}"')
    next_index = (int(existing[-1].get("message_index", 0)) + 1) if existing else 0
    now = int(time.time())
    vectors = embed_texts([question, answer])
    tools_json = json.dumps(tools or [], ensure_ascii=False)
    sources_json = json.dumps(sources or [], ensure_ascii=False)
    rows = []
    payloads = [
        ("user", question, "[]", "[]", vectors[0]),
        ("assistant", answer, tools_json, sources_json, vectors[1]),
    ]
    for offset, (role, content, tools_raw, sources_raw, vector) in enumerate(payloads):
        index = next_index + offset
        rows.append({
            "id": hashlib.md5(f"{thread_id}:{index}".encode("utf-8")).hexdigest(),
            "vector": vector,
            "user_id": user_id,
            "thread_id": thread_id,
            "role": role,
            "content": content[:15000],
            "tools": tools_raw[:2000],
            "sources": sources_raw[:16000],
            "message_index": index,
            "created_at": now,
        })
    client = vector_store.get_client()
    client.insert(collection_name=CONVERSATION_COLLECTION, data=rows)
    client.flush(CONVERSATION_COLLECTION)


def list_conversations(user_id: str, limit: int = 100) -> list[dict]:
    rows = _query_rows(f'user_id == "{user_id}"')
    grouped: dict[str, dict] = {}
    for row in rows:
        thread_id = row.get("thread_id", "")
        if not thread_id:
            continue
        created_at = int(row.get("created_at", 0))
        group = grouped.get(thread_id)
        if group is None:
            group = {
                "thread_id": thread_id,
                "title": "",
                "created_at": created_at,
                "updated_at": created_at,
                "message_count": 0,
            }
            grouped[thread_id] = group
        group["created_at"] = min(group["created_at"], created_at)
        group["updated_at"] = max(group["updated_at"], created_at)
        group["message_count"] += 1
        if row.get("role") == "user" and not group["title"]:
            group["title"] = " ".join(str(row.get("content", "")).split())[:40] or "新会话"
    items = sorted(grouped.values(), key=lambda item: item["updated_at"], reverse=True)
    return items[:limit]


def get_history_messages(user_id: str, thread_id: str) -> list[dict]:
    rows = _query_rows(f'user_id == "{user_id}" and thread_id == "{thread_id}"')
    return [
        {"role": row.get("role", "user"), "content": row.get("content", "")}
        for row in rows
    ]


def get_conversation(user_id: str, thread_id: str) -> dict | None:
    rows = _query_rows(f'user_id == "{user_id}" and thread_id == "{thread_id}"')
    if not rows:
        return None
    title = ""
    for row in rows:
        if row.get("role") == "user":
            title = " ".join(str(row.get("content", "")).split())[:40] or "新会话"
            break
    messages = [
        {
            "role": row.get("role", "user"),
            "content": row.get("content", ""),
            "tools": _parse_json(row.get("tools"), []),
            "sources": _parse_json(row.get("sources"), []),
            "created_at": int(row.get("created_at", 0)),
        }
        for row in rows
    ]
    created_at = min(int(row.get("created_at", 0)) for row in rows)
    updated_at = max(int(row.get("created_at", 0)) for row in rows)
    return {
        "thread_id": thread_id,
        "title": title or "新会话",
        "created_at": created_at,
        "updated_at": updated_at,
        "messages": messages,
    }


def delete_conversation(user_id: str, thread_id: str) -> bool:
    owner = get_thread_owner(thread_id)
    if owner != user_id:
        return False
    client = vector_store.get_client()
    client.delete(
        collection_name=CONVERSATION_COLLECTION,
        filter=f'user_id == "{user_id}" and thread_id == "{thread_id}"',
    )
    client.flush(CONVERSATION_COLLECTION)
    return True
