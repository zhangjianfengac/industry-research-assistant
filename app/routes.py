"""HTTP 路由层：只负责请求校验、调用服务、返回统一响应。"""

from pathlib import Path as FilePath

import httpx
from fastapi import APIRouter, File, Path, Query, Request, UploadFile
from fastapi.responses import StreamingResponse

from app import conversations, documents, memory as memory_service, vector_store
from app.agent import chat_stream
from app.config import (
    ALLOWED_EXTS,
    MAX_FILE_SIZE,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    EMBED_MODEL_NAME,
    TOP1_THRESHOLD,
    logger,
)
from app.retrieval import chunk_index
from app.schemas import (
    AskRequest,
    ConversationDeleteRequest,
    DeleteRequest,
    MemoryDeleteRequest,
    biz_error,
    ok,
    sse_event,
)

router = APIRouter(prefix="/api")


@router.get("/health")
async def health():
    ollama_ok = False
    try:
        async with httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if response.status_code == 200:
                names = {item.get("name") for item in response.json().get("models", [])}
                ollama_ok = OLLAMA_MODEL in names
    except Exception:
        ollama_ok = False

    return ok({
        "milvus": vector_store.ping_milvus(),
        "ollama": ollama_ok,
        "model": OLLAMA_MODEL,
        "embed_model": EMBED_MODEL_NAME,
        "chunk_count": chunk_index.count(),
        "top1_threshold": TOP1_THRESHOLD,
    })


@router.post("/documents/upload")
async def upload_document(request: Request, file: UploadFile = File(...)):
    request_id = getattr(request.state, "request_id", "-")
    filename = FilePath(file.filename or "未命名文件").name
    ext = FilePath(filename).suffix.lower()

    if ext not in ALLOWED_EXTS:
        await file.close()
        return biz_error(1001, f"不支持的文件类型 {ext or '未知'}，仅支持 txt、md、docx、pdf", 400)

    data = await file.read()
    await file.close()

    if not data:
        return biz_error(1002, "文件内容为空", 400)
    if len(data) > MAX_FILE_SIZE:
        return biz_error(1003, f"文件超过 {MAX_FILE_SIZE // (1024 * 1024)}MB 限制", 413)

    try:
        result = documents.ingest_file(filename, data)
    except documents.DuplicateDocumentError as exc:
        return biz_error(1004, str(exc), 409)
    except documents.EmptyDocumentError as exc:
        return biz_error(1005, str(exc), 400)
    except documents.DocumentParseError as exc:
        return biz_error(1006, str(exc), 400)
    except Exception:
        logger.exception("文档入库异常 request_id=%s file=%s", request_id, filename)
        return biz_error(5000, "系统繁忙，请稍后重试", 500)

    logger.info(
        "文档入库成功 request_id=%s file=%s md5=%s chunks=%d",
        request_id, filename, result["md5"], result["chunk_count"],
    )
    return ok(result)


@router.get("/documents")
def list_documents():
    try:
        return ok(documents.list_documents())
    except Exception:
        logger.exception("查询文档列表失败")
        return biz_error(5000, "系统繁忙，请稍后重试", 500)


@router.post("/documents/delete")
async def delete_document(request: Request, payload: DeleteRequest):
    request_id = getattr(request.state, "request_id", "-")
    try:
        deleted = documents.delete_document(payload.md5)
    except Exception:
        logger.exception("删除文档失败 request_id=%s md5=%s", request_id, payload.md5)
        return biz_error(5000, "系统繁忙，请稍后重试", 500)
    if not deleted:
        return biz_error(1007, "文档不存在或已删除", 404)
    logger.info("文档已删除 request_id=%s md5=%s", request_id, payload.md5)
    return ok({"md5": payload.md5})


@router.get("/conversations")
def list_conversations(
    user_id: str = Query(default="demo_user", pattern=r"^[A-Za-z0-9_-]{1,64}$"),
):
    try:
        return ok(conversations.list_conversations(user_id))
    except Exception:
        logger.exception("查询会话列表失败 user_id=%s", user_id)
        return biz_error(5000, "系统繁忙，请稍后重试", 500)


@router.get("/conversations/{thread_id}")
def get_conversation(
    thread_id: str = Path(..., pattern=r"^[A-Za-z0-9_-]{1,64}$"),
    user_id: str = Query(default="demo_user", pattern=r"^[A-Za-z0-9_-]{1,64}$"),
):
    try:
        conversation = conversations.get_conversation(user_id, thread_id)
    except Exception:
        logger.exception("查询会话详情失败 thread_id=%s", thread_id)
        return biz_error(5000, "系统繁忙，请稍后重试", 500)
    if not conversation:
        return biz_error(1008, "会话不存在或不属于当前用户", 404)
    return ok(conversation)


@router.post("/conversations/delete")
def delete_conversation(payload: ConversationDeleteRequest):
    try:
        deleted = conversations.delete_conversation(payload.user_id, payload.thread_id)
    except Exception:
        logger.exception("删除会话失败 thread_id=%s", payload.thread_id)
        return biz_error(5000, "系统繁忙，请稍后重试", 500)
    if not deleted:
        return biz_error(1008, "会话不存在或不属于当前用户", 404)
    logger.info("会话已删除 user_id=%s thread_id=%s", payload.user_id, payload.thread_id)
    return ok({"thread_id": payload.thread_id})


@router.get("/memories")
def list_memories(
    user_id: str = Query(default="demo_user", pattern=r"^[A-Za-z0-9_-]{1,64}$"),
):
    try:
        return ok(memory_service.list_user_memory_items(user_id))
    except Exception:
        logger.exception("查询长期记忆失败 user_id=%s", user_id)
        return biz_error(5000, "系统繁忙，请稍后重试", 500)


@router.post("/memories/delete")
def delete_memory(payload: MemoryDeleteRequest):
    try:
        deleted = memory_service.delete_user_memory(payload.user_id, payload.memory_id)
    except Exception:
        logger.exception("删除长期记忆失败 user_id=%s", payload.user_id)
        return biz_error(5000, "系统繁忙，请稍后重试", 500)
    if not deleted:
        return biz_error(1009, "记忆不存在或已删除", 404)
    logger.info("长期记忆已删除 user_id=%s id=%s", payload.user_id, payload.memory_id)
    return ok({"id": payload.memory_id})


@router.post("/ask")
async def ask(req: AskRequest, request: Request):
    question = req.question.strip()
    if not question:
        return biz_error(4002, "问题不能为空", 400)

    request_id = getattr(request.state, "request_id", "-")

    async def event_stream():
        async for event, data in chat_stream(
            question,
            req.thread_id,
            req.user_id,
            request.is_disconnected,
            request_id,
        ):
            yield sse_event(event, data)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
