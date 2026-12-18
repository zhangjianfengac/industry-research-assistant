"""基于 LangChain 的行业调研 AI 助手 —— 应用入口。

启动：python main.py
访问：http://127.0.0.1:8000
"""

import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import agent, embedder, retrieval, vector_store
from app.config import HOST, PORT, WEB_DIR, logger
from app.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedder.init_embedder()
    try:
        vector_store.init_vector_store()
        rows = vector_store.load_all_chunks()
    except Exception:
        logger.exception(
            "Milvus 初始化失败，请确认 Milvus 已启动"
            "（docker start milvus-etcd milvus-minio milvus-standalone）"
        )
        raise
    retrieval.chunk_index.rebuild(rows)
    logger.info("知识库已加载：%d 个分块", len(rows))
    agent.init_agent()
    yield
    logger.info("服务已关闭")


app = FastAPI(title="行业调研 AI 助手", lifespan=lifespan)
app.include_router(router)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    request_id = uuid.uuid4().hex[:8]
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    first = errors[0] if errors else {}
    location = ".".join(
        str(item) for item in first.get("loc", []) if item not in ("body", "query", "path")
    )
    reason = first.get("msg", "参数不合法")
    return JSONResponse(
        status_code=422,
        content={
            "code": 4001,
            "message": f"参数校验失败：{location or '参数'} {reason}",
            "data": None,
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "-")
    logger.exception("未处理的系统异常 request_id=%s path=%s", request_id, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"code": 5000, "message": "系统繁忙，请稍后重试", "data": None},
    )


@app.get("/")
async def index_page():
    return FileResponse(WEB_DIR / "index.html")


if __name__ == "__main__":
    logger.info("启动行业调研 AI 助手：http://%s:%d", HOST, PORT)
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
