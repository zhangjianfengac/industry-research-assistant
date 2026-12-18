"""接口请求模型与统一响应工具。"""

import json
import uuid

from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    user_id: str = Field(default="demo_user", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    thread_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex,
        pattern=r"^[A-Za-z0-9_-]{1,64}$",
    )


class DeleteRequest(BaseModel):
    md5: str = Field(..., pattern=r"^[a-f0-9]{32}$")


class ConversationDeleteRequest(BaseModel):
    user_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,64}$")
    thread_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,64}$")


class MemoryDeleteRequest(BaseModel):
    user_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,64}$")
    memory_id: str = Field(..., pattern=r"^[a-f0-9]{32}$")


def ok(data=None, message: str = "ok") -> JSONResponse:
    return JSONResponse({"code": 0, "message": message, "data": data})


def biz_error(code: int, message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"code": code, "message": message, "data": None},
    )


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
