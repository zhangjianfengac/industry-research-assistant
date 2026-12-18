"""Agent 工具定义：local_search / web_search / memory。"""

from dataclasses import dataclass, field
from typing import Literal

from langchain.tools import ToolRuntime, tool

from app import memory as memory_service
from app.config import TOP1_THRESHOLD, logger
from app.retrieval import format_hits, hybrid_search
from app.web_search import run_web_search


@dataclass
class AskContext:
    user_id: str
    sources: list[dict] = field(default_factory=list)


def record_sources(runtime: ToolRuntime, items: list[dict]) -> None:
    """把本轮命中的资料来源收集到请求上下文，供 SSE 推送给前端。"""
    context = getattr(runtime, "context", None)
    if context is None or not hasattr(context, "sources"):
        return
    existing = {item.get("source") for item in context.sources}
    for item in items:
        source = item.get("source", "")
        if source and source not in existing:
            context.sources.append({
                "source": source,
                "doc_type": item.get("doc_type", item.get("type", "")),
            })
            existing.add(source)


@tool
def local_search(query: str, runtime: ToolRuntime) -> str:
    """检索本地行业知识库（BM25 关键词 + 向量语义混合检索，RRF 融合后取 Top7）。
    回答行业或知识类问题前必须先调用本工具。
    若返回 status: INSUFFICIENT，必须继续调用 web_search；若返回 status: SUCCESS，直接根据资料回答。
    """
    try:
        hits, top1_score = hybrid_search(query)
    except Exception:
        logger.exception("local_search 执行异常")
        return (
            '{"status": "ERROR", "message": "本地知识库检索异常，'
            '请告知用户系统暂时不可用，不要编造内容。"}'
        )

    if not hits or top1_score < TOP1_THRESHOLD:
        logger.info(
            "本地知识库资料不足 top1=%.2f < 阈值 %.2f，交由 Agent 调用 web_search",
            top1_score, TOP1_THRESHOLD,
        )
        return (
            '{"status": "INSUFFICIENT", "message": "本地知识库资料不足'
            f'（Top1 相似度 {top1_score:.2f}，低于阈值 {TOP1_THRESHOLD:.2f}）。'
            '请立即调用 web_search 工具联网检索后再回答。"}'
        )

    record_sources(runtime, hits)
    return (
        "status: SUCCESS\n本地知识库检索结果（引用时保留编号）：\n\n"
        + format_hits(hits)
        + "\n\n本地资料充足，请直接根据以上资料回答，无需调用 web_search。"
    )


@tool
def web_search(query: str, runtime: ToolRuntime) -> str:
    """使用 DuckDuckGo 联网检索并抓取网页正文，MD5 去重后增量入库 Milvus，再返回可引用资料。
    仅当 local_search 返回 status: INSUFFICIENT 时调用；本地资料充足时不要调用。
    """
    result = run_web_search(query)
    if result.sources:
        record_sources(runtime, result.sources)
    return result.content


@tool
def memory(action: Literal["read", "save"], runtime: ToolRuntime, content: str = "") -> str:
    """读写用户长期偏好记忆（按 user_id 存储在 Milvus 中）。
    - action="read"：读取已保存的长期偏好；
    - action="save"：保存用户明确表达的长期偏好，content 为偏好内容。
    仅当用户明确要求记住偏好时调用 save；普通提问不要调用本工具。
    """
    user_id = runtime.context.user_id
    try:
        if action == "read":
            prefs = memory_service.list_user_memories(user_id)
            return "用户长期偏好：" + ("；".join(prefs) if prefs else "暂无")
        if action == "save":
            text = (content or "").strip()
            if not text:
                return "保存失败：偏好内容不能为空。"
            saved = memory_service.save_user_memory(user_id, text)
            return f"已记住用户偏好：{text}" if saved else "该偏好已存在，无需重复保存。"
        return "不支持的操作，仅支持 read / save。"
    except Exception:
        logger.exception("memory 工具执行异常")
        return "长期记忆服务暂时不可用，请告知用户稍后重试。"
