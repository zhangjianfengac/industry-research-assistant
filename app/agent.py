"""Agent 构建与流式对话：create_agent + 动态提示词 + 摘要中间件 + 问题缓存。"""

import asyncio
import hashlib
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware, dynamic_prompt
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

from app import conversations
from app.config import (
    ANSWER_CACHE_TTL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    SUMMARY_KEEP_MESSAGES,
    SUMMARY_TRIGGER_MESSAGES,
    logger,
)
from app.memory import retrieve_user_memories
from app.tools import AskContext, local_search, memory, web_search

_agent = None

# 问题级缓存：md5(user_id + 归一化问题) -> (写入时间, 答案)
_answer_cache: dict[str, tuple[float, str]] = {}

TOOL_LABELS = {
    "local_search": "正在检索本地知识库…",
    "web_search": "正在联网检索…",
    "memory": "正在更新长期记忆…",
}

SYSTEM_PROMPT = """你是严谨的行业调研助手。请先判断用户意图，再严格按对应场景调用工具，不得跳过：

【场景一：用户明确要求记住长期偏好】
当用户说“记住……”“以后回答……”“我的偏好是……”等明确要求记住长期偏好时：
必须调用 memory 工具，action 填 "save"，content 填用户表达的长期偏好；
不要调用 local_search 或 web_search；保存成功后用一句话确认即可。

【场景二：用户询问你记住了他什么偏好】
必须调用 memory 工具，action 填 "read"，根据返回内容回答；
不要调用 local_search 或 web_search。

【场景三：其他行业或知识类问题】
第一步：必须调用 local_search 工具，即使你认为自己知道答案，也禁止直接回答。
第二步：查看 local_search 的返回内容：
- 如果返回内容包含 status: INSUFFICIENT，你必须立即调用 web_search 工具联网检索，禁止直接回答，禁止编造数据。
- 如果返回内容包含 status: SUCCESS，根据资料直接回答，不要再调用 web_search。
第三步：根据工具返回的资料回答，引用处保留编号如 [1][2]，至少标注一个编号。
如果所有工具都没有获取到可靠资料，直接回答“当前未能检索到可靠资料，建议换个问法或上传相关资料后再试”，不允许编造任何数据、数字或来源，也不要标注引用编号。

【回答要求】
- 只输出面向用户的最终结论；调用工具时不要输出任何文字，禁止输出“我们将首先调用……”“我们将联网检索……”“接下来调用……”这类工具调用计划或过程说明，也不要输出 JSON 格式的工具调用参数。
- 请用简体中文回答，先给结论再分点。"""

SUMMARY_PROMPT = (
    "请把下面的对话历史压缩成简洁的中文摘要，保留用户关注的行业、关键结论、"
    "已确认的事实和未完成的问题，不要添加新信息。\n\n对话历史：\n{messages}\n\n摘要："
)


def _last_user_query(messages) -> str:
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage):
            content = message.content
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    item if isinstance(item, str) else str(item.get("text", ""))
                    for item in content
                    if isinstance(item, (str, dict))
                )
    return ""


@dynamic_prompt
def system_prompt_with_preferences(request) -> str:
    context = getattr(request.runtime, "context", None)
    user_id = getattr(context, "user_id", None) if context else None
    prefs: list[str] = []
    if user_id:
        query = _last_user_query(getattr(request, "messages", None))
        try:
            prefs = retrieve_user_memories(user_id, query)
        except Exception:
            logger.exception("读取用户长期记忆失败 user_id=%s", user_id)
    if not prefs:
        return SYSTEM_PROMPT
    return (
        f"{SYSTEM_PROMPT}\n"
        f"用户长期记忆（按 user_id 过滤并从 Milvus 向量检索得到的历史偏好，"
        f"仅作表达风格参考，不改变事实与工具规则）：{'；'.join(prefs)}"
    )


def init_agent():
    global _agent
    chat_model = ChatOllama(
        model=OLLAMA_MODEL,
        temperature=0,
        base_url=OLLAMA_BASE_URL,
        # 本机 Ollama 请求禁用环境代理，避免关闭梯子后代理残留导致连接失败
        async_client_kwargs={"trust_env": False},
        sync_client_kwargs={"trust_env": False},
    )
    summarization = SummarizationMiddleware(
        model=chat_model,
        trigger=("messages", SUMMARY_TRIGGER_MESSAGES),
        keep=("messages", SUMMARY_KEEP_MESSAGES),
        summary_prompt=SUMMARY_PROMPT,
    )
    _agent = create_agent(
        model=chat_model,
        tools=[local_search, web_search, memory],
        middleware=[summarization, system_prompt_with_preferences],
        context_schema=AskContext,
        checkpointer=InMemorySaver(),
    )
    logger.info(
        "Agent 构建完成：model=%s | tools=local_search/web_search/memory | "
        "短期记忆=InMemorySaver(thread_id) | 摘要触发=%d条/保留=%d条",
        OLLAMA_MODEL, SUMMARY_TRIGGER_MESSAGES, SUMMARY_KEEP_MESSAGES,
    )
    return _agent


def get_agent():
    if _agent is None:
        raise RuntimeError("Agent 尚未初始化")
    return _agent


_SENTENCE_END = re.compile(r"[。！？!?；;\n]")
_PLAN_VERB = re.compile(r"(调用|检索|搜索|联网|查询|查找)")
_PLAN_SUBJECT = re.compile(r"^(好的[，,]\s*)?(我们|我|先|首先|接下来|现在|下面|正在|将)")
_PLAN_STARTERS = ("好的", "我们", "我", "先", "首先", "接下来", "现在", "下面", "正在", "将")
_TOOL_JSON = re.compile(r'^\s*\{\s*"name"\s*:\s*"(local_search|web_search|memory)".*"arguments"')


class _NarrationFilter:
    """流式过滤工具调用计划/过程说明：仅句首短暂缓冲判定，正文逐字透传，避免流式卡顿。"""

    def __init__(self) -> None:
        self._buffer = ""
        self._state = "start"  # start=句首判定, pass=正文透传, drop=丢弃过程句

    @staticmethod
    def _decide(buffer: str) -> str:
        stripped = buffer.strip()
        if not stripped:
            return "wait"
        if stripped.startswith("{"):
            if "}" in stripped or _SENTENCE_END.search(stripped):
                return "drop" if _TOOL_JSON.match(stripped) else "pass"
            return "wait"
        cleaned = re.sub(r"^[\s>*\-#\d.、]+", "", stripped)
        if _PLAN_SUBJECT.match(cleaned) and _PLAN_VERB.search(cleaned):
            return "drop"
        if _SENTENCE_END.search(cleaned) or len(cleaned) > 24:
            return "pass"
        if not cleaned:
            return "wait"
        if any(starter.startswith(cleaned) or cleaned.startswith(starter) for starter in _PLAN_STARTERS):
            return "wait"
        return "pass"

    def feed(self, chunk: str) -> str:
        out: list[str] = []
        for ch in chunk:
            if self._state == "drop":
                if _SENTENCE_END.match(ch):
                    self._state = "start"
                continue
            if self._state == "pass":
                out.append(ch)
                if _SENTENCE_END.match(ch):
                    self._state = "start"
                continue
            self._buffer += ch
            decision = self._decide(self._buffer)
            if decision == "drop":
                self._buffer = ""
                self._state = "start" if _SENTENCE_END.match(ch) else "drop"
            elif decision == "pass":
                out.append(self._buffer)
                self._buffer = ""
                self._state = "start" if _SENTENCE_END.match(ch) else "pass"
        return "".join(out)

    def flush(self) -> str:
        rest, self._buffer = self._buffer, ""
        if self._state == "drop":
            self._state = "start"
            return ""
        if self._state == "pass":
            return rest
        return "" if self._decide(rest) == "drop" else rest


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content or "")


async def chat_stream(
    question: str,
    thread_id: str,
    user_id: str,
    is_disconnected: Callable[[], Awaitable[bool]],
    request_id: str = "-",
) -> AsyncIterator[tuple[str, dict]]:
    """执行一次问答，按事件名与数据产出：tool_start / tool_end / token / sources / done / error。"""
    agent = get_agent()
    config = {"configurable": {"thread_id": thread_id}}
    normalized = re.sub(r"\s+", "", question).lower()
    cache_key = hashlib.md5(f"{user_id}:{normalized}".encode("utf-8")).hexdigest()

    stream = None
    full_answer = ""
    context = AskContext(user_id=user_id)
    used_tools: list[str] = []
    started_tools: set[str] = set()
    finished_tools: set[str] = set()
    narration_filter = _NarrationFilter()
    is_new_thread = False

    try:
        try:
            owner = conversations.get_thread_owner(thread_id)
        except Exception:
            logger.exception("检查会话归属失败 thread_id=%s", thread_id)
            owner = None
        if owner and owner != user_id:
            yield "error", {
                "code": "FORBIDDEN",
                "message": "会话不存在或不属于当前用户，请新建会话后继续提问。",
            }
            return

        # 服务重启后内存状态丢失，从 Milvus 会话历史恢复上下文
        try:
            snapshot = await agent.aget_state(config)
            state_messages = snapshot.values.get("messages") if snapshot and snapshot.values else None
        except Exception:
            logger.exception("读取会话状态失败 thread_id=%s", thread_id)
            state_messages = None

        if not state_messages:
            try:
                history = conversations.get_history_messages(user_id, thread_id)
            except Exception:
                logger.exception("读取会话历史失败 thread_id=%s", thread_id)
                history = []
            if history:
                restored_messages = [
                    HumanMessage(content=item.get("content", ""))
                    if item.get("role") == "user"
                    else AIMessage(content=item.get("content", ""))
                    for item in history
                ]
                try:
                    await agent.aupdate_state(config, {"messages": restored_messages})
                    logger.info(
                        "已从会话历史恢复上下文 thread_id=%s messages=%d",
                        thread_id, len(restored_messages),
                    )
                except Exception:
                    logger.exception("恢复会话上下文失败 thread_id=%s", thread_id)
                is_new_thread = False
            else:
                is_new_thread = True

        # 仅新会话首问尝试命中问题级缓存，多轮追问依赖上下文不走缓存
        if is_new_thread:
            cached = _answer_cache.get(cache_key)
            if cached and time.time() - cached[0] < ANSWER_CACHE_TTL:
                cached_answer = cached[1]
                # 同步写入会话状态，保证后续追问仍有上下文
                await agent.aupdate_state(
                    config,
                    {"messages": [HumanMessage(content=question), AIMessage(content=cached_answer)]},
                )
                try:
                    conversations.save_exchange(user_id, thread_id, question, cached_answer, [], [])
                except Exception:
                    logger.exception("保存会话历史失败 thread_id=%s", thread_id)
                logger.info("命中问题缓存 thread_id=%s key=%s", thread_id, cache_key[:8])
                yield "token", {"content": cached_answer}
                yield "done", {"answer": cached_answer, "thread_id": thread_id, "cached": True}
                return

        stream = agent.astream(
            {"messages": [{"role": "user", "content": question}]},
            config=config,
            context=context,
            stream_mode=["messages", "updates"],
        )

        async for mode, event in stream:
            if await is_disconnected():
                logger.info("客户端已断开，终止流式输出 thread_id=%s", thread_id)
                break

            if mode == "messages":
                chunk, metadata = event
                if (
                    metadata.get("langgraph_node") == "model"
                    and isinstance(chunk, AIMessageChunk)
                    and chunk.content
                ):
                    text = _message_text(chunk.content)
                    if text:
                        visible = narration_filter.feed(text)
                        if visible:
                            full_answer += visible
                            if visible.strip() or full_answer.strip():
                                yield "token", {"content": visible}

            elif mode == "updates":
                for node, update in (event or {}).items():
                    if not isinstance(update, dict):
                        continue
                    messages = update.get("messages", [])
                    if node == "model":
                        for message in messages:
                            for tool_call in getattr(message, "tool_calls", None) or []:
                                name = tool_call.get("name", "")
                                if not name or name in started_tools:
                                    continue
                                started_tools.add(name)
                                yield "tool_start", {
                                    "name": name,
                                    "label": TOOL_LABELS.get(name, f"正在调用 {name}…"),
                                }
                    elif node == "tools":
                        for message in messages:
                            name = getattr(message, "name", "")
                            content = _message_text(getattr(message, "content", ""))
                            summary = content[:160].replace("\n", " ")
                            if len(content) > 160:
                                summary += "…"
                            if name and name not in used_tools:
                                used_tools.append(name)
                            if not name or name in finished_tools:
                                continue
                            finished_tools.add(name)
                            yield "tool_end", {"name": name, "summary": summary}

        tail = narration_filter.flush()
        if tail:
            full_answer += tail
            if tail.strip() or full_answer.strip():
                yield "token", {"content": tail}

        if await is_disconnected():
            return

        if context.sources:
            yield "sources", {"items": context.sources[:8]}

        if not full_answer.strip():
            full_answer = "当前未能检索到可靠资料，建议换个问法或先上传相关行业资料后再试。"
            yield "token", {"content": full_answer}

        try:
            conversations.save_exchange(
                user_id, thread_id, question, full_answer, used_tools, context.sources[:8]
            )
        except Exception:
            logger.exception("保存会话历史失败 thread_id=%s", thread_id)

        if is_new_thread:
            _answer_cache[cache_key] = (time.time(), full_answer)

        yield "done", {"answer": full_answer, "thread_id": thread_id}

    except asyncio.CancelledError:
        logger.info("请求被取消（客户端断开），已停止模型推理 thread_id=%s", thread_id)
        raise
    except Exception as exc:
        logger.exception(
            "问答流式处理异常 request_id=%s thread_id=%s: %s",
            request_id, thread_id, exc,
        )
        yield "error", {
            "code": "SYSTEM_ERROR",
            "message": "服务暂时不可用，请稍后重试。",
        }
    finally:
        if stream is not None:
            try:
                await stream.aclose()
            except Exception:
                pass
