"""联网检索服务：DuckDuckGo 搜索 -> 网页正文抽取 -> MD5 去重入库 -> 返回可引用资料。"""

import hashlib
import re
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser

import httpx
from ddgs import DDGS

from app import vector_store
from app.config import (
    WEB_CACHE_TTL,
    WEB_PAGE_TIMEOUT,
    WEB_SEARCH_TIMEOUT,
    WEB_TOP_N,
    logger,
)
from app.documents import split_document
from app.embedder import embed_texts
from app.retrieval import chunk_index, format_hits, hybrid_search

# 网页抓取缓存：URL -> (写入时间, 正文)
_page_cache: dict[str, tuple[float, str]] = {}


class HTMLTextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "iframe", "template"}
    _BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data):
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def extract_readable_text(html: str) -> str:
    parser = HTMLTextExtractor()
    try:
        parser.feed(html)
    except Exception:
        pass
    return parser.get_text()


def fetch_page_text(url: str) -> str:
    now = time.time()
    cached = _page_cache.get(url)
    if cached and now - cached[0] < WEB_CACHE_TTL:
        return cached[1]
    try:
        with httpx.Client(
            timeout=WEB_PAGE_TIMEOUT,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            },
        ) as client:
            response = client.get(url)
            response.raise_for_status()
        text = extract_readable_text(response.text)[:20000]
    except Exception as exc:
        logger.warning("抓取网页失败 url=%s err=%s", url, exc)
        return ""
    if len(text) >= 80:
        _page_cache[url] = (now, text)
    return text


def ingest_web_page(title: str, url: str, text: str) -> tuple[int, bool]:
    """网页正文去重并增量入库。返回 (新增分块数, 是否已存在)。"""
    clean_text = f"{title}\n{text}".strip() if title else text.strip()
    if len(clean_text) < 30:
        return 0, False
    doc_md5 = hashlib.md5(clean_text.encode("utf-8")).hexdigest()
    if vector_store.doc_md5_exists(doc_md5):
        return 0, True
    chunks = split_document(clean_text, source=url, doc_type="web", doc_md5=doc_md5)
    if not chunks:
        return 0, False
    vectors = embed_texts([chunk["text"] for chunk in chunks])
    vector_store.insert_chunks(chunks, vectors)
    chunk_index.add(chunks)
    return len(chunks), False


@dataclass
class WebSearchResult:
    content: str
    sources: list[dict] = field(default_factory=list)
    success: bool = False


def _normalize_result_url(url: str) -> str:
    if url.startswith("//"):
        return "https:" + url
    return url


def _search_with_ddgs(query: str) -> list[dict]:
    """ddgs 联网检索：优先 DuckDuckGo，遇到 202 反爬或无结果时切换 Yahoo 后端。"""
    attempts = [
        ("DuckDuckGo", "duckduckgo"),
        ("Yahoo", "yahoo"),
    ]
    for label, backend in attempts:
        try:
            results = DDGS(timeout=WEB_SEARCH_TIMEOUT).text(
                query, max_results=WEB_TOP_N, backend=backend
            )
        except Exception as exc:
            logger.warning("ddgs 联网检索失败（%s）：%s", label, exc)
            continue
        valid = [
            item
            for item in results
            if _normalize_result_url(
                (item.get("href") or item.get("url") or "").strip()
            ).startswith("http")
        ]
        if valid:
            logger.info("ddgs 联网检索成功（%s），返回 %d 条结果", label, len(valid))
            return valid
        logger.warning("ddgs 联网检索无有效结果（%s）", label)
    return []


def run_web_search(query: str) -> WebSearchResult:
    """执行联网检索并返回可引用资料。"""
    logger.info("调用 ddgs 联网检索：%s", query)
    results = _search_with_ddgs(query)

    if not results:
        return WebSearchResult(
            content=(
                "联网检索未获取到有效结果。请直接向用户说明：当前未能检索到可靠资料，"
                "建议换个问法或上传相关行业资料后再试。禁止编造任何数据、数字或来源，也不要描述检索过程。"
            )
        )

    logger.info("联网检索返回 %d 条结果，开始抓取正文并增量入库", len(results))
    attempted = 0
    new_docs = 0
    reused_docs = 0
    valid_urls: list[str] = []

    for item in results:
        url = _normalize_result_url((item.get("href") or item.get("url") or "").strip())
        title = (item.get("title") or "").strip()
        snippet = (item.get("body") or "").strip()
        if not url.startswith("http"):
            continue
        attempted += 1
        page_text = fetch_page_text(url)
        text = page_text if len(page_text) >= 120 else snippet
        if len(text) < 30:
            continue
        try:
            chunk_count, existed = ingest_web_page(title, url, text)
        except Exception:
            logger.exception("网页入库失败 url=%s", url)
            continue
        if existed:
            reused_docs += 1
        elif chunk_count > 0:
            new_docs += 1
        valid_urls.append(url)

    if not valid_urls:
        return WebSearchResult(
            content=(
                "联网检索没有获得可用的网页正文。请直接向用户说明：当前未能检索到可靠资料，"
                "建议换个问法或上传相关行业资料后再试。禁止编造任何数据、数字或来源，也不要描述检索过程。"
            )
        )

    try:
        hits, _ = hybrid_search(query, top_n=10)
    except Exception:
        logger.exception("联网资料入库后检索失败")
        return WebSearchResult(
            content=(
                "联网检索已完成但后续检索出现异常。请直接向用户说明：系统暂时无法完成检索，请稍后重试。"
                "禁止编造任何内容。"
            )
        )

    web_hits = [hit for hit in hits if hit["source"] in valid_urls][:5]
    if not web_hits:
        web_hits = [hit for hit in hits if hit.get("doc_type") == "web"][:5]
    if not web_hits:
        return WebSearchResult(
            content=(
                "联网资料已入库但未匹配到相关内容。请直接向用户说明：当前未能检索到与该问题相关的可靠资料，"
                "建议换个问法或上传相关行业资料后再试。禁止编造任何数据或来源，也不要描述检索过程。"
            )
        )

    summary = (
        f"联网检索完成：抓取 {attempted} 个网页，新入库 {new_docs} 篇，"
        f"已存在跳过 {reused_docs} 篇（MD5 去重）。以下为可参考资料：\n\n"
    )
    content = summary + format_hits(web_hits) + "\n\n请根据以上资料回答，并保留引用编号。"
    sources = [{"source": url, "doc_type": "web"} for url in valid_urls]
    return WebSearchResult(content=content, sources=sources, success=True)
