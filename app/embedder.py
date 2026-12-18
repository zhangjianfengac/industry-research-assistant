"""向量化模型：bge-small-zh-v1.5（SentenceTransformer）与分词工具。"""

import re

from sentence_transformers import SentenceTransformer

from app.config import BGE_QUERY_PREFIX, EMBED_LOCAL_ONLY, EMBED_MODEL_NAME, logger

_embedder: SentenceTransformer | None = None

_WORD_PATTERN = re.compile(r"[a-zA-Z0-9]+")
_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]+")


def init_embedder() -> SentenceTransformer:
    global _embedder
    logger.info("正在加载 embedding 模型：%s", EMBED_MODEL_NAME)
    _embedder = SentenceTransformer(EMBED_MODEL_NAME, local_files_only=EMBED_LOCAL_ONLY)
    return _embedder


def get_embedder() -> SentenceTransformer:
    if _embedder is None:
        raise RuntimeError("embedding 模型尚未初始化")
    return _embedder


def get_dimension() -> int:
    model = get_embedder()
    if hasattr(model, "get_embedding_dimension"):
        return int(model.get_embedding_dimension())
    return int(model.get_sentence_embedding_dimension())


def embed_texts(texts: list[str]) -> list[list[float]]:
    vectors = get_embedder().encode(texts, normalize_embeddings=True, batch_size=32)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    # bge 系列检索建议：query 加指令前缀，文档不加
    return embed_texts([BGE_QUERY_PREFIX + text])[0]


def count_tokens(text: str) -> int:
    return len(get_embedder().tokenizer.encode(text, add_special_tokens=False))


def bm25_tokenize(text: str) -> list[str]:
    """BM25 分词：英文/数字按词，中文按字符二元组（无需额外分词依赖）。"""
    lowered = text.lower()
    tokens = _WORD_PATTERN.findall(lowered)
    for segment in _CJK_PATTERN.findall(lowered):
        if len(segment) == 1:
            tokens.append(segment)
        else:
            tokens.extend(segment[i:i + 2] for i in range(len(segment) - 1))
    return tokens or [lowered[:1] or "_"]
