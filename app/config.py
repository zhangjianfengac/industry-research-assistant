"""全局配置与日志。"""

import logging
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
MILVUS_URI = os.getenv("MILVUS_URI", "http://127.0.0.1:19530")

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
EMBED_LOCAL_ONLY = os.getenv("EMBED_LOCAL_ONLY", "1") == "1"

# 切片：块 450 token，重叠 80 token
CHUNK_SIZE = 450
CHUNK_OVERLAP = 80

# 混合检索：两路各召回 20，RRF 融合后取 Top7
TOP_K_RECALL = 20
TOP_N_FINAL = 7
RRF_K = 60

# 本地知识库 Top1 相似度低于该阈值时，判定资料不足并触发联网检索
TOP1_THRESHOLD = float(os.getenv("TOP1_THRESHOLD", "0.62"))

# Milvus HNSW 索引参数
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
SEARCH_EF = 64

# 短期记忆：消息数超过阈值触发摘要压缩，保留最近若干条原文
SUMMARY_TRIGGER_MESSAGES = 16
SUMMARY_KEEP_MESSAGES = 6

CHUNKS_COLLECTION = "research_chunks"
MEMORY_COLLECTION = "user_memories"
CONVERSATION_COLLECTION = "conversation_messages"
RECALL_LIMIT = 16384

MAX_FILE_SIZE = 10 * 1024 * 1024
ALLOWED_EXTS = {".txt", ".md", ".docx", ".pdf"}

WEB_TOP_N = 3
WEB_SEARCH_TIMEOUT = 8
WEB_PAGE_TIMEOUT = 8.0
WEB_CACHE_TTL = 3600
ANSWER_CACHE_TTL = 1800

BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("research_assistant")
