"""文档解析与入库：LangChain Loader -> 递归切片 -> bge 向量化 -> Milvus。"""

import hashlib
import os
import tempfile
import time

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import vector_store
from app.config import CHUNK_OVERLAP, CHUNK_SIZE, logger
from app.embedder import count_tokens, embed_texts
from app.retrieval import chunk_index


class DuplicateDocumentError(Exception):
    pass


class DocumentParseError(Exception):
    pass


class EmptyDocumentError(Exception):
    pass


def _decode_text(data: bytes) -> str:
    """兼容 UTF-8 / UTF-16 / GBK 等常见文本编码。"""
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig", errors="replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    for encoding in ("utf-8", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _load_documents_from_bytes(data: bytes, ext: str) -> list:
    """用 LangChain Loader 解析 txt / md / docx / pdf（PDF 仅文字层，不支持 OCR）。"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        if ext in (".txt", ".md"):
            tmp.write(_decode_text(data).encode("utf-8"))
        else:
            tmp.write(data)
        tmp_path = tmp.name
    try:
        if ext == ".pdf":
            loader = PyPDFLoader(tmp_path)
        elif ext == ".docx":
            loader = Docx2txtLoader(tmp_path)
        else:
            loader = TextLoader(tmp_path, encoding="utf-8")
        return loader.load()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=count_tokens,
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", ". ", " ", ""],
    keep_separator=True,
)


def split_document(text: str, source: str, doc_type: str, doc_md5: str) -> list[dict]:
    pieces = [piece.strip() for piece in text_splitter.split_text(text) if piece.strip()]
    created_at = int(time.time())
    return [
        {
            "id": f"{doc_md5}_{index}",
            "text": piece,
            "source": source,
            "doc_type": doc_type,
            "doc_md5": doc_md5,
            "chunk_index": index,
            "created_at": created_at,
        }
        for index, piece in enumerate(pieces)
    ]


def ingest_file(filename: str, data: bytes) -> dict:
    """校验 MD5 查重 -> 解析 -> 切片 -> 向量化 -> 写入 Milvus 与 BM25 索引。"""
    md5 = hashlib.md5(data).hexdigest()
    if vector_store.doc_md5_exists(md5):
        raise DuplicateDocumentError("该文档已存在，无需重复上传")

    ext = os.path.splitext(filename)[1].lower()
    try:
        documents = _load_documents_from_bytes(data, ext)
    except Exception as exc:
        logger.warning("文档解析失败 file=%s err=%s", filename, exc)
        raise DocumentParseError("文件解析失败，请确认文件未损坏且格式正确") from exc

    text = "\n".join(str(getattr(doc, "page_content", "") or "") for doc in documents).strip()
    if len(text) < 10:
        if ext == ".pdf":
            raise EmptyDocumentError("未从 PDF 中提取到文字：仅支持 PDF 文字层，不支持扫描件或图片 OCR")
        raise EmptyDocumentError("未从文件中提取到有效文字内容")

    chunks = split_document(text, source=filename, doc_type="file", doc_md5=md5)
    if not chunks:
        raise EmptyDocumentError("文档内容为空，无法切分")

    vectors = embed_texts([chunk["text"] for chunk in chunks])
    vector_store.insert_chunks(chunks, vectors)
    chunk_index.add(chunks)
    return {
        "md5": md5,
        "filename": filename,
        "chunk_count": len(chunks),
        "text_length": len(text),
    }


def list_documents() -> list[dict]:
    rows = vector_store.load_all_chunks()
    aggregated: dict[str, dict] = {}
    for row in rows:
        md5 = row.get("doc_md5", "")
        if not md5:
            continue
        item = aggregated.get(md5)
        if item is None:
            item = {
                "md5": md5,
                "source": row.get("source", ""),
                "doc_type": row.get("doc_type", ""),
                "chunk_count": 0,
                "created_at": row.get("created_at", 0),
            }
            aggregated[md5] = item
        item["chunk_count"] += 1
        item["created_at"] = max(item["created_at"], row.get("created_at", 0))
    return sorted(aggregated.values(), key=lambda item: item["created_at"], reverse=True)


def delete_document(md5: str) -> bool:
    if not vector_store.doc_md5_exists(md5):
        return False
    vector_store.delete_chunks_by_md5(md5)
    chunk_index.remove_doc(md5)
    return True
