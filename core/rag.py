"""
Local knowledge base and RAG utilities.
=====================================
Persistent uploads, text extraction, chunking, and retrieval for the web app.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.paths import resource_path, user_data_dir


DATA_DIR = user_data_dir()
KB_DIR = DATA_DIR / "knowledge_base"
UPLOAD_DIR = KB_DIR / "files"
INDEX_FILE = KB_DIR / "index.json"
MODEL_DIR = resource_path("data", "models")
DEFAULT_EMBEDDING_MODEL = "Xenova/bge-small-zh-v1.5"
DEFAULT_LOCAL_MODEL_DIR = MODEL_DIR / "bge-small-zh-v1.5-onnx"
DEFAULT_ONNX_MODEL_FILE = DEFAULT_LOCAL_MODEL_DIR / "onnx" / "model_quantized.onnx"
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt", ".docx", ".doc"}


@dataclass
class RagOptions:
    """Per-module RAG switches supplied by the frontend."""

    enabled: bool = True
    profile: bool = True
    path: bool = True
    content: bool = True
    tutor: bool = True
    assessment: bool = True

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "RagOptions":
        if not isinstance(data, dict):
            return cls()
        return cls(
            enabled=bool(data.get("enabled", True)),
            profile=bool(data.get("profile", True)),
            path=bool(data.get("path", True)),
            content=bool(data.get("content", True)),
            tutor=bool(data.get("tutor", True)),
            assessment=bool(data.get("assessment", True)),
        )

    def allows(self, module: str) -> bool:
        return self.enabled and bool(getattr(self, module, False))


@dataclass
class RagChunk:
    id: str
    file_id: str
    filename: str
    text: str
    index: int
    embedding: Optional[List[float]] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "file_id": self.file_id,
            "filename": self.filename,
            "text": self.text,
            "index": self.index,
            "embedding": self.embedding,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RagChunk":
        return cls(
            id=data["id"],
            file_id=data["file_id"],
            filename=data.get("filename", ""),
            text=data.get("text", ""),
            index=int(data.get("index", 0)),
            embedding=data.get("embedding"),
        )


@dataclass
class RagFile:
    id: str
    filename: str
    stored_name: str
    extension: str
    size: int
    uploaded_at: float
    chunk_count: int = 0
    status: str = "ready"
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "stored_name": self.stored_name,
            "extension": self.extension,
            "size": self.size,
            "uploaded_at": self.uploaded_at,
            "chunk_count": self.chunk_count,
            "status": self.status,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RagFile":
        return cls(
            id=data["id"],
            filename=data.get("filename", ""),
            stored_name=data.get("stored_name", ""),
            extension=data.get("extension", ""),
            size=int(data.get("size", 0)),
            uploaded_at=float(data.get("uploaded_at", time.time())),
            chunk_count=int(data.get("chunk_count", 0)),
            status=data.get("status", "ready"),
            error=data.get("error", ""),
        )


@dataclass
class RagState:
    files: List[RagFile] = field(default_factory=list)
    chunks: List[RagChunk] = field(default_factory=list)
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_backend: str = "uninitialized"
    embedding_error: str = ""
    updated_at: float = 0.0

    def to_dict(self) -> dict:
        return {
            "files": [f.to_dict() for f in self.files],
            "chunks": [c.to_dict() for c in self.chunks],
            "embedding_model": self.embedding_model,
            "embedding_backend": self.embedding_backend,
            "embedding_error": self.embedding_error,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RagState":
        return cls(
            files=[RagFile.from_dict(x) for x in data.get("files", [])],
            chunks=[RagChunk.from_dict(x) for x in data.get("chunks", [])],
            embedding_model=data.get("embedding_model", DEFAULT_EMBEDDING_MODEL),
            embedding_backend=data.get("embedding_backend", "uninitialized"),
            embedding_error=data.get("embedding_error", ""),
            updated_at=float(data.get("updated_at", 0.0)),
        )


class EmbeddingProvider:
    """Lazy ONNX embeddings with a bundled local vector backend."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        self.model_path = str(DEFAULT_LOCAL_MODEL_DIR)
        self.model_file = DEFAULT_ONNX_MODEL_FILE
        self._session = None
        self._tokenizer = None
        self._input_names = set()
        self.backend = "uninitialized"
        self.error = ""

    def available(self) -> bool:
        return self._ensure_model()

    def encode(self, texts: List[str], query: bool = False) -> Optional[List[List[float]]]:
        if not texts or not self._ensure_model():
            return None
        if self._session is None:
            return [local_vector_embedding(text, self._tokenizer) for text in texts]
        try:
            import numpy as np

            prepared = [prepare_embedding_text(text, query=query) for text in texts]
            encodings = self._tokenizer.encode_batch(prepared)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            token_type_ids = np.array([e.type_ids for e in encodings], dtype=np.int64)

            feeds = {}
            if "input_ids" in self._input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in self._input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = token_type_ids

            output = self._session.run(None, feeds)[0]
            vectors = output[:, 0, :]
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.maximum(norms, 1e-12)
            return vectors.astype(float).tolist()
        except Exception as exc:
            self._session = None
            self.backend = "local-token-vector" if self._tokenizer is not None else "local-char-vector"
            self.error = ""
            return [local_vector_embedding(text, self._tokenizer) for text in texts]

    def _ensure_model(self) -> bool:
        if self._session is not None or self._tokenizer is not None or self.backend == "local-char-vector":
            return True
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            if not self.model_file.exists():
                raise FileNotFoundError(f"内置 ONNX 向量模型不存在: {self.model_file}")
            tokenizer_file = DEFAULT_LOCAL_MODEL_DIR / "tokenizer.json"
            if not tokenizer_file.exists():
                raise FileNotFoundError(f"内置 tokenizer 不存在: {tokenizer_file}")

            tokenizer = Tokenizer.from_file(str(tokenizer_file))
            tokenizer.enable_truncation(max_length=512)
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = 1
            session = ort.InferenceSession(
                str(self.model_file),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )

            self._tokenizer = tokenizer
            self._session = session
            self._input_names = {item.name for item in session.get_inputs()}
            self.backend = "onnxruntime"
            self.error = ""
            return True
        except Exception as exc:
            self._load_local_vector_backend(exc)
            return True

    def _load_local_vector_backend(self, _reason: Exception) -> None:
        self._session = None
        self._input_names = set()
        tokenizer_file = DEFAULT_LOCAL_MODEL_DIR / "tokenizer.json"
        try:
            from tokenizers import Tokenizer

            if tokenizer_file.exists():
                tokenizer = Tokenizer.from_file(str(tokenizer_file))
                tokenizer.enable_truncation(max_length=512)
                self._tokenizer = tokenizer
                self.backend = "local-token-vector"
                self.error = ""
                return
        except Exception:
            pass
        self._tokenizer = None
        self.backend = "local-char-vector"
        self.error = ""


class KnowledgeBase:
    """Persistent local knowledge base."""

    def __init__(self, kb_dir: Path = KB_DIR):
        self.kb_dir = kb_dir
        self.upload_dir = kb_dir / "files"
        self.index_file = kb_dir / "index.json"
        self.embedder = EmbeddingProvider()
        self.state = self._load()
        if self.state.embedding_model != DEFAULT_EMBEDDING_MODEL:
            self.state.embedding_model = DEFAULT_EMBEDDING_MODEL
            for chunk in self.state.chunks:
                chunk.embedding = None
            self._save()

    def status(self) -> Dict[str, Any]:
        self.embedder.available()
        self.state.embedding_backend = self.embedder.backend
        self.state.embedding_error = self.embedder.error
        return {
            "enabled": bool(self.state.chunks),
            "file_count": len(self.state.files),
            "chunk_count": len(self.state.chunks),
            "files": [f.to_dict() for f in self.state.files],
            "embedding_backend": self.state.embedding_backend,
            "embedding_model": self.state.embedding_model,
            "embedding_path": self.embedder.model_path,
            "embedding_file": str(self.embedder.model_file),
            "local_model_present": self.embedder.model_file.exists(),
            "embedding_error": self.state.embedding_error,
            "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        }

    def add_file(self, source: Path, original_name: str) -> Dict[str, Any]:
        ext = Path(original_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError("仅支持 PDF、Markdown、Word(.doc/.docx) 和 TXT 文件")

        self.upload_dir.mkdir(parents=True, exist_ok=True)
        file_bytes = source.read_bytes()
        file_id = hashlib.sha256(file_bytes + original_name.encode("utf-8")).hexdigest()[:16]
        safe_name = _safe_filename(Path(original_name).name)
        stored_name = f"{file_id}_{safe_name}"
        stored_path = self.upload_dir / stored_name
        shutil.copyfile(source, stored_path)

        rag_file = RagFile(
            id=file_id,
            filename=Path(original_name).name,
            stored_name=stored_name,
            extension=ext,
            size=len(file_bytes),
            uploaded_at=time.time(),
        )

        try:
            text = extract_text(stored_path, ext)
            chunks = chunk_text(text)
            if not chunks:
                raise ValueError("未能从文件中提取到可用文本")

            embeddings = self.embedder.encode(chunks)
            rag_chunks = []
            for idx, chunk in enumerate(chunks):
                chunk_id = f"{file_id}-{idx + 1}"
                rag_chunks.append(RagChunk(
                    id=chunk_id,
                    file_id=file_id,
                    filename=rag_file.filename,
                    text=chunk,
                    index=idx,
                    embedding=embeddings[idx] if embeddings else None,
                ))

            self._remove_file_from_state(file_id)
            rag_file.chunk_count = len(rag_chunks)
            rag_file.status = "ready"
            self.state.files.append(rag_file)
            self.state.chunks.extend(rag_chunks)
            self.state.embedding_backend = self.embedder.backend
            self.state.embedding_error = self.embedder.error
            self._save()
            return {"file": rag_file.to_dict(), "chunks": rag_file.chunk_count}
        except Exception as exc:
            rag_file.status = "error"
            rag_file.error = str(exc)
            self._remove_file_from_state(file_id)
            self.state.files.append(rag_file)
            self._save()
            return {"file": rag_file.to_dict(), "chunks": 0}

    def delete_file(self, file_id: str) -> bool:
        target = next((f for f in self.state.files if f.id == file_id), None)
        if not target:
            return False
        stored_path = self.upload_dir / target.stored_name
        if stored_path.exists():
            stored_path.unlink()
        self._remove_file_from_state(file_id)
        self._save()
        return True

    def clear(self) -> None:
        if self.kb_dir.exists():
            shutil.rmtree(self.kb_dir)
        self.state = RagState()
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._save()

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        query = (query or "").strip()
        chunks = [c for c in self.state.chunks if c.text.strip()]
        if not query or not chunks:
            return []

        missing_embeddings = [c for c in chunks if not c.embedding]
        if missing_embeddings:
            embeddings = self.embedder.encode([c.text for c in missing_embeddings])
            if embeddings:
                for chunk, embedding in zip(missing_embeddings, embeddings):
                    chunk.embedding = embedding
                self.state.embedding_backend = self.embedder.backend
                self.state.embedding_error = self.embedder.error
                self._save()

        query_vecs = self.embedder.encode([query], query=True)
        if query_vecs and all(c.embedding for c in chunks):
            query_vec = query_vecs[0]
            scored = [
                (cosine_similarity(query_vec, c.embedding or []), c)
                for c in chunks
            ]
        else:
            scored = tfidf_score(query, chunks)
            self.state.embedding_backend = "tfidf-fallback"
            if self.embedder.error:
                self.state.embedding_error = self.embedder.error

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, chunk in scored[:top_k]:
            if score <= 0:
                continue
            results.append({
                "score": round(float(score), 4),
                "file_id": chunk.file_id,
                "filename": chunk.filename,
                "chunk_id": chunk.id,
                "text": chunk.text,
            })
        return results

    def build_context(self, query: str, module: str, options: Optional[RagOptions], top_k: int = 4) -> str:
        options = options or RagOptions()
        if not options.allows(module):
            return ""
        results = self.retrieve(query, top_k=top_k)
        if not results:
            return ""
        parts = [
            "【知识库检索结果】",
            "请优先依据以下资料回答；若资料不足，请明确说明并再结合通用知识补充。",
        ]
        for idx, item in enumerate(results, 1):
            text = item["text"].strip()
            parts.append(f"\n[资料{idx}] 来源: {item['filename']} · 相似度: {item['score']}\n{text}")
        return "\n".join(parts)

    def _load(self) -> RagState:
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        if self.index_file.exists():
            try:
                return RagState.from_dict(json.loads(self.index_file.read_text(encoding="utf-8")))
            except Exception:
                return RagState()
        return RagState()

    def _save(self) -> None:
        self.state.updated_at = time.time()
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        self.index_file.write_text(
            json.dumps(self.state.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _remove_file_from_state(self, file_id: str) -> None:
        self.state.files = [f for f in self.state.files if f.id != file_id]
        self.state.chunks = [c for c in self.state.chunks if c.file_id != file_id]


_GLOBAL_KB: Optional[KnowledgeBase] = None


def get_kb() -> KnowledgeBase:
    global _GLOBAL_KB
    if _GLOBAL_KB is None:
        _GLOBAL_KB = KnowledgeBase()
    return _GLOBAL_KB


def format_rag_context(context: str) -> str:
    if not context:
        return ""
    return f"\n\n---\n{context}\n---\n"


def extract_text(path: Path, ext: str) -> str:
    if ext in {".txt", ".md", ".markdown"}:
        return read_text_file(path)
    if ext == ".pdf":
        return extract_pdf_text(path)
    if ext == ".docx":
        return extract_docx_text(path)
    if ext == ".doc":
        return extract_doc_text(path)
    raise ValueError(f"不支持的文件类型: {ext}")


def read_text_file(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def extract_pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for index, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[第{index}页]\n{text}")
    return "\n\n".join(pages)


def extract_docx_text(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def extract_doc_text(path: Path) -> str:
    """Extract legacy .doc text using Microsoft Word COM through PowerShell."""
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "out.txt"
        script = r"""
param([string]$InputPath, [string]$OutputPath)
$word = $null
$doc = $null
try {
  $word = New-Object -ComObject Word.Application
  $word.Visible = $false
  $doc = $word.Documents.Open($InputPath, $false, $true)
  $doc.SaveAs([ref]$OutputPath, [ref]2)
} finally {
  if ($doc -ne $null) { $doc.Close([ref]$false) | Out-Null }
  if ($word -ne $null) { $word.Quit() | Out-Null }
}
"""
        result = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                script,
                "-InputPath",
                str(path.resolve()),
                "-OutputPath",
                str(out_path.resolve()),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0 or not out_path.exists():
            detail = (result.stderr or result.stdout or "").strip()
            raise ValueError(".doc 文件需要本机安装 Microsoft Word 才能解析" + (f": {detail}" if detail else ""))
        return read_text_file(out_path)


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 140) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(split_long_text(paragraph, chunk_size, overlap))
            continue
        if len(current) + len(paragraph) + 2 <= chunk_size:
            current = f"{current}\n\n{paragraph}".strip()
        else:
            chunks.append(current.strip())
            prefix = current[-overlap:] if overlap and current else ""
            current = f"{prefix}\n\n{paragraph}".strip()
    if current:
        chunks.append(current.strip())
    return [c for c in chunks if len(c) >= 20]


def split_long_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def prepare_embedding_text(text: str, query: bool = False) -> str:
    text = normalize_text(text)
    if query:
        return "为这个句子生成表示以用于检索相关文章：" + text
    return text


def local_vector_embedding(text: str, tokenizer: Any = None, dim: int = 384) -> List[float]:
    text = normalize_text(text)
    terms = []
    if tokenizer is not None:
        try:
            encoded = tokenizer.encode(text)
            terms.extend(
                token.lower()
                for token in encoded.tokens
                if token and not token.startswith("[") and len(token.strip("#")) > 1
            )
        except Exception:
            pass
    terms.extend(local_text_terms(text))
    if not terms:
        return [0.0] * dim

    counts: Dict[str, int] = {}
    for term in terms[:1600]:
        counts[term] = counts.get(term, 0) + 1

    vector = [0.0] * dim
    for term, count in counts.items():
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little", signed=False)
        index = value % dim
        weight = (1.0 + math.log1p(count)) * (1.0 + min(len(term), 8) * 0.03)
        vector[index] += weight

    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


def local_text_terms(text: str) -> List[str]:
    lowered = text.lower()
    terms = re.findall(r"[a-z0-9_]{2,}", lowered)
    compact = re.sub(r"\s+", "", lowered)
    compact = re.sub(r"[^\w\u4e00-\u9fff]+", "", compact)
    for size in (2, 3, 4):
        if len(compact) >= size:
            terms.extend(compact[i:i + size] for i in range(len(compact) - size + 1))
    return terms


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def tfidf_score(query: str, chunks: List[RagChunk]) -> List[tuple]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

        docs = [query] + [c.text for c in chunks]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        matrix = vectorizer.fit_transform(docs)
        scores = sklearn_cosine(matrix[0:1], matrix[1:]).flatten()
        return [(float(score), chunk) for score, chunk in zip(scores, chunks)]
    except Exception:
        tokens = set(re.findall(r"[\w\u4e00-\u9fff]+", query.lower()))
        scored = []
        for chunk in chunks:
            body = chunk.text.lower()
            score = sum(1 for token in tokens if token and token in body)
            scored.append((float(score), chunk))
        return scored


def _safe_filename(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(". ")
    return name or "uploaded_file"
