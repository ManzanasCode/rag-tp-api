"""
RAG Totalplay V10 — FastAPI Backend (Retrieval-Only Refactor)
The /api/rag/query endpoint now returns structured context (chunks, QA pairs,
instructions) for n8n to build the final answer.  No Gemini generation here.
All other endpoints (CRUD, ratings, sessions, steps, stats) remain intact.

Tables: rag_documents, rag_chunks, rag_instructions, rag_qa_pairs,
        rag_query_log, rag_ratings, rc_sentinel_chat_history,
        rc_sentinel_sessions, rc_sentinel_steps
"""

import os, io, json, time, uuid, asyncio, urllib.request, urllib.error
from typing import Optional
from contextlib import asynccontextmanager

import asyncpg
import numpy as np
import google.generativeai as genai
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# -- Config --
POSTGRES_DSN = (
    f"postgresql://{os.getenv('POSTGRES_USER','rag_admin')}:"
    f"{os.getenv('POSTGRES_PASSWORD','rag_s3cur3_2026')}@"
    f"{os.getenv('POSTGRES_HOST','localhost')}:"
    f"{os.getenv('POSTGRES_PORT','5432')}/"
    f"{os.getenv('POSTGRES_DB','rag_totalplay')}"
)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "768"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.55"))
UPLOAD_DIR = "/app/uploads"

EMBEDDING_CANDIDATES = [
    "gemini-embedding-001",
    "gemini-embedding-2-preview",
    "text-embedding-004",
    "embedding-001",
]

os.makedirs(UPLOAD_DIR, exist_ok=True)

pool: Optional[asyncpg.Pool] = None


def _detect_embedding_model() -> str:
    global EMBEDDING_MODEL
    if EMBEDDING_MODEL:
        print(f"[EMBEDDING] Using configured model: {EMBEDDING_MODEL}")
        return EMBEDDING_MODEL
    for candidate in EMBEDDING_CANDIDATES:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{candidate}:embedContent?key={GEMINI_API_KEY}"
            payload = json.dumps({
                "model": f"models/{candidate}",
                "content": {"parts": [{"text": "test"}]}
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            if "embedding" in data:
                dim = len(data["embedding"]["values"])
                print(f"[EMBEDDING] Auto-detected model: {candidate} (dim={dim})")
                EMBEDDING_MODEL = candidate
                return candidate
        except urllib.error.HTTPError as e:
            body = e.read().decode()
            if e.code == 400 and "API_KEY_INVALID" in body:
                print(f"[EMBEDDING] *** API KEY INVALIDA *** Verifica GEMINI_API_KEY en .env")
                EMBEDDING_MODEL = candidate
                return candidate
            print(f"[EMBEDDING] {candidate} not available (HTTP {e.code})")
            continue
        except Exception as e:
            print(f"[EMBEDDING] {candidate} error: {e}")
            continue
    EMBEDDING_MODEL = "embedding-001"
    print(f"[EMBEDDING] Fallback to: {EMBEDDING_MODEL}")
    return EMBEDDING_MODEL


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pool
    genai.configure(api_key=GEMINI_API_KEY)
    _detect_embedding_model()
    pool = await asyncpg.create_pool(POSTGRES_DSN, min_size=2, max_size=10)
    yield
    await pool.close()


app = FastAPI(title="RAG Totalplay V10 API", version="10.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ALL_RAG_TABLES = [
    "rag_documents", "rag_chunks", "rag_instructions",
    "rag_qa_pairs", "rag_query_log", "rag_ratings",
    "rc_sentinel_chat_history", "rc_sentinel_sessions", "rc_sentinel_steps"
]


# ===================================================================
#  UTILITIES
# ===================================================================

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = start + size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk.strip())
        start += size - overlap
    return chunks


def _embed_request(endpoint: str, payload_dict: dict, timeout: int = 30) -> dict:
    last_error = ""
    for api_ver in ["v1beta", "v1"]:
        url = f"https://generativelanguage.googleapis.com/{api_ver}/models/{EMBEDDING_MODEL}:{endpoint}?key={GEMINI_API_KEY}"
        payload = json.dumps(payload_dict).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode()
            if e.code == 400 and "API_KEY_INVALID" in body:
                raise RuntimeError(
                    "GEMINI_API_KEY no es valida. "
                    "Verifica que la key en .env sea correcta y no tenga espacios. "
                    "Genera una nueva en https://aistudio.google.com/apikey"
                )
            if e.code == 404:
                last_error = f"Model {EMBEDDING_MODEL} not found in {api_ver}"
                continue
            raise RuntimeError(f"Gemini API error {e.code}: {body}")
    raise RuntimeError(f"{last_error}. Verifica EMBEDDING_MODEL en .env o deja vacio para auto-detectar.")


async def get_embedding(text: str) -> list[float]:
    if not text or not text.strip():
        raise ValueError("No se puede generar embedding de un texto vacio.")
    data = _embed_request("embedContent", {
        "model": f"models/{EMBEDDING_MODEL}",
        "content": {"parts": [{"text": text}]},
        "outputDimensionality": EMBEDDING_DIMENSION
    })
    return data["embedding"]["values"]


async def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    texts = [t if t and t.strip() else " " for t in texts]
    results = []
    for i in range(0, len(texts), 100):
        batch = texts[i:i+100]
        requests_list = [
            {
                "model": f"models/{EMBEDDING_MODEL}",
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": EMBEDDING_DIMENSION
            }
            for t in batch
        ]
        data = _embed_request("batchEmbedContents", {"requests": requests_list}, timeout=60)
        for emb in data["embeddings"]:
            results.append(emb["values"])
    return results


def parse_json(raw: str) -> str:
    """Convert JSON to clean structured text for RAG indexing."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw

    lines: list[str] = []

    def _flatten(obj, prefix: str = ""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                key_path = f"{prefix}{k}" if not prefix else f"{prefix} > {k}"
                if isinstance(v, (dict, list)):
                    _flatten(v, key_path)
                else:
                    lines.append(f"{key_path}: {v}")
        elif isinstance(obj, list):
            if not obj:
                lines.append(f"{prefix}: (vacio)")
                return
            if all(isinstance(item, dict) for item in obj) and len(obj) > 1:
                all_keys = list(obj[0].keys())
                if all(set(item.keys()) == set(all_keys) for item in obj):
                    header_label = prefix or "Registros"
                    lines.append(f"{header_label} ({len(obj)} registros):")
                    lines.append(" | ".join(str(k) for k in all_keys))
                    for item in obj:
                        lines.append(" | ".join(str(item.get(k, "")) for k in all_keys))
                    lines.append("")
                    return
            for i, item in enumerate(obj):
                item_prefix = f"{prefix} [{i+1}]" if prefix else f"[{i+1}]"
                if isinstance(item, (dict, list)):
                    _flatten(item, item_prefix)
                else:
                    lines.append(f"{item_prefix}: {item}")
        else:
            label = prefix or "valor"
            lines.append(f"{label}: {obj}")

    _flatten(data)
    return "\n".join(lines)


def parse_markdown(text: str) -> str:
    """Convert Markdown to clean structured text preserving semantic meaning."""
    import re
    lines = text.split("\n")
    result = []
    in_code_block = False
    in_table = False

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code_block:
                in_code_block = False
                result.append("[fin codigo]")
            else:
                lang = stripped[3:].strip()
                result.append(f"[codigo{' ' + lang if lang else ''}]")
                in_code_block = True
            continue
        if in_code_block:
            result.append(line)
            continue

        if not stripped:
            if result and result[-1] != "":
                result.append("")
            continue

        m = re.match(r'^(#{1,6})\s+(.*)', stripped)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            prefix = {1: "SECCION", 2: "SUBSECCION", 3: "TEMA"}.get(level, "SUBTEMA")
            result.append(f"{prefix}: {title}")
            continue

        if re.match(r'^[\-\*_]{3,}\s*$', stripped):
            continue

        if "|" in stripped and re.match(r'^\|.*\|$', stripped):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if re.match(r'^[\s\-:|]+$', stripped):
                in_table = True
                continue
            if not in_table and result and "|" not in (result[-1] if result else ""):
                in_table = True
            result.append(" | ".join(cells))
            continue
        else:
            in_table = False

        stripped = re.sub(r'!\[([^\]]*)\]\([^)]*\)', r'[imagen: \1]', stripped)
        stripped = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'\1 (enlace: \2)', stripped)
        stripped = re.sub(r'\*\*\*(.+?)\*\*\*', r'\1', stripped)
        stripped = re.sub(r'\*\*(.+?)\*\*', r'\1', stripped)
        stripped = re.sub(r'\*(.+?)\*', r'\1', stripped)
        stripped = re.sub(r'___(.+?)___', r'\1', stripped)
        stripped = re.sub(r'__(.+?)__', r'\1', stripped)
        stripped = re.sub(r'_(.+?)_', r'\1', stripped)
        stripped = re.sub(r'`(.+?)`', r'\1', stripped)
        stripped = re.sub(r'~~(.+?)~~', r'\1', stripped)
        stripped = re.sub(r'^>\s*', '', stripped)
        stripped = re.sub(r'^[\-\*\+]\s+', '- ', stripped)
        stripped = re.sub(r'^\d+\.\s+', '- ', stripped)
        stripped = re.sub(r'^- \[x\]\s*', '- [completado] ', stripped, flags=re.IGNORECASE)
        stripped = re.sub(r'^- \[ \]\s*', '- [pendiente] ', stripped)

        result.append(stripped)

    return "\n".join(result).strip()


def extract_text_from_file(filename: str, content: bytes) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext == "json":
        raw = content.decode("utf-8", errors="ignore")
        return parse_json(raw)
    elif ext in ("md", "markdown"):
        raw = content.decode("utf-8", errors="ignore")
        return parse_markdown(raw)
    elif ext == "txt":
        return content.decode("utf-8", errors="ignore")
    elif ext == "pdf":
        import pdfplumber
        text_parts = []
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text_parts.append(t)
        return "\n".join(text_parts)
    elif ext in ("doc", "docx"):
        from docx import Document
        doc = Document(io.BytesIO(content))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    elif ext in ("ppt", "pptx"):
        from pptx import Presentation
        prs = Presentation(io.BytesIO(content))
        texts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    texts.append(shape.text)
        return "\n".join(texts)
    elif ext in ("xls", "xlsx"):
        from openpyxl import load_workbook
        wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        rows = []
        for ws in wb.worksheets:
            for row in ws.iter_rows(values_only=True):
                vals = [str(c) for c in row if c is not None]
                if vals:
                    rows.append(" | ".join(vals))
        return "\n".join(rows)
    elif ext == "csv":
        import csv
        reader = csv.reader(io.StringIO(content.decode("utf-8", errors="ignore")))
        return "\n".join(" | ".join(row) for row in reader)
    else:
        return content.decode("utf-8", errors="ignore")


# ===================================================================
#  PYDANTIC MODELS
# ===================================================================

class RAGQuery(BaseModel):
    question: str
    session_id: Optional[str] = None
    top_k: int = 5
    min_similarity: Optional[float] = None  # Override SIMILARITY_THRESHOLD per request
    content_max_length: Optional[int] = None  # Truncate chunk/QA content in response (useful for dashboards)

class RatingCreate(BaseModel):
    query_id: str
    rating: int
    feedback: Optional[str] = None

class InstructionCreate(BaseModel):
    title: str
    content: str
    category: str = "general"

class InstructionUpdate(BaseModel):
    title: Optional[str] = None
    content: Optional[str] = None
    category: Optional[str] = None
    is_active: Optional[bool] = None

class QAPairCreate(BaseModel):
    question: str
    answer: str
    category: str = "general"

class SessionUpsert(BaseModel):
    session_id: str
    title: Optional[str] = None
    first_message: Optional[str] = None

class StepsSave(BaseModel):
    session_id: str
    request_id: str
    steps: list[dict]


# ===================================================================
#  HEALTH
# ===================================================================

@app.get("/api/health")
async def health():
    try:
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return {
            "status": "ok",
            "db": "connected",
            "version": "10.0",
            "embedding_model": EMBEDDING_MODEL,
            "similarity_threshold": SIMILARITY_THRESHOLD
        }
    except Exception as e:
        return {"status": "error", "db": str(e)}


@app.get("/api/version")
async def version():
    return {
        "app": "RAG Totalplay API",
        "version": "10.0",
        "embedding_model": EMBEDDING_MODEL,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_dimension": EMBEDDING_DIMENSION
    }


# ===================================================================
#  DOCUMENTS
# ===================================================================

@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    content = await file.read()
    file_size = len(content)
    filename = file.filename or "unknown"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "txt"

    async with pool.acquire() as conn:
        doc_id = await conn.fetchval(
            """INSERT INTO rag_documents (filename, file_type, file_size, status)
               VALUES ($1, $2, $3, 'processing') RETURNING id""",
            filename, ext, file_size
        )

    asyncio.create_task(_process_document(str(doc_id), filename, content))
    return {"id": str(doc_id), "filename": filename, "status": "processing"}


async def _process_document(doc_id: str, filename: str, content: bytes):
    try:
        text = extract_text_from_file(filename, content)
        if not text.strip():
            raise ValueError("No se pudo extraer texto del archivo")

        chunks = chunk_text(text)
        embeddings = await get_embeddings_batch(chunks)

        async with pool.acquire() as conn:
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                emb_str = "[" + ",".join(str(x) for x in emb) + "]"
                await conn.execute(
                    """INSERT INTO rag_chunks (document_id, chunk_index, content, metadata, embedding)
                       VALUES ($1::uuid, $2, $3, $4, $5::vector)""",
                    doc_id, i, chunk,
                    json.dumps({"filename": filename, "chunk_index": i, "total_chunks": len(chunks)}),
                    emb_str
                )
            await conn.execute(
                """UPDATE rag_documents SET status='ready', total_chunks=$1, processed_at=NOW()
                   WHERE id=$2::uuid""",
                len(chunks), doc_id
            )
    except Exception as e:
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE rag_documents SET status='error', error_message=$1 WHERE id=$2::uuid",
                str(e)[:500], doc_id
            )


@app.get("/api/documents")
async def list_documents():
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT * FROM rag_documents ORDER BY uploaded_at DESC")
    return [dict(r) for r in rows]


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM rag_documents WHERE id=$1::uuid", doc_id)
    return {"deleted": True}


# ===================================================================
#  RAG QUERY — RETRIEVAL ONLY (no Gemini generation)
#  Returns structured context for n8n to build the final answer.
# ===================================================================

@app.post("/api/rag/query")
async def rag_query(body: RAGQuery):
    start = time.time()
    question = (body.question or "").strip()
    session_id = body.session_id or str(uuid.uuid4())
    threshold = body.min_similarity if body.min_similarity is not None else SIMILARITY_THRESHOLD

    if not question:
        return {
            "id": "",
            "session_id": session_id,
            "chunks": [],
            "qa_pairs": [],
            "instructions": [],
            "response_time_ms": 0
        }

    # 1. Generate embedding for the question
    q_embedding = await get_embedding(question)
    emb_str = "[" + ",".join(str(x) for x in q_embedding) + "]"

    async with pool.acquire() as conn:
        # 2. Semantic search on document chunks (with similarity threshold)
        chunk_rows = await conn.fetch(
            """SELECT c.id, c.content, c.metadata, c.chunk_index,
                      d.filename, d.id AS document_id,
                      1 - (c.embedding <=> $1::vector) AS similarity
               FROM rag_chunks c
               JOIN rag_documents d ON d.id = c.document_id
               WHERE d.status = 'ready'
                 AND 1 - (c.embedding <=> $1::vector) >= $3
               ORDER BY c.embedding <=> $1::vector
               LIMIT $2""",
            emb_str, body.top_k, threshold
        )

        # 3. Semantic search on QA pairs (with same threshold)
        qa_rows = await conn.fetch(
            """SELECT id, question, answer, category,
                      1 - (embedding <=> $1::vector) AS similarity
               FROM rag_qa_pairs
               WHERE is_active = true
                 AND embedding IS NOT NULL
                 AND 1 - (embedding <=> $1::vector) >= $3
               ORDER BY embedding <=> $1::vector
               LIMIT $2""",
            emb_str, 3, threshold
        )

        # 4. Active instructions (always included — these are behavioral rules)
        instruction_rows = await conn.fetch(
            "SELECT id, title, content, category FROM rag_instructions WHERE is_active = true ORDER BY created_at"
        )

    # 5. Build structured response
    max_len = body.content_max_length  # None = full content

    chunks = [
        {
            "id": str(r["id"]),
            "content": r["content"][:max_len] + "..." if max_len and len(r["content"]) > max_len else r["content"],
            "content_length": len(r["content"]),
            "filename": r["filename"],
            "document_id": str(r["document_id"]),
            "chunk_index": r["chunk_index"],
            "similarity": round(float(r["similarity"]), 4),
            "metadata": json.loads(r["metadata"]) if isinstance(r["metadata"], str) else r["metadata"]
        }
        for r in chunk_rows
    ]

    qa_pairs = [
        {
            "id": str(r["id"]),
            "question": r["question"][:max_len] + "..." if max_len and len(r["question"]) > max_len else r["question"],
            "answer": r["answer"][:max_len] + "..." if max_len and len(r["answer"]) > max_len else r["answer"],
            "category": r["category"],
            "similarity": round(float(r["similarity"]), 4)
        }
        for r in qa_rows
    ]

    instructions = [
        {
            "id": str(r["id"]),
            "title": r["title"],
            "content": r["content"][:max_len] + "..." if max_len and len(r["content"]) > max_len else r["content"],
            "category": r["category"]
        }
        for r in instruction_rows
    ]

    elapsed_ms = int((time.time() - start) * 1000)

    # 6. Log the retrieval (lightweight — no answer stored yet, n8n can update later)
    context_summary = json.dumps({
        "chunks_found": len(chunks),
        "qa_pairs_found": len(qa_pairs),
        "instructions_included": len(instructions),
        "threshold_used": threshold,
        "top_similarity": chunks[0]["similarity"] if chunks else None
    })

    async with pool.acquire() as conn:
        query_id = await conn.fetchval(
            """INSERT INTO rag_query_log (session_id, question, answer, context_chunks, model_used, response_time_ms)
               VALUES ($1, $2, $3, $4::jsonb, $5, $6) RETURNING id""",
            session_id, question, "[pending_from_n8n]", context_summary, "rag_retrieval", elapsed_ms
        )

    return {
        "id": str(query_id),
        "session_id": session_id,
        "chunks": chunks,
        "qa_pairs": qa_pairs,
        "instructions": instructions,
        "retrieval_meta": {
            "threshold_used": threshold,
            "chunks_found": len(chunks),
            "qa_pairs_found": len(qa_pairs),
            "instructions_included": len(instructions),
            "response_time_ms": elapsed_ms
        }
    }


# ===================================================================
#  RAG QUERY — N8N WRAPPER
#  Adapted to return structured context in n8n-friendly format.
# ===================================================================

@app.post("/api/rag/n8n")
async def rag_n8n_query(body: dict):
    question = (body.get("chatInput") or body.get("question", "")).strip()
    session_id = body.get("sessionId", str(uuid.uuid4()))
    top_k = body.get("top_k", 5)
    min_similarity = body.get("min_similarity", None)

    if not question:
        return {"output": "", "context": [], "requestId": ""}

    result = await rag_query(RAGQuery(
        question=question,
        session_id=session_id,
        top_k=top_k,
        min_similarity=min_similarity
    ))

    # Build a single context string that n8n can inject into the agent prompt
    context_parts = []

    if result["instructions"]:
        inst_text = "\n".join(f"- {i['title']}: {i['content']}" for i in result["instructions"])
        context_parts.append(f"[Instrucciones activas]\n{inst_text}")

    if result["qa_pairs"]:
        qa_text = "\n".join(
            f"P: {qa['question']}\nR: {qa['answer']}" for qa in result["qa_pairs"]
        )
        context_parts.append(f"[Respuestas entrenadas relevantes]\n{qa_text}")

    if result["chunks"]:
        chunks_text = "\n---\n".join(
            f"[{c['filename']}] (similitud: {c['similarity']})\n{c['content']}"
            for c in result["chunks"]
        )
        context_parts.append(f"[Contexto de documentos]\n{chunks_text}")

    context_string = "\n\n".join(context_parts) if context_parts else ""

    return {
        "output": context_string,
        "requestId": result["id"],
        "sessionId": session_id,
        "meta": result["retrieval_meta"]
    }


# ===================================================================
#  UPDATE QUERY LOG — Let n8n update the answer after generation
# ===================================================================

@app.put("/api/rag/query/{query_id}/answer")
async def update_query_answer(query_id: str, body: dict):
    """n8n calls this after generating the final answer to update the log."""
    answer = (body.get("answer") or "").strip()
    model_used = body.get("model_used", "n8n_agent")
    if not answer:
        raise HTTPException(400, "answer required")
    async with pool.acquire() as conn:
        await conn.execute(
            """UPDATE rag_query_log SET answer = $1, model_used = $2
               WHERE id = $3::uuid""",
            answer, model_used, query_id
        )
    return {"updated": True}


# ===================================================================
#  INTERACTION CAPTURE (ALL TOOLS)
# ===================================================================

@app.post("/api/interactions/capture")
async def capture_interaction(body: dict):
    """Save every agent interaction (any tool) to rag_query_log for review/rating."""
    question = (body.get("question") or "").strip()
    answer = (body.get("answer") or "").strip()
    if not question or not answer:
        return {"ok": False, "reason": "empty question or answer"}

    session_id = body.get("session_id", str(uuid.uuid4()))
    tool_used = body.get("tool_used", "direct")
    steps = body.get("steps", [])
    response_time_ms = body.get("response_time_ms", 0)

    context_json = json.dumps({
        "tool_used": tool_used,
        "steps": steps,
        "source": "n8n_agent"
    })

    async with pool.acquire() as conn:
        existing = await conn.fetchval(
            """SELECT id FROM rag_query_log
               WHERE session_id = $1 AND question = $2
                 AND created_at > NOW() - INTERVAL '5 seconds'""",
            session_id, question
        )
        if existing:
            return {"ok": True, "id": str(existing), "duplicate": True}

        query_id = await conn.fetchval(
            """INSERT INTO rag_query_log (session_id, question, answer, context_chunks, model_used, response_time_ms)
               VALUES ($1, $2, $3, $4::jsonb, $5, $6) RETURNING id""",
            session_id, question, answer, context_json, tool_used, response_time_ms
        )

    return {"ok": True, "id": str(query_id)}


# ===================================================================
#  SESSIONS (rc_sentinel_sessions)
# ===================================================================

@app.post("/api/sessions/upsert")
async def upsert_session(body: SessionUpsert):
    async with pool.acquire() as conn:
        existing = await conn.fetchrow(
            "SELECT session_id FROM rc_sentinel_sessions WHERE session_id = $1",
            body.session_id
        )
        if existing:
            await conn.execute(
                """UPDATE rc_sentinel_sessions
                   SET updated_at = NOW(),
                       message_count = message_count + 1
                   WHERE session_id = $1""",
                body.session_id
            )
        else:
            title = body.title or "Nueva conversacion"
            first_msg = body.first_message or ""
            await conn.execute(
                """INSERT INTO rc_sentinel_sessions (session_id, title, first_message, message_count)
                   VALUES ($1, $2, $3, 1)""",
                body.session_id, title[:255], first_msg[:500]
            )
    return {"ok": True}


@app.get("/api/sessions")
async def list_sessions(limit: int = 50):
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT * FROM rc_sentinel_sessions ORDER BY updated_at DESC LIMIT $1", limit
        )
    return [dict(r) for r in rows]


# ===================================================================
#  STEPS (rc_sentinel_steps)
# ===================================================================

@app.post("/api/steps/save")
async def save_steps(body: StepsSave):
    async with pool.acquire() as conn:
        for step in body.steps:
            await conn.execute(
                """INSERT INTO rc_sentinel_steps (session_id, request_id, step_type, tool_name, tool_input, tool_output)
                   VALUES ($1, $2, $3, $4, $5, $6)""",
                body.session_id,
                body.request_id,
                step.get("step_type", "tool_call"),
                step.get("tool", "desconocido")[:100],
                step.get("input", "")[:5000],
                step.get("output", "")[:5000]
            )
    return {"ok": True, "saved": len(body.steps)}


@app.get("/api/steps")
async def list_steps(request_id: Optional[str] = None, session_id: Optional[str] = None, limit: int = 100):
    async with pool.acquire() as conn:
        if request_id:
            rows = await conn.fetch(
                "SELECT * FROM rc_sentinel_steps WHERE request_id = $1 ORDER BY id", request_id
            )
        elif session_id:
            rows = await conn.fetch(
                "SELECT * FROM rc_sentinel_steps WHERE session_id = $1 ORDER BY id DESC LIMIT $2",
                session_id, limit
            )
        else:
            rows = await conn.fetch(
                "SELECT * FROM rc_sentinel_steps ORDER BY id DESC LIMIT $1", limit
            )
    return [dict(r) for r in rows]


# ===================================================================
#  RATINGS
# ===================================================================

@app.post("/api/ratings")
async def create_rating(body: RatingCreate):
    async with pool.acquire() as conn:
        rid = await conn.fetchval(
            """INSERT INTO rag_ratings (query_id, rating, feedback)
               VALUES ($1::uuid, $2, $3) RETURNING id""",
            body.query_id, body.rating, body.feedback
        )
    return {"id": str(rid)}


@app.get("/api/ratings")
async def list_ratings(limit: int = 50, offset: int = 0):
    async with pool.acquire() as conn:
        count = await conn.fetchval("SELECT COUNT(*) FROM rag_ratings")
        rows = await conn.fetch(
            """SELECT r.*, q.question, q.answer, q.model_used
               FROM rag_ratings r
               JOIN rag_query_log q ON q.id = r.query_id
               ORDER BY r.created_at DESC LIMIT $1 OFFSET $2""", limit, offset
        )
    return {"items": [dict(r) for r in rows], "total": count}


@app.put("/api/ratings/{rating_id}")
async def update_rating(rating_id: str, body: dict):
    rating = body.get("rating")
    feedback = body.get("feedback", "")
    if rating is None:
        raise HTTPException(400, "rating required")
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE rag_ratings SET rating=$1, feedback=$2 WHERE id=$3::uuid",
            int(rating), feedback, rating_id
        )
    return {"updated": True}


# ===================================================================
#  INSTRUCTIONS
# ===================================================================

@app.post("/api/instructions")
async def create_instruction(body: InstructionCreate):
    async with pool.acquire() as conn:
        iid = await conn.fetchval(
            """INSERT INTO rag_instructions (title, content, category)
               VALUES ($1, $2, $3) RETURNING id""",
            body.title, body.content, body.category
        )
    return {"id": str(iid)}


@app.get("/api/instructions")
async def list_instructions(limit: int = 50, offset: int = 0):
    async with pool.acquire() as conn:
        count = await conn.fetchval("SELECT COUNT(*) FROM rag_instructions")
        rows = await conn.fetch(
            "SELECT * FROM rag_instructions ORDER BY created_at DESC LIMIT $1 OFFSET $2",
            limit, offset
        )
    return {"items": [dict(r) for r in rows], "total": count}


@app.put("/api/instructions/{inst_id}")
async def update_instruction(inst_id: str, body: InstructionUpdate):
    sets, vals, idx = [], [], 1
    for field in ["title", "content", "category", "is_active"]:
        v = getattr(body, field, None)
        if v is not None:
            sets.append(f"{field}=${idx}")
            vals.append(v)
            idx += 1
    if not sets:
        raise HTTPException(400, "No fields to update")
    sets.append(f"updated_at=NOW()")
    vals.append(inst_id)
    async with pool.acquire() as conn:
        await conn.execute(
            f"UPDATE rag_instructions SET {','.join(sets)} WHERE id=${idx}::uuid", *vals
        )
    return {"updated": True}


@app.delete("/api/instructions/{inst_id}")
async def delete_instruction(inst_id: str):
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM rag_instructions WHERE id=$1::uuid", inst_id)
    return {"deleted": True}


# ===================================================================
#  QA PAIRS
# ===================================================================

@app.post("/api/qa-pairs")
async def create_qa_pair(body: QAPairCreate):
    emb = await get_embedding(body.question + " " + body.answer)
    emb_str = "[" + ",".join(str(x) for x in emb) + "]"
    async with pool.acquire() as conn:
        qid = await conn.fetchval(
            """INSERT INTO rag_qa_pairs (question, answer, category, embedding)
               VALUES ($1, $2, $3, $4::vector) RETURNING id""",
            body.question, body.answer, body.category, emb_str
        )
    return {"id": str(qid)}


@app.get("/api/qa-pairs")
async def list_qa_pairs():
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id, question, answer, category, is_active, created_at FROM rag_qa_pairs ORDER BY created_at DESC"
        )
    return [dict(r) for r in rows]


@app.put("/api/qa-pairs/{qa_id}")
async def update_qa_pair(qa_id: str, body: dict):
    question = (body.get("question") or "").strip()
    answer = (body.get("answer") or "").strip()
    category = (body.get("category") or "").strip()
    if not question or not answer:
        raise HTTPException(400, "question and answer required")
    emb = await get_embedding(question + " " + answer)
    emb_str = "[" + ",".join(str(x) for x in emb) + "]"
    async with pool.acquire() as conn:
        await conn.execute(
            """UPDATE rag_qa_pairs SET question=$1, answer=$2, category=$3,
                      embedding=$4::vector, updated_at=NOW()
               WHERE id=$5::uuid""",
            question, answer, category, emb_str, qa_id
        )
    return {"updated": True}


@app.delete("/api/qa-pairs/{qa_id}")
async def delete_qa_pair(qa_id: str):
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM rag_qa_pairs WHERE id=$1::uuid", qa_id)
    return {"deleted": True}


# ===================================================================
#  STATS & TABLES
# ===================================================================

@app.get("/api/stats")
async def get_stats():
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM rag_stats")
    return dict(row)


@app.get("/api/tables")
async def list_tables():
    async with pool.acquire() as conn:
        result = []
        for tname in ALL_RAG_TABLES:
            try:
                count = await conn.fetchval(f'SELECT COUNT(*) FROM "{tname}"')
                cols = await conn.fetch(
                    """SELECT column_name, data_type FROM information_schema.columns
                       WHERE table_name = $1 ORDER BY ordinal_position""", tname
                )
                result.append({
                    "table_name": tname,
                    "row_count": count,
                    "columns": [{"name": c["column_name"], "type": c["data_type"]} for c in cols]
                })
            except Exception:
                pass
    return result


@app.get("/api/tables/{table_name}/data")
async def get_table_data(table_name: str, limit: int = 50, offset: int = 0):
    if table_name not in ALL_RAG_TABLES:
        raise HTTPException(403, "Tabla no permitida")
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f'SELECT * FROM "{table_name}" ORDER BY 1 DESC LIMIT $1 OFFSET $2',
            limit, offset
        )
    return [dict(r) for r in rows]


@app.get("/api/query-log")
async def list_query_log(
    limit: int = 100,
    offset: int = 0,
    tool: Optional[str] = None,
    search: Optional[str] = None,
):
    async with pool.acquire() as conn:
        where_parts = []
        params = []
        idx = 1

        if tool:
            where_parts.append(f"ql.model_used = ${idx}")
            params.append(tool)
            idx += 1
        if search:
            where_parts.append(f"(ql.question ILIKE ${idx} OR ql.answer ILIKE ${idx})")
            params.append(f"%{search}%")
            idx += 1

        where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""

        count = await conn.fetchval(
            f"SELECT COUNT(*) FROM rag_query_log ql {where_sql}", *params
        )

        params.append(limit)
        params.append(offset)
        rows = await conn.fetch(
            f"""SELECT ql.*, r.rating, r.feedback
                FROM rag_query_log ql
                LEFT JOIN rag_ratings r ON r.query_id = ql.id
                {where_sql}
                ORDER BY ql.created_at DESC LIMIT ${idx} OFFSET ${idx+1}""",
            *params
        )
    return {"items": [dict(r) for r in rows], "total": count}
