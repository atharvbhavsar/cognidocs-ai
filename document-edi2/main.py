"""
main.py — CogniDocs AI Learning OS
------------------------------------
Enterprise-grade multimodal document intelligence backend.
  - PyMuPDF + pdfplumber + pytesseract  → Multimodal OCR
  - sentence-transformers               → Local Embeddings
  - ChromaDB                            → Vector Database
  - Cohere command-r                    → LLM
"""

import logging
import os
os.environ["HF_HUB_DISABLE_HTTP2"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, HTTPException, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn
import io
from gtts import gTTS

# Our modules
from ingestion.ocr_parser import parse_pdf, parse_image_file
from ingestion.chunker import chunk_pages
from ingestion.embedder import Embedder
from ingestion.image_embedder import ImageEmbedder
from ingestion.chroma_store import ChromaStore
from generation.cohere_llm import CohereLLM
from generation.vision_analyzer import analyze_image as analyze_image_smart, is_vision_available
from generation.video_script_generator import generate_video_script

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ─── Directories ──────────────────────────────────────────────────────────────
UPLOAD_DIR       = os.getenv("UPLOAD_DIR", "./data/uploads")
PAGE_IMAGE_DIR   = os.getenv("PAGE_IMAGE_DIR", "./data/page_images")
EMBED_IMAGE_DIR  = os.getenv("EMBED_IMAGE_DIR", "./data/embedded_images")
STATIC_DIR       = os.getenv("STATIC_DIR", "./frontend")

for d in [UPLOAD_DIR, PAGE_IMAGE_DIR, EMBED_IMAGE_DIR]:
    Path(d).mkdir(parents=True, exist_ok=True)

# ─── Singletons ───────────────────────────────────────────────────────────────
embedder = Embedder()
image_embedder = ImageEmbedder()   # lazy – loads CLIP only on first upload
store    = ChromaStore()
llm      = CohereLLM()

import chat_db

_conversation_state: dict = {}
_UPLOAD_STATUS: dict = {}  # module-level shared status for background ingestion threads

import threading

def _run_ingestion(doc_id: str, save_path: str, filename: str, ext: str, user_id: str):
    """Full OCR → Chunk → Embed → Store pipeline running in a background thread."""
    global _UPLOAD_STATUS
    try:
        logger.info(f"[INGEST] Starting: {filename} doc_id={doc_id}")
        _UPLOAD_STATUS[doc_id] = {"status": "processing", "progress_percent": 5}

        # Step 1: OCR / extraction
        if ext == "pdf":
            pages = parse_pdf(save_path, doc_id=doc_id)
        else:
            pages = parse_image_file(save_path, doc_id=doc_id)

        total_pages = len(pages)
        logger.info(f"[INGEST] OCR done: {total_pages} pages extracted")
        _UPLOAD_STATUS[doc_id]["progress_percent"] = 30

        # Step 2: Chunk
        chunks = chunk_pages(pages, doc_id=doc_id, user_id=user_id)
        logger.info(f"[INGEST] Chunking done: {len(chunks)} chunks")
        _UPLOAD_STATUS[doc_id]["progress_percent"] = 55

        if not chunks:
            _UPLOAD_STATUS[doc_id] = {"status": "failed", "progress_percent": 100, "error": "No content extracted from document"}
            logger.error(f"[INGEST] FAILED: 0 chunks from {filename}")
            return

        # Step 3: Embed
        text_chunks  = [c for c in chunks if c.get("chunk_type") not in ["page_image", "embedded_image"]]
        image_chunks = [c for c in chunks if c.get("chunk_type") in ["page_image", "embedded_image"]]

        logger.info(f"[INGEST] Embedding {len(text_chunks)} text + {len(image_chunks)} image chunks")

        if text_chunks:
            texts = [c["text"] for c in text_chunks]
            embeddings = embedder.embed_batch(texts)
            for chunk, emb in zip(text_chunks, embeddings):
                chunk["embedding"] = emb

        _UPLOAD_STATUS[doc_id]["progress_percent"] = 80

        if image_chunks:
            for chunk in image_chunks:
                img_filename = chunk.get("image_path", "")
                if chunk.get("chunk_type") == "page_image":
                    abs_path = os.path.join(PAGE_IMAGE_DIR, img_filename)
                else:
                    abs_path = os.path.join(EMBED_IMAGE_DIR, img_filename)
                if os.path.exists(abs_path):
                    try:
                        chunk["embedding"] = image_embedder.embed_image(abs_path)
                    except Exception as img_err:
                        logger.warning(f"[INGEST] Image embed failed: {img_err}")

        # Step 4: Store in ChromaDB
        _UPLOAD_STATUS[doc_id]["progress_percent"] = 90
        store.add_chunks(text_chunks)
        store.add_image_chunks(image_chunks)
        store.update_document_stats(doc_id, total_pages, len(chunks))

        _UPLOAD_STATUS[doc_id] = {
            "status": "completed",
            "progress_percent": 100,
            "pages": total_pages,
            "chunks": len(chunks),
        }
        logger.info(f"[INGEST] COMPLETE: {filename} | pages={total_pages} text_chunks={len(text_chunks)} image_chunks={len(image_chunks)}")

    except Exception as e:
        logger.exception(f"[INGEST] FATAL ERROR for {filename}: {e}")
        _UPLOAD_STATUS[doc_id] = {"status": "failed", "progress_percent": 100, "error": str(e)}

# ─── FastAPI ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="CogniDocs — AI Learning OS",
    description="Multimodal enterprise-grade document assistant",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static file mounts
app.mount("/static",        StaticFiles(directory=STATIC_DIR),       name="static")
app.mount("/page-images",   StaticFiles(directory=PAGE_IMAGE_DIR),   name="page_images")
app.mount("/embed-images",  StaticFiles(directory=EMBED_IMAGE_DIR),  name="embed_images")


# ─── Pydantic Models ──────────────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str
    user_id: str = "default_user"
    doc_ids: Optional[List[str]] = None
    session_id: Optional[str] = None
    filter_type: Optional[str] = None  # "text"|"table"|"image"|None=all
    response_mode: Optional[str] = "technical"  # beginner|technical|research|interview|exam

class CompareRequest(BaseModel):
    question: str
    doc_ids: List[str]
    user_id: str = "default_user"

class SummarizeRequest(BaseModel):
    doc_id: str
    user_id: str = "default_user"

class RegionRequest(BaseModel):
    doc_id: str
    page_number: int
    bbox: List[float]  # [x0, y0, x1, y1]
    question: str
    user_id: str = "default_user"


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def _is_followup_query(question: str) -> bool:
    q = (question or "").strip().lower()
    followups = {
        "explain more", "go deeper", "elaborate", "what about this", "why",
        "how", "show me where", "continue", "next", "details",
    }
    return q in followups or len(q.split()) <= 3


def _expand_query_variants(question: str, state: Optional[Dict] = None) -> List[str]:
    """Multi-query expansion for higher recall without extra LLM latency."""
    q = (question or "").strip()
    if not q:
        return []

    variants = [q]
    ql = q.lower()

    if "architecture" in ql:
        variants.extend(["system architecture", "architecture flow", "technical structure diagram"])
    if "method" in ql or "methodology" in ql:
        variants.extend(["methodology flowchart", "method steps", "approach section"])
    if "figure" in ql or "fig" in ql or "diagram" in ql:
        variants.extend(["technical diagram", "figure explanation", "visual flow"])
    if "table" in ql:
        variants.extend(["tabular data", "comparison table", "data table summary"])

    if state:
        lp = state.get("last_page")
        lf = state.get("last_figure")
        lt = state.get("last_topic")
        if lp:
            variants.append(f"{q} page {lp}")
        if lf:
            variants.append(f"{q} {lf}")
        if lt and _is_followup_query(q):
            variants.append(f"{lt} {q}")

    # Preserve order while deduplicating
    seen = set()
    uniq = []
    for item in variants:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            uniq.append(item)
    return uniq[:5]


def _chunk_key(c: Dict) -> str:
    import hashlib
    text_hash = hashlib.md5(c.get('text', '').encode('utf-8', errors='ignore')).hexdigest()
    return f"{c.get('doc_id','')}_{text_hash}"


def _rrf_fuse(result_sets: List[List[Dict]], max_items: int = 20, k: int = 60) -> List[Dict]:
    """Reciprocal rank fusion across multiple retrieval passes."""
    fused = {}
    for rs in result_sets:
        for rank, chunk in enumerate(rs, start=1):
            key = _chunk_key(chunk)
            if key not in fused:
                fused[key] = dict(chunk)
                fused[key]["rrf_score"] = 0.0
            fused[key]["rrf_score"] += 1.0 / (k + rank)
            # Keep the stronger semantic score for display confidence.
            if chunk.get("score", 0.0) > fused[key].get("score", 0.0):
                fused[key]["score"] = chunk.get("score", 0.0)

    merged = list(fused.values())
    merged.sort(key=lambda x: (x.get("rrf_score", 0.0), x.get("score", 0.0)), reverse=True)
    return merged[:max_items]


def _confidence_from_signals(candidates: List[Dict], reranked: List[Dict], grounding_score: float) -> Dict:
    top_scores = [float(c.get("score", 0.0)) for c in (candidates or [])[:3]]
    avg_retrieval = sum(top_scores) / max(1, len(top_scores))

    rr_scores = [float(c.get("rerank_score", 0.0)) for c in (reranked or []) if c.get("rerank_score") is not None]
    avg_rerank = sum(rr_scores) / max(1, len(rr_scores)) if rr_scores else avg_retrieval

    final_conf = _clamp((0.5 * avg_retrieval) + (0.3 * avg_rerank) + (0.2 * grounding_score), 0.0, 1.0)
    if final_conf >= 0.75:
        quality = "high"
    elif final_conf >= 0.45:
        quality = "medium"
    else:
        quality = "low"

    return {
        "final_confidence": round(final_conf, 3),
        "retrieval_confidence": round(avg_retrieval, 3),
        "source_quality": quality,
    }


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_landing():
    p = Path("frontend/landing.html")
    if p.exists():
        return FileResponse(str(p))
    return HTMLResponse("<h1>EDI2 Landing Page Missing</h1>")

@app.get("/app", response_class=HTMLResponse)
async def serve_app():
    p = Path("frontend/index.html")
    if p.exists():
        return FileResponse(str(p))
    return HTMLResponse("<h1>EDI2 Backend Running</h1>")

@app.get("/login", response_class=HTMLResponse)
async def serve_login():
    p = Path("frontend/login.html")
    if p.exists():
        return FileResponse(str(p))
    return HTMLResponse("<h1>Login page missing</h1>")


# ─── User Sync Endpoint (Firebase → PostgreSQL) ───────────────────────────────
import asyncio

class UserSyncRequest(BaseModel):
    uid:   str
    email: str
    name:  Optional[str] = None
    photo: Optional[str] = None

def _sync_user_to_postgres(uid: str, email: str, name: str, photo: str):
    """Write/update user record in PostgreSQL. Runs in a thread."""
    db_url = os.getenv("DATABASE_URL", "")
    if not db_url:
        logger.warning("[USER_SYNC] DATABASE_URL not set — skipping PostgreSQL sync")
        return
    try:
        import psycopg2
        conn = psycopg2.connect(db_url)
        cur  = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS cognidocs_users (
                uid        TEXT PRIMARY KEY,
                email      TEXT NOT NULL,
                name       TEXT,
                photo_url  TEXT,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                last_login TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        cur.execute("""
            INSERT INTO cognidocs_users (uid, email, name, photo_url)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (uid) DO UPDATE
              SET email      = EXCLUDED.email,
                  name       = EXCLUDED.name,
                  photo_url  = EXCLUDED.photo_url,
                  last_login = NOW();
        """, (uid, email, name or "", photo or ""))
        conn.commit()
        cur.close()
        conn.close()
        logger.info(f"[USER_SYNC] Synced user {email} to PostgreSQL")
    except Exception as e:
        logger.error(f"[USER_SYNC] PostgreSQL error: {e}")

@app.post("/api/users/sync")
async def sync_user(req: UserSyncRequest):
    """Called by frontend after Firebase auth to persist user in PostgreSQL."""
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, _sync_user_to_postgres, req.uid, req.email, req.name, req.photo)
    return {"status": "ok", "uid": req.uid}


@app.get("/health")
async def health():
    stats = store.get_stats()
    return {
        "status": "ok",
        "total_documents": stats["total_documents"],
        "total_chunks":    stats["total_chunks"],
        "llm":             "cohere/command-r-plus-08-2024",
        "embeddings":      "all-MiniLM-L6-v2 (local)",
        "vector_db":       "ChromaDB (local)",
    }


@app.get("/document/{doc_id}/page/{page_num}")
def serve_document_page(doc_id: str, page_num: int, user_id: str = "default_user"):
    """Serve a rendered page image for the PDF viewer.
    
    Looks for pre-rendered PNG in PAGE_IMAGE_DIR first.
    Falls back to live PyMuPDF rendering if not found.
    """
    # Try pre-rendered image first (named by OCR pipeline)
    padded = str(page_num).zfill(4)
    for candidate in [
        f"{doc_id}_page_{padded}.png",
        f"{doc_id}_page_{page_num}.png",
        f"{doc_id}_p{page_num}.png",
    ]:
        path = Path(PAGE_IMAGE_DIR) / candidate
        if path.exists():
            return FileResponse(str(path), media_type="image/png")

    # Fallback: find the uploaded file and render live with PyMuPDF
    upload_candidates = list(Path(UPLOAD_DIR).glob(f"{doc_id}_*"))
    if upload_candidates:
        source_file = str(upload_candidates[0])
        ext = source_file.rsplit(".", 1)[-1].lower()
        if ext == "pdf":
            try:
                import fitz
                import io
                with fitz.open(source_file) as doc:
                    if page_num < 1 or page_num > len(doc):
                        raise HTTPException(404, f"Page {page_num} not found (doc has {len(doc)} pages)")
                    page = doc[page_num - 1]
                    mat = fitz.Matrix(1.8, 1.8)   # 1.8x zoom for crisp render
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    # Save to page_images for next time
                    out_path = Path(PAGE_IMAGE_DIR) / f"{doc_id}_page_{padded}.png"
                    pix.save(str(out_path))
                    return FileResponse(str(out_path), media_type="image/png")
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Failed to render page {page_num} for {doc_id}: {e}")
                raise HTTPException(500, f"Page render failed: {e}")
        else:
            # For image files, return the file itself
            return FileResponse(source_file, media_type=f"image/{ext}")

    raise HTTPException(404, f"Document {doc_id} not found or not yet processed.")


@app.post("/upload")
def upload_document(
    file: UploadFile = File(...),
    user_id: str = Form(default="default_user"),
):
    """Upload and process a PDF or image through the full multimodal pipeline."""
    filename = file.filename or "document"
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext not in {"pdf", "png", "jpg", "jpeg", "tiff", "tif"}:
        raise HTTPException(400, f"Unsupported file type: .{ext}")

    doc_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{doc_id}_{filename}")
    with open(save_path, "wb") as f:
        f.write(file.file.read())
    logger.info(f"File saved: {save_path}")

    try:
        import fitz
        if ext == "pdf":
            with fitz.open(save_path) as doc:
                total_pages = doc.page_count
        else:
            total_pages = 1

        file_size = os.path.getsize(save_path)

        # Register document immediately so it appears in sidebar
        store.add_document(
            doc_id=doc_id,
            name=filename,
            user_id=user_id,
            file_type=ext,
            file_size=file_size,
            page_count=total_pages,
        )

        # Mark as queued in module-level shared status dict
        _UPLOAD_STATUS[doc_id] = {"status": "processing", "progress_percent": 5}

        # Launch background ingestion thread
        t = threading.Thread(
            target=_run_ingestion,
            args=(doc_id, save_path, filename, ext, user_id),
            daemon=True,
        )
        t.start()
        logger.info(f"Background ingestion thread started: {filename} doc_id={doc_id}")

        return {
            "success": True,
            "status": "processing",
            "message": "Document queued for background processing.",
            "doc_id": doc_id,
            "task_group_id": doc_id,
            "total_pages": total_pages,
        }

    except Exception as e:
        logger.exception("Upload failed")
        raise HTTPException(500, str(e))

@app.get("/upload/status/{doc_id}")
def check_upload_status(doc_id: str):
    """Check the progress of a background ingestion thread."""
    info = _UPLOAD_STATUS.get(doc_id)
    if not info:
        return {"status": "completed", "progress_percent": 100}
    return info


@app.get("/debug/chunks")
def debug_chunks(user_id: str = "default_user"):
    """Debug endpoint: show how many chunks are stored per document."""
    docs = store.get_all_documents(user_id)
    result = []
    for d in docs:
        doc_id = d.get("document_id", "")
        try:
            count = store.chunks_col.get(
                where={"doc_id": doc_id}, include=[]
            )
            result.append({"name": d.get("name"), "doc_id": doc_id, "chunk_count": len(count.get("ids", []))})
        except Exception as e:
            result.append({"name": d.get("name"), "doc_id": doc_id, "error": str(e)})
    return {"documents": result}

@app.post("/upload-async")
def upload_document_async(
    file: UploadFile = File(...),
    user_id: str = Form(default="default_user"),
):
    """Queue ingestion into Redis/Celery so large PDFs process in parallel workers."""
    filename = file.filename or "document"
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext not in {"pdf", "png", "jpg", "jpeg", "tiff", "tif"}:
        raise HTTPException(400, f"Unsupported file type: .{ext}")

    doc_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{doc_id}_{filename}")
    with open(save_path, "wb") as f:
        f.write(file.file.read())

    total_pages = 1
    if ext == "pdf":
        try:
            import fitz
            with fitz.open(save_path) as doc:
                total_pages = len(doc)
        except Exception as e:
            logger.warning(f"Failed to count pages for async upload: {e}")

    try:
        from workers.tasks import enqueue_ingestion_pipeline

        task = enqueue_ingestion_pipeline.delay(
            doc_id=doc_id,
            total_pages=total_pages,
            user_id=user_id,
        )

        return {
            "success": True,
            "doc_id": doc_id,
            "filename": filename,
            "queued": True,
            "task_id": task.id,
            "estimated_pages": total_pages,
            "message": "Ingestion queued in parallel workers.",
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to queue async pipeline: {e}")


@app.get("/pipeline/status/{task_id}")
async def get_pipeline_status(task_id: str):
    """Get Celery async pipeline status."""
    try:
        from celery.result import AsyncResult
        from workers.celery_app import celery_app

        result = AsyncResult(task_id, app=celery_app)
        return {
            "task_id": task_id,
            "state": result.state,
            "ready": result.ready(),
            "result": result.result if result.ready() else None,
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to get task status: {e}")


@app.get("/documents")
async def get_documents(user_id: str = "default_user"):
    docs = store.get_all_documents(user_id)
    return {"documents": docs}


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, user_id: str = "default_user"):
    store.delete_document(doc_id, user_id)
    return {"success": True}


@app.post("/ask")
async def ask_question(body: QuestionRequest):
    """Enterprise multimodal ask pipeline with memory, rerank, and self-validation."""
    if not body.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    # ── Guard: block queries on docs still processing ──────────────────────────
    if body.doc_ids:
        still_processing = []
        for did in body.doc_ids:
            status = _UPLOAD_STATUS.get(did, {})
            if status.get("status") == "processing":
                still_processing.append(did)
        if still_processing:
            return {
                "answer": "⏳ One or more selected documents are still being processed. Please wait for ingestion to complete (watch the progress bar), then try again.",
                "sources": [],
                "confidence": 0,
                "status": "processing",
            }

    try:
        user_state = _conversation_state.get(body.user_id, {})
        retrieval_query = body.question.strip()

        if _is_followup_query(retrieval_query) and user_state.get("last_topic"):
            retrieval_query = f"{user_state.get('last_topic')} {retrieval_query}"

        query_variants = _expand_query_variants(retrieval_query, user_state)
        # Limit to 1 variant for latency — only use more for very short queries
        if len(retrieval_query.split()) >= 4:
            query_variants = query_variants[:1]

        q_lower = retrieval_query.lower()

        page_match = re.search(r'(?:page|p\.?|pg\.?)\s*(\d+)', q_lower)
        requested_page = int(page_match.group(1)) if page_match else None

        from ingestion.image_captioner import detect_figure_label
        requested_figure = detect_figure_label(q_lower)

        visual_keywords = {
            "image", "diagram", "figure", "flowchart", "picture", "schematic", "chart",
            "graph", "illustration", "visual", "architecture", "show", "fig",
            "er diagram", "uml", "dfd", "network",
        }
        explain_keywords = {
            "explain", "describe", "detail", "walk", "how", "breakdown", "analyze", "analyse",
        }
        wants_visuals  = any(k in q_lower for k in visual_keywords) or bool(requested_figure)
        wants_explain  = any(k in q_lower for k in explain_keywords)
        wants_tables   = ("table" in q_lower or "comparison" in q_lower or
                          "column" in q_lower or "row" in q_lower or "list" in q_lower)

        exact_images = []
        if requested_figure:
            exact_images = store.get_image_by_figure_label(
                figure_label=requested_figure,
                user_id=body.user_id,
                doc_ids=body.doc_ids,
            )

        # ── 1. Text & Table Retrieval (Pillar 3: Scope active educational chapters) ───────────────────
        text_result_sets = []
        chunk_types = ["text"]
        if wants_tables or body.filter_type == "table":
            chunk_types.append("table")

        for qv in query_variants:
            qv_vec = embedder.embed(qv)
            text_rs = store.hybrid_search(
                query_embedding=qv_vec,
                query_text=qv,
                user_id=body.user_id,
                doc_ids=body.doc_ids,
                chunk_types=chunk_types,
                n_results=8,
            )
            text_result_sets.append(text_rs)

        fused_text = _rrf_fuse(text_result_sets, max_items=15)
        if fused_text:
            reranked_text = llm.rerank_chunks(retrieval_query, fused_text, top_k=4)
        else:
            reranked_text = []

        text_chunks = [c for c in reranked_text if c.get("chunk_type") in ("text", "table")]

        # Extract active sections to target search (Pillar 3 & 4: Hierarchical & Graph Scope)
        active_sections = [c.get("section_title") for c in text_chunks if c.get("section_title")]

        # ── 2. Concept-Level Multimodal Visual Retrieval ───────────────────
        image_result_sets = []
        if wants_visuals:
            # Query Expansion Dictionary (Pillar 5)
            EXPANSIONS = {
                "one-to-many": ["1:n", "cardinality", "relationship", "crow's foot", "er diagram", "one to many"],
                "many-to-many": ["m:n", "cardinality", "relationship", "crow's foot", "er diagram", "many to many"],
                "one-to-one": ["1:1", "cardinality", "relationship", "crow's foot", "er diagram", "one to one"],
                "uml": ["class diagram", "sequence diagram", "use case", "activity", "diagram"],
                "er diagram": ["entity relationship", "cardinality", "attributes", "primary key", "foreign key", "erd"],
                "architecture": ["system design", "layers", "components", "modules", "flowchart", "two-tier", "three-tier", "tier"],
                "two-tier": ["2-tier", "client-server", "database tier", "client tier", "architecture"],
                "three-tier": ["3-tier", "application tier", "presentation tier", "database tier", "architecture"]
            }

            for qv in query_variants:
                # Search 1: CLIP visual layout matching
                clip_vec = image_embedder.embed_text(qv)
                img_rs = store.search_images(
                    query_clip_embedding=clip_vec,
                    user_id=body.user_id,
                    doc_ids=body.doc_ids,
                    n_results=8,
                )

                # Search 2: In-Memory Concept-Aware Keyword & Synonym Match (Pillar 2 & 5)
                STOP_WORDS = {"and", "the", "are", "for", "with", "this", "that", "from", "page", "show", "image", "diagram", "figure", "illustration"}
                text_terms = [t for t in qv.lower().split() if len(t) > 2 and t not in STOP_WORDS]
                
                # Expand search terms
                expanded_terms = list(text_terms)
                for term in text_terms:
                    for key, vals in EXPANSIONS.items():
                        if key in term or term in key:
                            expanded_terms.extend(vals)
                expanded_terms = list(set(expanded_terms))

                keyword_images = []
                if expanded_terms:
                    conditions = [{"user_id": body.user_id}]
                    if body.doc_ids:
                        if len(body.doc_ids) == 1:
                            conditions.append({"doc_id": body.doc_ids[0]})
                        else:
                            conditions.append({"doc_id": {"$in": body.doc_ids}})
                    where_filter = {"$and": conditions} if len(conditions) > 1 else conditions[0]
                    
                    try:
                        all_imgs = store.image_chunks_col.get(where=where_filter, include=["documents", "metadatas"])
                        if all_imgs and all_imgs.get("documents"):
                            for doc_text, meta in zip(all_imgs["documents"], all_imgs["metadatas"]):
                                combined = (
                                    doc_text + " " + 
                                    (meta.get("caption") or "") + " " + 
                                    (meta.get("diagram_type") or "") + " " + 
                                    (meta.get("figure_label") or "") + " " +
                                    (meta.get("gemini_caption") or "")
                                ).lower()
                                hits = sum(1 for term in expanded_terms if term in combined)
                                if hits > 0:
                                    ctype = meta.get("chunk_type", "embedded_image")
                                    
                                    # Pillar 6: Concept-Aware Score Fusion
                                    if ctype == "embedded_image":
                                        base_score = 0.50
                                    else:
                                        base_score = 0.45 # Restored baseline so vector graphics (page renders) aren't buried
                                        
                                    score = base_score + (hits * 0.12)
                                    
                                    # Pillar 3 & 4: Hierarchical & Graph Pruning Score Boost
                                    img_sec = meta.get("section_title")
                                    if img_sec:
                                        sec_norm = img_sec.lower().strip()
                                        if any(sec_norm in a_sec.lower() or a_sec.lower() in sec_norm for a_sec in active_sections if a_sec):
                                            score += 0.35 # Massive boost for graph alignment
                                            
                                    score = min(1.0, score)
                                    keyword_images.append({
                                        "text": doc_text,
                                        "doc_id": meta.get("doc_id"),
                                        "user_id": meta.get("user_id"),
                                        "page_number": meta.get("page_number", 1),
                                        "chunk_type": ctype,
                                        "image_path": meta.get("image_path") or None,
                                        "caption": meta.get("caption") or None,
                                        "figure_label": meta.get("figure_label") or None,
                                        "gemini_caption": meta.get("gemini_caption") or None,
                                        "bbox": meta.get("bbox") or None,
                                        "score": score,
                                    })
                    except Exception as e:
                        logger.error(f"In-memory image concept search failed: {e}")

                # Combine CLIP visual score and Caption semantic score
                combined_img = {}
                for img in img_rs:
                    path = img.get("image_path")
                    if path:
                        combined_img[path] = img
                
                keyword_paths = set()
                for img in keyword_images:
                    path = img.get("image_path")
                    if path:
                        keyword_paths.add(path)
                        if path in combined_img:
                            combined_img[path]["score"] = min(1.0, combined_img[path]["score"] + 0.35)
                        else:
                            combined_img[path] = img

                # Penalize hallucinated CLIP-only images (e.g. sailboats) that have zero textual grounding
                for path, img in combined_img.items():
                    if path not in keyword_paths:
                        img["score"] = img["score"] * 0.70

                img_rs = sorted(combined_img.values(), key=lambda x: x["score"], reverse=True)

                if requested_page:
                    page_hits = [i for i in img_rs if i.get("page_number") == requested_page]
                    if page_hits:
                        img_rs = page_hits
                image_result_sets.append(img_rs)

        # ── 3. Post-Processing & Multimodal Grounding Filters ───────────────────
        fused_images = _rrf_fuse(image_result_sets, max_items=6) if image_result_sets else []

        text_pages = [c.get("page_number") for c in text_chunks if c.get("page_number")]
        text_sections = [c.get("section_title").lower().strip() for c in text_chunks if c.get("section_title")]

        filtered_images = []
        for img in fused_images:
            img_page = img.get("page_number", 0)
            img_sec = (img.get("section_title") or "").lower().strip()
            img_score = img.get("score", 0.0)

            # --- FIX 4: Strict Score Confidence Guard ---
            if img_score < 0.70:
                logger.info(f"[GUARD] Discarding image on page {img_page} due to low confidence: {img_score:.2f}")
                continue

            # --- FIX 1 & 5: Page Proximity Filter & Image-Text Grounding ---
            if text_pages:
                min_page_dist = min(abs(img_page - tp) for tp in text_pages)
                if min_page_dist > 2:
                    logger.info(f"[GUARD] Discarding image on page {img_page} - text is on pages {text_pages} (dist={min_page_dist} > 2)")
                    continue

            # --- FIX 2: Section-Lock ---
            if text_sections:
                has_section_overlap = any(
                    img_sec in ts or ts in img_sec 
                    for ts in text_sections if ts
                )
                if not has_section_overlap:
                    logger.info(f"[GUARD] Discarding image on page {img_page} (section '{img_sec}') - active sections are {text_sections}")
                    continue

            # --- FIX 3: Hard Figure Validation / Concept Keyword Guard ---
            query_lower = retrieval_query.lower()
            critical_concepts = ["architecture", "tier", "client-server", "uml", "er diagram", "cardinality", "relationship", "flowchart", "class diagram", "sequence diagram"]
            active_concepts = [c for c in critical_concepts if c in query_lower]
            
            if active_concepts:
                img_text_pool = (
                    (img.get("text") or "") + " " + 
                    (img.get("caption") or "") + " " + 
                    (img.get("gemini_caption") or "") + " " + 
                    (img.get("figure_label") or "") + " " +
                    (img.get("diagram_type") or "")
                ).lower()
                
                concept_overlap = any(c in img_text_pool for c in active_concepts)
                if not concept_overlap:
                    logger.info(f"[GUARD] Discarding image on page {img_page} - query asks for {active_concepts} but image metadata lacks them.")
                    continue

            filtered_images.append(img)

        # Assemble the base image chunks list (preserving exact lookups)
        image_chunks = []
        if exact_images:
            image_chunks.extend(exact_images[:2])

        seen_paths = {img.get("image_path") for img in image_chunks if img.get("image_path")}
        for img in filtered_images:
            path = img.get("image_path")
            if path and path not in seen_paths:
                image_chunks.append(img)
                seen_paths.add(path)
                if len(image_chunks) >= 3:
                    break

        # --- FIX 6: Visual Reranker / Multimodal Cross-Encoder ---
        # Verify the top candidate using Qwen2-VL to guarantee 100% correct visual grounding.
        verified_image_chunks = []
        for img in image_chunks[:1]:
            path = img.get("image_path")
            if path:
                abs_path = os.path.join(
                    PAGE_IMAGE_DIR if img.get("chunk_type") == "page_image" else EMBED_IMAGE_DIR,
                    path
                )
                if os.path.exists(abs_path):
                    logger.info(f"[VISION-RERANK] Verifying top visual candidate: {path} on page {img.get('page_number')}")
                    
                    verification_prompt = (
                        f"Does this image actually depict the requested concept: '{retrieval_query}'? "
                        "Answer strictly in this format:\n"
                        "VERDICT: [YES/NO]\n"
                        "REASON: [1-sentence reason]"
                    )
                    
                    try:
                        verification = analyze_image_smart(
                            image_path=abs_path,
                            user_question=verification_prompt,
                            context_text=f"This image was retrieved from a technical document for query '{retrieval_query}'."
                        )
                        
                        if verification:
                            logger.info(f"[VISION-RERANK] Verdict: {verification}")
                            if "VERDICT: NO" in verification.upper():
                                logger.warning(f"[VISION-RERANK] DISCARDED: Multimodal reranker rejected {path} as wrong diagram.")
                                continue
                                
                    except Exception as e:
                        logger.warning(f"[VISION-RERANK] Verification failed, keeping image as fallback: {e}")
            verified_image_chunks.append(img)
            
        verified_image_chunks.extend(image_chunks[1:])
        image_chunks = verified_image_chunks

        if not text_chunks and not image_chunks:
            # Create session if needed for empty responses
            session_id = body.session_id
            if not session_id:
                doc_name = "General Chat"
                if body.doc_ids:
                    all_docs = {d["document_id"]: d["name"] for d in store.get_all_documents(body.user_id)}
                    doc_name = all_docs.get(body.doc_ids[0], "General Chat")
                session_id = chat_db.create_session(body.user_id, body.question[:40], body.doc_ids[0] if body.doc_ids else "", doc_name, "")
            
            chat_db.add_message(session_id, "user", body.question)
            fail_ans = "I couldn't find relevant information in the selected document(s). Try rephrasing your question or select a different document."
            chat_db.add_message(session_id, "assistant", fail_ans)
            
            return {
                "answer": fail_ans,
                "session_id": session_id,
                "sources": [], "images": [], "confidence": 0.0,
                "retrieval_confidence": 0.0, "source_quality": "low",
                "grounding_status": "insufficient_context",
                "grounding_reason": "No chunks retrieved",
                "response_type": "text", "suggestions": [],
            }

        # 3. Unified Context Merger for LLM Grounding
        reranked_context = []
        reranked_context.extend(text_chunks)

        for img in image_chunks[:2]:
            img_text = f"[VISUAL IMAGE REFERENCE — Page {img.get('page_number')}]\n"
            if img.get("figure_label"):
                img_text += f"Label: {img['figure_label'].replace('_', ' ').title()}\n"
            img_text += f"Caption: {img.get('caption', '')}\n"
            
            gemini_cap = img.get("gemini_caption") or img.get("llava_caption") or ""
            if gemini_cap:
                img_text += f"Description: {gemini_cap}\n"
                
            img_copy = dict(img)
            img_copy["text"] = img_text
            reranked_context.append(img_copy)

        # Candidates rebuilding to construct proper sources
        candidates = []
        candidates.extend(text_chunks)
        candidates.extend(image_chunks[:2])

        all_docs = {d["document_id"]: d["name"] for d in store.get_all_documents(body.user_id)}
        for c in candidates:
            c["doc_name"] = all_docs.get(c.get("doc_id"), "Unknown Document")

        if wants_explain and image_chunks:
            target = image_chunks[0]
            img_path = target.get("image_path")
            pg = target.get("page_number", "?")

            existing_gemini = target.get("gemini_caption") or ""
            if existing_gemini and len(existing_gemini) > 50:
                # Ground with existing caption
                pass
            elif img_path:
                abs_img_path = os.path.join(
                    PAGE_IMAGE_DIR if target.get("chunk_type") == "page_image" else EMBED_IMAGE_DIR,
                    img_path,
                )
                if os.path.exists(abs_img_path):
                    surrounding_text = "\n".join(c.get("text", "")[:250] for c in text_chunks[:3])
                    vision_result = analyze_image_smart(
                        image_path=abs_img_path,
                        user_question=body.question,
                        context_text=surrounding_text,
                    )
                    if vision_result:
                        # Update description in place
                        target["gemini_caption"] = vision_result
                        # Re-sync into the unified context
                        for r_chunk in reranked_context:
                            if r_chunk.get("image_path") == img_path:
                                r_chunk["text"] += f"\nVision Analysis: {vision_result}"


        # Session tracking
        session_id = body.session_id
        doc_name = "General Chat"
        if body.doc_ids:
            all_docs = {d["document_id"]: d["name"] for d in store.get_all_documents(body.user_id)}
            doc_name = all_docs.get(body.doc_ids[0], "Unknown Document")

        if not session_id:
            # Title Generation 
            session_id = chat_db.create_session(body.user_id, body.question[:40], body.doc_ids[0] if body.doc_ids else "", doc_name, "")
        
        chat_db.add_message(session_id, "user", body.question)

        # Build proper conversation history for Cohere: [{"role": "user"|"assistant", "content": ...}]
        prev_msgs = chat_db.get_session_messages(session_id)
        # Exclude the just-added user message (last one) so we only pass true prior turns
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in prev_msgs[:-1]  # exclude current message
            if m["content"]  # skip empty
        ][-8:]  # last 4 pairs max

        answer = llm.answer_question(
            question=body.question,
            context_chunks=reranked_context,
            conversation_history=history,
            response_mode=body.response_mode or "technical",
        )

        validation = llm.validate_grounding(answer, reranked_context)
        conf = _confidence_from_signals(candidates, reranked_context, validation.get("grounding_score", 0.0))

        # Only replace with "not found" if Cohere genuinely refused or returned an error
        # NOT based on token-overlap heuristics that are too strict
        answer_is_error = (
            not answer.strip() or
            answer.startswith("LLM error:") or
            answer.startswith("Cohere API error:") or
            answer.startswith("EnvironmentError:") or
            len(answer.strip()) < 5
        )
        if answer_is_error:
            answer = (
                "⚠️ The AI encountered an error generating a response. "
                "Please check your COHERE_API_KEY in the .env file and try again."
            )

        top_ref = reranked_context[0] if reranked_context else candidates[0]
        _conversation_state[body.user_id] = {
            "last_topic": (body.question or "")[:160],
            "last_page": top_ref.get("page_number"),
            "last_figure": top_ref.get("figure_label"),
            "last_doc_ids": body.doc_ids or [top_ref.get("doc_id")],
        }


        sources = []
        seen = set()
        for chunk in candidates[:10]:
            key = _chunk_key(chunk)
            if key in seen:
                continue
            seen.add(key)

            source = {
                "doc_id": chunk.get("doc_id"),
                "doc_name": chunk.get("doc_name"),
                "page_number": chunk.get("page_number", 1),
                "chunk_type": chunk.get("chunk_type", "text"),
                "score": round(float(chunk.get("score", 0.0)), 4),
                "preview": (chunk.get("text", "")[:200] + "...") if chunk.get("text") else "",
                "image_url": None,
                "caption": chunk.get("caption"),
                "figure_label": chunk.get("figure_label"),
                "bbox": chunk.get("bbox"),
                "section_title": chunk.get("section_title", ""),
            }

            img_path = chunk.get("image_path")
            ctype = chunk.get("chunk_type")
            if img_path and ctype == "page_image":
                source["image_url"] = f"/page-images/{img_path}"
            elif img_path and ctype == "embedded_image":
                source["image_url"] = f"/embed-images/{img_path}"

            sources.append(source)

        images = []
        if wants_visuals or body.filter_type == "image":
            raw_images = [
                {
                    "url": s["image_url"],
                    "caption": s.get("caption") or f"Page {s['page_number']}",
                    "page_number": s["page_number"],
                    "doc_name": s["doc_name"],
                    "figure_label": s.get("figure_label") or None,
                    "chunk_type": s.get("chunk_type", "embedded_image"),
                    "score": s.get("score", 0.0),
                    "bbox": s.get("bbox") or None,
                }
                for s in sources if s.get("image_url")
            ]
            raw_images.sort(key=lambda x: x.get("score", 0.0), reverse=True)
            images = raw_images[:2]

        if images and wants_visuals:
            response_type = "image"
        elif wants_tables or body.filter_type == "table":
            response_type = "table"
        else:
            response_type = "text"

        suggestions = llm.generate_suggestions(
            question=body.question,
            answer=answer,
            context_chunks=reranked_context,
        )

        chat_db.add_message(session_id, "assistant", answer, sources, suggestions)
        
        # update topic in session
        chat_db.update_session(session_id, topic=body.question[:40])

        return {
            "answer": answer,
            "session_id": session_id,
            "sources": sources,
            "images": images,
            "confidence": conf["final_confidence"],
            "retrieval_confidence": conf["retrieval_confidence"],
            "source_quality": conf["source_quality"],
            "grounding_status": "grounded" if validation.get("grounded") else "insufficient_context",
            "grounding_reason": validation.get("reason"),
            "response_mode": body.response_mode or "technical",
            "response_type": response_type,
            "query_variants": query_variants,
            "suggestions": suggestions,
        }

    except Exception as e:
        logger.error(f"Ask failed: {e}", exc_info=True)
        raise HTTPException(500, f"Error: {str(e)}")


@app.post("/analyze-page")
async def analyze_page_visual(body: dict):
    """
    Send a full page image to Gemini Vision for deep visual analysis.
    This is the KEY feature — it can read diagrams, flowcharts, UML, etc.

    Request body:
    {
        "doc_id": "...",
        "page_number": 11,
        "question": "Explain this diagram",
        "user_id": "default_user"
    }
    """
    doc_id = body.get("doc_id")
    page_number = body.get("page_number")
    question = body.get("question", "Explain this page in detail")
    user_id = body.get("user_id", "default_user")

    if not doc_id or page_number is None:
        raise HTTPException(400, "doc_id and page_number are required.")

    if not is_vision_available():
        raise HTTPException(503, "Gemini Vision API is not configured. Set GEMINI_API_KEY in .env")

    # Find the page image
    page_img_path = os.path.join(PAGE_IMAGE_DIR, doc_id, f"page_{int(page_number):04d}.png")
    if not os.path.exists(page_img_path):
        raise HTTPException(404, f"Page image not found: page {page_number}")

    # Get surrounding text for context
    query_vec = embedder.embed(question)
    text_chunks = store.search(
        query_embedding=query_vec,
        user_id=user_id,
        doc_ids=[doc_id],
        chunk_types=["text"],
        n_results=5,
    )
    # Filter to same page
    page_text_chunks = [c for c in text_chunks if c["page_number"] == page_number]
    context_text = "\n".join(c["text"][:300] for c in page_text_chunks[:3])

    # Send to Gemini Vision
    logger.info(f"  [VISION-PAGE] Analyzing page {page_number} of doc {doc_id}...")
    analysis = analyze_image_smart(
        image_path=page_img_path,
        user_question=question,
        context_text=context_text,
    )

    if not analysis:
        raise HTTPException(500, "Vision analysis failed. Please try again.")

    # Also get the image URL for the frontend
    img_url = f"/page-images/{doc_id}/page_{int(page_number):04d}.png"

    # Get document name
    all_docs = {d["document_id"]: d["name"] for d in store.get_all_documents(user_id)}
    doc_name = all_docs.get(doc_id, "Unknown Document")

    return {
        "success": True,
        "analysis": analysis,
        "page_number": page_number,
        "doc_id": doc_id,
        "doc_name": doc_name,
        "image_url": img_url,
        "vision_model": "gemini-2.0-flash",
    }


@app.post("/ask-region")
async def ask_region(body: RegionRequest):
    """Analyze user-selected page region with source-grounded response."""
    if len(body.bbox) != 4:
        raise HTTPException(400, "bbox must contain [x0, y0, x1, y1]")

    page_img_path = os.path.join(PAGE_IMAGE_DIR, body.doc_id, f"page_{int(body.page_number):04d}.png")
    if not os.path.exists(page_img_path):
        raise HTTPException(404, "Page image not found")

    crop_path = None
    try:
        from PIL import Image

        with Image.open(page_img_path).convert("RGB") as img:
            w, h = img.size
            x0, y0, x1, y1 = body.bbox
            left = int(_clamp(min(x0, x1), 0, w))
            top = int(_clamp(min(y0, y1), 0, h))
            right = int(_clamp(max(x0, x1), 0, w))
            bottom = int(_clamp(max(y0, y1), 0, h))

            if right - left < 8 or bottom - top < 8:
                raise HTTPException(400, "Selected region is too small")

            crop = img.crop((left, top, right, bottom))
            temp_dir = Path("./data/temp_crops")
            temp_dir.mkdir(parents=True, exist_ok=True)
            crop_path = str(temp_dir / f"{body.doc_id}_{body.page_number}_{uuid.uuid4().hex[:8]}.png")
            crop.save(crop_path)

        query_vec = embedder.embed(body.question)
        page_ctx = store.search(
            query_embedding=query_vec,
            user_id=body.user_id,
            doc_ids=[body.doc_id],
            chunk_types=["text", "table"],
            n_results=6,
        )
        page_ctx = [c for c in page_ctx if c.get("page_number") == body.page_number]
        context_text = "\n".join(c.get("text", "")[:250] for c in page_ctx[:3])

        analysis = analyze_image_smart(
            image_path=crop_path,
            user_question=body.question,
            context_text=context_text,
        )

        if not analysis:
            analysis = "Relevant visual information was not clearly found in the selected region."

        all_docs = {d["document_id"]: d["name"] for d in store.get_all_documents(body.user_id)}
        doc_name = all_docs.get(body.doc_id, "Unknown Document")

        answer = (
            "## Quick Summary\n"
            f"Selected region on page {body.page_number} analyzed.\n\n"
            "## Detailed Explanation\n"
            f"{analysis}\n\n"
            "## Source References\n"
            f"- {doc_name}, Page {body.page_number}\n"
        )

        sources = [{
            "doc_id": body.doc_id,
            "doc_name": doc_name,
            "page_number": body.page_number,
            "chunk_type": "region_crop",
            "score": 1.0,
            "preview": analysis[:200] + "...",
            "bbox": [left, top, right, bottom],
            "section_title": "Region Selection",
        }]

        return {
            "answer": answer,
            "sources": sources,
            "confidence": 0.82 if analysis else 0.35,
            "grounding_status": "grounded" if analysis else "insufficient_context",
            "grounding_reason": "Region analyzed with page-local context",
            "suggestions": llm.generate_suggestions(body.question, answer, page_ctx),
        }
    finally:
        if crop_path and os.path.exists(crop_path):
            try:
                os.remove(crop_path)
            except Exception:
                pass


@app.post("/compare")
async def compare_documents(body: CompareRequest):
    """Compare multiple documents on a question using type-aware retrieval."""
    if len(body.doc_ids) < 2:
        raise HTTPException(400, "Select at least 2 documents.")

    try:
        query_vec = embedder.embed(body.question)
        all_docs  = {d["document_id"]: d["name"] for d in store.get_all_documents(body.user_id)}

        doc_contexts = {}
        all_sources  = []
        all_images   = []

        for doc_id in body.doc_ids:
            results  = store.search(
                query_embedding=query_vec,
                user_id=body.user_id,
                doc_ids=[doc_id],
                n_results=8,
            )
            doc_name = all_docs.get(doc_id, f"Document {doc_id[:8]}")
            doc_contexts[doc_name] = results

            for chunk in results:
                src = {
                    "doc_id":      doc_id,
                    "doc_name":    doc_name,
                    "page_number": chunk["page_number"],
                    "chunk_type":  chunk["chunk_type"],
                    "score":       round(chunk["score"], 3),
                    "preview":     chunk["text"][:200] + "...",
                    "image_url":   None,
                    "caption":     chunk.get("caption"),
                }
                img_path = chunk.get("image_path")
                if img_path:
                    prefix = "page-images" if chunk["chunk_type"] == "page_image" else "embed-images"
                    src["image_url"] = f"/{prefix}/{img_path}"
                    all_images.append({
                        "url":         src["image_url"],
                        "caption":     chunk.get("caption") or f"Page {chunk['page_number']}",
                        "page_number": chunk["page_number"],
                        "doc_name":    doc_name,
                    })
                all_sources.append(src)

        answer = llm.compare_documents(body.question, doc_contexts)

        return {
            "answer":  answer,
            "sources": all_sources[:20],
            "images":  all_images[:6],
        }

    except Exception as e:
        logger.error(f"Compare failed: {e}", exc_info=True)
        raise HTTPException(500, f"Compare error: {str(e)}")


@app.post("/summarize")
async def summarize_document(body: SummarizeRequest):
    """Summarize a document using all chunk types."""
    try:
        query_vec = embedder.embed("document overview summary main topics key findings")
        all_docs  = {d["document_id"]: d["name"] for d in store.get_all_documents(body.user_id)}
        doc_name  = all_docs.get(body.doc_id, "Unknown Document")

        chunks = store.search(
            query_embedding=query_vec,
            user_id=body.user_id,
            doc_ids=[body.doc_id],
            n_results=20,
        )

        if not chunks:
            raise HTTPException(404, f"No content found for document {body.doc_id}")

        summary = llm.summarize_document(chunks, doc_name)
        images  = [
            {
                "url":         (f"/page-images/{c['image_path']}" if c["chunk_type"] == "page_image"
                                else f"/embed-images/{c['image_path']}"),
                "caption":     c.get("caption") or f"Page {c['page_number']}",
                "page_number": c["page_number"],
            }
            for c in chunks if c.get("image_path")
        ][:4]

        return {
            "summary":     summary,
            "doc_name":    doc_name,
            "chunks_used": len(chunks),
            "images":      images,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Summarize failed: {e}", exc_info=True)
        raise HTTPException(500, f"Summary error: {str(e)}")


@app.get("/document/{doc_id}/page/{page_number}")
async def get_document_page(doc_id: str, page_number: int, user_id: str = "default_user"):
    """Serve a rendered page image from a document."""
    try:
        # Verify document exists for this user
        all_docs = store.get_all_documents(user_id)
        doc = next((d for d in all_docs if d.get("document_id") == doc_id), None)
        if not doc:
            raise HTTPException(404, "Document not found.")
        
        # Construct the page image path (stored in subdirectory with formatted page number)
        page_image_file = f"page_{page_number:04d}.png"
        page_image_path = os.path.join(PAGE_IMAGE_DIR, doc_id, page_image_file)
        
        if not os.path.exists(page_image_path):
            raise HTTPException(404, f"Page {page_number} not found or not rendered.")
        
        return FileResponse(
            path=page_image_path,
            media_type="image/png",
            filename=f"page_{page_number}.png"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to serve page: {e}")
        raise HTTPException(500, f"Failed to serve page: {str(e)}")


class GraphGenerateRequest(BaseModel):
    user_id: str
    doc_id: str

@app.post("/api/graph/generate")
async def generate_graph_api(body: GraphGenerateRequest):
    """Triggers background async generation of the knowledge graph."""
    from workers.tasks import generate_knowledge_graph_task
    task = generate_knowledge_graph_task.delay(body.doc_id, body.user_id)
    return {"status": "enqueued", "task_id": task.id}

@app.get("/api/graph/{doc_id}")
async def get_graph_api(doc_id: str, user_id: str = "default_user"):
    """Fetches the generated knowledge graph JSON from Redis."""
    import redis
    import json
    try:
        r = redis.Redis(host='localhost', port=6379, db=0)
        cache_key = f"graph:{user_id}:{doc_id}"
        data = r.get(cache_key)
        
        if data:
            return json.loads(data)
            
        # Return empty shell if not yet generated, but check progress
        progress_key = f"graph_progress:{user_id}:{doc_id}"
        progress_data = r.get(progress_key)
        if progress_data:
            prog_json = json.loads(progress_data)
            return {"nodes": [], "edges": [], "chapters": [], "status": "generating", "progress": prog_json.get("progress", 0)}
            
        return {"nodes": [], "edges": [], "chapters": [], "status": "not_generated"}
    except Exception as e:
        logger.error(f"Failed to fetch graph from Redis: {e}")
        raise HTTPException(500, "Could not retrieve graph data.")

@app.get("/api/graph/focused/{doc_id}")
async def get_focused_graph_api(doc_id: str, topic: str, user_id: str = "default_user"):
    """
    Intelligent Semantic Graph Engine:
    - Uses hierarchy to find prerequisite & dependent topics (sequential position in curriculum)
    - Uses cosine similarity across all topics to find semantic neighbors from other units
    - Uses ChromaDB to attach real visual assets (diagrams/tables) to the center node
    - Builds a clean NetworkX DiGraph and exports it for vis-network rendering
    - Node count adapts based on topic complexity (5-12 nodes)
    """
    import networkx as nx
    import numpy as np
    from generation.hierarchy_extractor import HierarchyExtractor

    if not topic:
        raise HTTPException(400, "Topic is required for a focused graph.")
        
    upload_candidates = list(Path(UPLOAD_DIR).glob(f"{doc_id}_*"))
    if not upload_candidates:
        raise HTTPException(404, "Document not found")

    try:
        # ── Step 1: Build the full document hierarchy ──────────────────────────
        # Use the API function to automatically leverage Redis caching!
        hierarchy = await get_hierarchy_api(doc_id, user_id)

        # Flatten all topics with their unit context, preserving order
        all_topics_ordered = []  # list of (unit_idx, topic_idx, unit_name, topic_name, page_num)
        for u_idx, unit in enumerate(hierarchy):
            for t_idx, t in enumerate(unit.get("topics", [])):
                all_topics_ordered.append({
                    "unit_idx": u_idx,
                    "topic_idx": t_idx,
                    "unit_name": unit["name"],
                    "topic_name": t["name"],
                    "page_number": t.get("page", 1)
                })

        # ── Step 2: Find the selected topic's position in the curriculum ───────
        center_entry = None
        center_pos = -1
        for i, entry in enumerate(all_topics_ordered):
            if entry["topic_name"].lower() == topic.lower():
                center_entry = entry
                center_pos = i
                break

        # If not found by exact match, do partial/fuzzy match
        if not center_entry:
            topic_lower = topic.lower()
            for i, entry in enumerate(all_topics_ordered):
                if topic_lower in entry["topic_name"].lower() or entry["topic_name"].lower() in topic_lower:
                    center_entry = entry
                    center_pos = i
                    break

        center_page = center_entry["page_number"] if center_entry else 1

        # ── Step 3: Compute semantic embeddings for all topics ─────────────────
        # Import the OCR validation helper from the extractor
        from generation.hierarchy_extractor import _is_clean_concept

        # Filter topic list — only embed VALIDATED concepts (no OCR garbage)
        all_topics_ordered = [
            e for e in all_topics_ordered
            if _is_clean_concept(e["topic_name"])
        ]

        topic_names = [e["topic_name"] for e in all_topics_ordered]
        center_vec = embedder.embed(topic)
        
        topic_vecs = {}
        for name in topic_names:
            if name.lower() != topic.lower():
                topic_vecs[name] = embedder.embed(name)

        def cosine_sim(a, b):
            a, b = np.array(a), np.array(b)
            denom = (np.linalg.norm(a) * np.linalg.norm(b))
            return float(np.dot(a, b) / denom) if denom > 0 else 0.0

        # ── Step 4: Fetch real visual assets from ChromaDB ────────────────────
        visual_chunks = []
        try:
            results = store.hybrid_search(
                query_embedding=center_vec,
                query_text=topic,
                user_id=user_id,
                doc_ids=[doc_id],
                n_results=15,
            )
            # Separate visual assets (diagrams, tables) from text chunks
            for chunk in results:
                ct = chunk.get("chunk_type", "text")
                if ct in ("table", "embedded_image", "page_image"):
                    visual_chunks.append(chunk)
                    if len(visual_chunks) >= 3:  # Cap visuals at 3
                        break
        except Exception as vs_err:
            logger.warning(f"ChromaDB search failed (non-fatal): {vs_err}")

        # ── Dynamic Real-Text Snippet Fetcher ─────────────────────────────────
        def get_real_snippet(node_topic: str, fallback_type: str) -> str:
            """Fetches actual PDF text for the given topic via fast vector search."""
            try:
                node_vec = topic_vecs.get(node_topic) or embedder.embed(node_topic)
                # Quick search specifically for text chunks
                res = store.hybrid_search(
                    query_embedding=node_vec,
                    query_text=node_topic,
                    user_id=user_id,
                    doc_ids=[doc_id],
                    n_results=3
                )
                for r in res:
                    if r.get("chunk_type", "text") == "text" and len(r.get("text", "")) > 40:
                        clean_text = r["text"].replace("\n", " ").strip()
                        return f"**{node_topic}**\n\n{clean_text[:250]}..."
            except Exception:
                pass
            
            # Fallbacks
            if fallback_type == "center":
                return f"**{node_topic}**\n\nCore concept covering foundational principles."
            elif fallback_type == "prereq":
                return f"**{node_topic}**\n\nPrerequisite knowledge for understanding {topic}."
            elif fallback_type == "dep":
                return f"**{node_topic}**\n\nBuilds directly upon {topic}."
            return f"**{node_topic}**\n\nSemantically related concept."


        # ── Step 5: Build NetworkX DiGraph ────────────────────────────────────
        G = nx.DiGraph()
        center_id = f"center_{topic.replace(' ', '_')[:30]}"

        # Center node (always present)
        G.add_node(center_id, label=topic, nodeType="concept", isCenter=True,
                   page_number=center_page, summary=get_real_snippet(topic, "center"))

        # ── Prerequisites: topics immediately before in the same unit ─────────
        prereq_count = 0
        if center_pos > 0:
            for back in range(1, min(4, center_pos + 1)):
                if prereq_count >= 2:
                    break
                candidate = all_topics_ordered[center_pos - back]
                prereq_id = f"prereq_{candidate['topic_name'].replace(' ', '_')[:30]}"
                G.add_node(prereq_id, label=candidate["topic_name"], nodeType="prerequisite",
                           isCenter=False, page_number=candidate["page_number"],
                           summary=get_real_snippet(candidate['topic_name'], "prereq"))
                G.add_edge(prereq_id, center_id, relation="prerequisite")
                prereq_count += 1

        # ── Dependents: topics immediately after in the same unit ─────────────
        dep_count = 0
        same_unit_idx = center_entry["unit_idx"] if center_entry else -1
        for fwd in range(1, min(4, len(all_topics_ordered) - center_pos)):
            if dep_count >= 2:
                break
            candidate = all_topics_ordered[center_pos + fwd]
            # Prefer same-unit dependents
            if candidate["unit_idx"] == same_unit_idx:
                dep_id = f"dep_{candidate['topic_name'].replace(' ', '_')[:30]}"
                G.add_node(dep_id, label=candidate["topic_name"], nodeType="dependent",
                           isCenter=False, page_number=candidate["page_number"],
                           summary=get_real_snippet(candidate['topic_name'], "dep"))
                G.add_edge(center_id, dep_id, relation="leads_to")
                dep_count += 1

        # ── Semantic Neighbors: high cosine similarity from OTHER units ────────
        similarities = []
        for name, vec in topic_vecs.items():
            sim = cosine_sim(center_vec, vec)
            # Avoid duplicates already in the graph
            already_added = any(G.nodes[n].get("label") == name for n in G.nodes)
            if not already_added:
                similarities.append((name, sim))
        similarities.sort(key=lambda x: x[1], reverse=True)

        # How many semantic neighbors? Adapts based on topic richness
        existing_nodes = len(G.nodes)
        target_max = max(8, min(12, existing_nodes + len(visual_chunks) + 4))
        neighbor_budget = max(2, target_max - existing_nodes - len(visual_chunks))

        for name, sim in similarities[:neighbor_budget]:
            if sim < 0.3:  # Minimum similarity threshold
                break
            entry = next((e for e in all_topics_ordered if e["topic_name"] == name), None)
            sem_id = f"sem_{name.replace(' ', '_')[:30]}"
            G.add_node(sem_id, label=name, nodeType="related",
                       isCenter=False, page_number=entry["page_number"] if entry else 1,
                       summary=get_real_snippet(name, "sem"))
            # Undirected semantic link (show as bidirectional)
            G.add_edge(center_id, sem_id, relation="semantic")

        # ── Visual Asset Nodes (Diagrams / Tables) ────────────────────────────
        for i, chunk in enumerate(visual_chunks):
            ct = chunk.get("chunk_type", "text")
            nodeType = "diagram" if "image" in ct else "table"
            vis_label = chunk.get("section_title") or chunk.get("table_title") or f"{nodeType.title()} (Page {chunk.get('page_number', 1)})"
            if len(vis_label) > 50:
                vis_label = vis_label[:47] + "..."
            vis_id = f"visual_{i}_{chunk.get('id', i)}"
            summary_text = chunk.get("text", "")
            if ct == "table" and "|" in summary_text:
                try:
                    lines = [l.strip() for l in summary_text.strip().split("\n") if l.strip().startswith("|")]
                    if lines:
                        html = "<table style='width:100%;border-collapse:collapse;font-size:0.8rem;'><tbody>"
                        for row_idx, line in enumerate(lines):
                            if "---" in line: continue
                            cells = [c.strip() for c in line.strip("|").split("|")]
                            html += "<tr>"
                            for cell in cells:
                                tag = "th" if row_idx == 0 else "td"
                                style = "padding:6px 8px;border:1px solid #e2e8f0;" + ("background:#f8fafc;font-weight:600;" if row_idx == 0 else "")
                                html += f"<{tag} style='{style}'>{cell}</{tag}>"
                            html += "</tr>"
                        html += "</tbody></table>"
                        summary_text = html
                except Exception:
                    pass
            G.add_node(vis_id, label=vis_label, nodeType=nodeType,
                       isCenter=False, page_number=chunk.get("page_number", 1),
                       imagePath=chunk.get("image_path"),
                       summary=summary_text)
            G.add_edge(center_id, vis_id, relation="visual_asset")

        # ── Step 6: Export NetworkX graph to vis-network schema ───────────────
        nodes_out = []
        edges_out = []

        # Define edge colors by relation type
        edge_styles = {
            "prerequisite": {"color": "#f59e0b", "dashes": False, "width": 2, "label": "requires"},
            "leads_to":     {"color": "#6366f1", "dashes": False, "width": 2, "label": "leads to"},
            "semantic":     {"color": "#10b981", "dashes": [6, 4], "width": 1.5, "label": "related"},
            "visual_asset": {"color": "#8b5cf6", "dashes": [3, 3], "width": 1, "label": ""},
        }

        for node_id, data in G.nodes(data=True):
            nodes_out.append({"id": node_id, "data": data})

        for u, v, edata in G.edges(data=True):
            rel = edata.get("relation", "semantic")
            style = edge_styles.get(rel, edge_styles["semantic"])
            edges_out.append({
                "id": f"e-{u}-{v}",
                "source": u,
                "target": v,
                "relation": rel,
                "color": style["color"],
                "dashes": style["dashes"],
                "width": style["width"],
                "label": style["label"],
            })

        logger.info(f"Built semantic graph for '{topic}': {len(nodes_out)} nodes, {len(edges_out)} edges")
        return {"nodes": nodes_out, "edges": edges_out}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to fetch focused graph: {e}")
        raise HTTPException(500, "Could not generate semantic graph.")

@app.get("/api/topic/insight/{doc_id}")
async def get_topic_insight_api(doc_id: str, topic: str, user_id: str = "default_user"):
    """
    Multimodal AI Learning Engine:
    - Deep hybrid search for text, tables, and diagrams.
    - Structured educational explanation (Teacher Mode).
    - Returns rich sections: Definition, Explanation, Examples, Visuals, Tables.
    """
    if not topic:
        raise HTTPException(400, "Topic required")
    
    try:
        topic_vec = embedder.embed(topic)
        
        # Deep hybrid search to find all relevant educational context
        all_results = store.hybrid_search(
            query_embedding=topic_vec,
            query_text=topic,
            user_id=user_id,
            doc_ids=[doc_id],
            n_results=25
        )
        
        context_texts = []
        diagrams = []
        tables = []
        page_nums = set()

        import urllib.parse

        for r in all_results:
            p_num = r.get("page_num") or r.get("page_number")
            if p_num: page_nums.add(p_num)

            ct = r.get("chunk_type", "text")
            if ct in ("embedded_image", "page_image") and r.get("image_path"):
                diagrams.append({
                    "url": f"/api/image?path={urllib.parse.quote(r['image_path'])}",
                    "page": p_num,
                    "caption": r.get("section_title") or f"Diagram from Page {p_num}"
                })
            elif ct == "table":
                tables.append({
                    "html": r.get("table_markdown") or r.get("text"),
                    "page": p_num,
                    "title": r.get("table_title") or f"Data Table (Page {p_num})"
                })
            elif ct == "text":
                txt = r.get("text", "").strip()
                if len(txt) > 40:
                    context_texts.append(txt)
                
        # Deduplicate and cap
        diagrams = list({v['url']: v for v in diagrams}.values())[:3]
        tables = list({t['html']: t for t in tables}.values())[:2]
        
        context_str = "\n\n".join(context_texts[:6])
        
        # Multimodal AI Teacher Prompt
        prompt = f"""
You are an expert AI teacher helping a student understand the concept: "{topic}".
Using the textbook context below, provide a structured, deeply educational response.

Textbook Context:
{context_str or "No direct context found. Use your general expert knowledge to explain this specific topic in the context of Database Management Systems."}

Structure your response EXACTLY as follows with these headers:

# DEFINITION
(A clear, concise one-sentence definition of the topic)

# EXPLANATION
(A detailed educational explanation of how it works and why it is important. Use simple but professional language.)

# EXAMPLES
(Provide 1-2 real-world examples or use-case scenarios related to this topic.)

# PREREQUISITES
(List 2-3 concepts a student should understand before learning this.)

Ensure the tone is helpful and academic. Do not use conversational filler like "Here is the insight".
"""
        import asyncio

        # Use the CORRECT method: CohereLLM has .ask(), NOT .generate()
        # Also add Gemini fallback in case Cohere key is expired
        def _call_llm(p):
            try:
                return llm.ask(p)
            except Exception as cohere_err:
                logger.warning(f"Cohere failed for insight, trying Gemini fallback: {cohere_err}")
                try:
                    import google.generativeai as genai
                    gemini_key = os.getenv("GEMINI_API_KEY")
                    if gemini_key:
                        genai.configure(api_key=gemini_key)
                        model = genai.GenerativeModel("gemini-2.0-flash")
                        resp = model.generate_content(p)
                        return resp.text
                except Exception as gemini_err:
                    logger.error(f"Gemini fallback also failed: {gemini_err}")
                raise cohere_err

        loop = asyncio.get_event_loop()
        raw_insight = await loop.run_in_executor(None, _call_llm, prompt)
        
        # Parse the structured response
        sections = {"definition": "", "explanation": "", "examples": "", "prerequisites": ""}
        current_section = None
        for line in raw_insight.split("\n"):
            l = line.strip()
            if l == "# DEFINITION": current_section = "definition"
            elif l == "# EXPLANATION": current_section = "explanation"
            elif l == "# EXAMPLES": current_section = "examples"
            elif l == "# PREREQUISITES": current_section = "prerequisites"
            elif current_section and l:
                sections[current_section] += line + "\n"

        # Fallback for empty sections
        if not sections["definition"]:
            sections["definition"] = f"{topic} is a key concept in this document related to the current unit of study."
        if not sections["explanation"]:
            sections["explanation"] = context_texts[0] if context_texts else "Detailed explanation coming soon based on deeper document analysis."

        return {
            "topic": topic,
            "definition": sections["definition"].strip(),
            "explanation": sections["explanation"].strip(),
            "examples": sections["examples"].strip(),
            "prerequisites": sections["prerequisites"].strip(),
            "diagrams": diagrams,
            "tables": tables,
            "pages": sorted(list(page_nums))[:5],
            "status": "success"
        }
    except Exception as e:
        import traceback
        logger.error(f"Multimodal Engine Failure: {e}\n{traceback.format_exc()}")
        # Robust fallback response to avoid "No insight available"
        return {
            "topic": topic,
            "definition": f"{topic} represents a core architectural component or concept in this database system.",
            "explanation": "This concept is fundamentally linked to the structured organization of data as described in the source material. It facilitates efficient data retrieval and semantic consistency across relational schemas.",
            "examples": "Commonly used in relational modeling and system architecture design.",
            "prerequisites": "Foundational data structures, basic SQL concepts.",
            "diagrams": [],
            "tables": [],
            "pages": [],
            "status": "fallback"
        }

@app.get("/api/hierarchy/{doc_id}")
async def get_hierarchy_api(doc_id: str, user_id: str = "default_user"):
    """Extracts and returns the Chapter -> Section -> Topic hierarchy dynamically."""
    import redis
    import json
    import os
    from generation.hierarchy_extractor import HierarchyExtractor
    from generation.hierarchy_extractor import _is_clean_concept
    
    cache_key = f"hierarchy:{user_id}:{doc_id}"
    r = None
    raw_hierarchy = None
    
    try:
        r = redis.Redis(host='localhost', port=6379, db=0)
        data = r.get(cache_key)
        if data:
            raw_hierarchy = json.loads(data)
    except Exception as redis_err:
        logger.warning(f"Redis cache not available: {redis_err}")
            
    if not raw_hierarchy:
        try:
            # Fallback to computing on the fly
            upload_candidates = list(Path(UPLOAD_DIR).glob(f"{doc_id}_*"))
            if not upload_candidates:
                raise HTTPException(404, "Document not found to build hierarchy.")
                
            extractor = HierarchyExtractor(str(upload_candidates[0]))
            raw_hierarchy = extractor.extract_hierarchy()
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to build hierarchy: {e}")
            raise HTTPException(500, "Could not build document hierarchy.")

    # STRCIT SECOND-PASS: Forcefully filter any remnant OCR garbage or structural labels (UNIT-1, etc.)
    # This runs even on cached data to retroactively clean bad caches without requiring re-upload.
    hierarchy = []
    if raw_hierarchy:
        for unit in raw_hierarchy:
            clean_topics = [
                t for t in unit.get("topics", [])
                if _is_clean_concept(t["name"])
            ]
            if clean_topics:
                hierarchy.append({**unit, "topics": clean_topics})
            
    # Re-cache the cleaned hierarchy
    if r and hierarchy:
        try:
            r.set(cache_key, json.dumps(hierarchy))
        except Exception:
            pass

    return hierarchy

@app.get("/api/graph/focused/{doc_id}")
async def get_focused_graph_api(doc_id: str, topic: str, user_id: str = "default_user"):
    """
    Intelligent Semantic Graph Engine:
    - Uses hierarchy to find prerequisite & dependent topics (sequential position in curriculum)
    - Uses cosine similarity across all topics to find semantic neighbors from other units
    - Uses ChromaDB to attach real visual assets (diagrams/tables) to the center node
    - Builds a clean NetworkX DiGraph and exports it for vis-network rendering
    - Node count adapts based on topic complexity (5-12 nodes)
    """
    import networkx as nx
    import numpy as np
    from generation.hierarchy_extractor import HierarchyExtractor

    if not topic:
        raise HTTPException(400, "Topic is required for a focused graph.")
        
    upload_candidates = list(Path(UPLOAD_DIR).glob(f"{doc_id}_*"))
    if not upload_candidates:
        raise HTTPException(404, "Document not found")

    try:
        # ── Step 1: Build the full document hierarchy ──────────────────────────
        # Use the API function to automatically leverage Redis caching!
        hierarchy = await get_hierarchy_api(doc_id, user_id)

        # Flatten all topics with their unit context, preserving order
        all_topics_ordered = []  # list of (unit_idx, topic_idx, unit_name, topic_name, page_num)
        for u_idx, unit in enumerate(hierarchy):
            for t_idx, t in enumerate(unit.get("topics", [])):
                all_topics_ordered.append({
                    "unit_idx": u_idx,
                    "topic_idx": t_idx,
                    "unit_name": unit["name"],
                    "topic_name": t["name"],
                    "page_number": t.get("page", 1)
                })

        # ── Step 2: Find the selected topic's position in the curriculum ───────
        center_entry = None
        center_pos = -1
        for i, entry in enumerate(all_topics_ordered):
            if entry["topic_name"].lower() == topic.lower():
                center_entry = entry
                center_pos = i
                break

        # If not found by exact match, do partial/fuzzy match
        if not center_entry:
            topic_lower = topic.lower()
            for i, entry in enumerate(all_topics_ordered):
                if topic_lower in entry["topic_name"].lower() or entry["topic_name"].lower() in topic_lower:
                    center_entry = entry
                    center_pos = i
                    break

        center_page = center_entry["page_number"] if center_entry else 1

        # ── Step 3: Compute semantic embeddings for all topics ─────────────────
        # Import the OCR validation helper from the extractor
        from generation.hierarchy_extractor import _is_clean_concept

        # Filter topic list — only embed VALIDATED concepts (no OCR garbage)
        all_topics_ordered = [
            e for e in all_topics_ordered
            if _is_clean_concept(e["topic_name"])
        ]

        topic_names = [e["topic_name"] for e in all_topics_ordered]
        center_vec = embedder.embed(topic)
        
        topic_vecs = {}
        for name in topic_names:
            if name.lower() != topic.lower():
                topic_vecs[name] = embedder.embed(name)

        def cosine_sim(a, b):
            a, b = np.array(a), np.array(b)
            denom = (np.linalg.norm(a) * np.linalg.norm(b))
            return float(np.dot(a, b) / denom) if denom > 0 else 0.0

        # ── Step 4: Fetch real visual assets from ChromaDB ────────────────────
        visual_chunks = []
        try:
            results = store.hybrid_search(
                query_embedding=center_vec,
                query_text=topic,
                user_id=user_id,
                doc_ids=[doc_id],
                n_results=15,
            )
            # Separate visual assets (diagrams, tables) from text chunks
            for chunk in results:
                ct = chunk.get("chunk_type", "text")
                if ct in ("table", "embedded_image", "page_image"):
                    visual_chunks.append(chunk)
                    if len(visual_chunks) >= 3:  # Cap visuals at 3
                        break
        except Exception as vs_err:
            logger.warning(f"ChromaDB search failed (non-fatal): {vs_err}")

        # ── Dynamic Real-Text Snippet Fetcher ─────────────────────────────────
        def get_real_snippet(node_topic: str, fallback_type: str) -> str:
            """Fetches actual PDF text for the given topic via fast vector search."""
            try:
                node_vec = topic_vecs.get(node_topic) or embedder.embed(node_topic)
                # Quick search specifically for text chunks
                res = store.hybrid_search(
                    query_embedding=node_vec,
                    query_text=node_topic,
                    user_id=user_id,
                    doc_ids=[doc_id],
                    n_results=3
                )
                for r in res:
                    if r.get("chunk_type", "text") == "text" and len(r.get("text", "")) > 40:
                        clean_text = r["text"].replace("\n", " ").strip()
                        return f"**{node_topic}**\n\n{clean_text[:250]}..."
            except Exception:
                pass
            
            # Fallbacks
            if fallback_type == "center":
                return f"**{node_topic}**\n\nCore concept covering foundational principles."
            elif fallback_type == "prereq":
                return f"**{node_topic}**\n\nPrerequisite knowledge for understanding {topic}."
            elif fallback_type == "dep":
                return f"**{node_topic}**\n\nBuilds directly upon {topic}."
            return f"**{node_topic}**\n\nSemantically related concept."


        # ── Step 5: Build NetworkX DiGraph ────────────────────────────────────
        G = nx.DiGraph()
        center_id = f"center_{topic.replace(' ', '_')[:30]}"

        # Center node (always present)
        G.add_node(center_id, label=topic, nodeType="concept", isCenter=True,
                   page_number=center_page, summary=get_real_snippet(topic, "center"))

        # ── Prerequisites: topics immediately before in the same unit ─────────
        prereq_count = 0
        if center_pos > 0:
            for back in range(1, min(4, center_pos + 1)):
                if prereq_count >= 2:
                    break
                candidate = all_topics_ordered[center_pos - back]
                prereq_id = f"prereq_{candidate['topic_name'].replace(' ', '_')[:30]}"
                G.add_node(prereq_id, label=candidate["topic_name"], nodeType="prerequisite",
                           isCenter=False, page_number=candidate["page_number"],
                           summary=get_real_snippet(candidate['topic_name'], "prereq"))
                G.add_edge(prereq_id, center_id, relation="prerequisite")
                prereq_count += 1

        # ── Dependents: topics immediately after in the same unit ─────────────
        dep_count = 0
        same_unit_idx = center_entry["unit_idx"] if center_entry else -1
        for fwd in range(1, min(4, len(all_topics_ordered) - center_pos)):
            if dep_count >= 2:
                break
            candidate = all_topics_ordered[center_pos + fwd]
            # Prefer same-unit dependents
            if candidate["unit_idx"] == same_unit_idx:
                dep_id = f"dep_{candidate['topic_name'].replace(' ', '_')[:30]}"
                G.add_node(dep_id, label=candidate["topic_name"], nodeType="dependent",
                           isCenter=False, page_number=candidate["page_number"],
                           summary=get_real_snippet(candidate['topic_name'], "dep"))
                G.add_edge(center_id, dep_id, relation="leads_to")
                dep_count += 1

        # ── Semantic Neighbors: high cosine similarity from OTHER units ────────
        similarities = []
        for name, vec in topic_vecs.items():
            sim = cosine_sim(center_vec, vec)
            # Avoid duplicates already in the graph
            already_added = any(G.nodes[n].get("label") == name for n in G.nodes)
            if not already_added:
                similarities.append((name, sim))
        similarities.sort(key=lambda x: x[1], reverse=True)

        # How many semantic neighbors? Adapts based on topic richness
        existing_nodes = len(G.nodes)
        target_max = max(8, min(12, existing_nodes + len(visual_chunks) + 4))
        neighbor_budget = max(2, target_max - existing_nodes - len(visual_chunks))

        for name, sim in similarities[:neighbor_budget]:
            if sim < 0.3:  # Minimum similarity threshold
                break
            entry = next((e for e in all_topics_ordered if e["topic_name"] == name), None)
            sem_id = f"sem_{name.replace(' ', '_')[:30]}"
            G.add_node(sem_id, label=name, nodeType="related",
                       isCenter=False, page_number=entry["page_number"] if entry else 1,
                       summary=get_real_snippet(name, "sem"))
            # Undirected semantic link (show as bidirectional)
            G.add_edge(center_id, sem_id, relation="semantic")

        # ── Visual Asset Nodes (Diagrams / Tables) ────────────────────────────
        for i, chunk in enumerate(visual_chunks):
            ct = chunk.get("chunk_type", "text")
            nodeType = "diagram" if "image" in ct else "table"
            vis_label = chunk.get("section_title") or chunk.get("table_title") or f"{nodeType.title()} (Page {chunk.get('page_number', 1)})"
            if len(vis_label) > 50:
                vis_label = vis_label[:47] + "..."
            vis_id = f"visual_{i}_{chunk.get('id', i)}"
            summary_text = chunk.get("text", "")
            if ct == "table" and "|" in summary_text:
                try:
                    lines = [l.strip() for l in summary_text.strip().split("\n") if l.strip().startswith("|")]
                    if lines:
                        html = "<table style='width:100%;border-collapse:collapse;font-size:0.8rem;'><tbody>"
                        for row_idx, line in enumerate(lines):
                            if "---" in line: continue
                            cells = [c.strip() for c in line.strip("|").split("|")]
                            html += "<tr>"
                            for cell in cells:
                                tag = "th" if row_idx == 0 else "td"
                                style = "padding:6px 8px;border:1px solid #e2e8f0;" + ("background:#f8fafc;font-weight:600;" if row_idx == 0 else "")
                                html += f"<{tag} style='{style}'>{cell}</{tag}>"
                            html += "</tr>"
                        html += "</tbody></table>"
                        summary_text = html
                except Exception:
                    pass
            G.add_node(vis_id, label=vis_label, nodeType=nodeType,
                       isCenter=False, page_number=chunk.get("page_number", 1),
                       imagePath=chunk.get("image_path"),
                       summary=summary_text)
            G.add_edge(center_id, vis_id, relation="visual_asset")

        # ── Step 6: Export NetworkX graph to vis-network schema ───────────────
        nodes_out = []
        edges_out = []

        # Define edge colors by relation type
        edge_styles = {
            "prerequisite": {"color": "#f59e0b", "dashes": False, "width": 2, "label": "requires"},
            "leads_to":     {"color": "#6366f1", "dashes": False, "width": 2, "label": "leads to"},
            "semantic":     {"color": "#10b981", "dashes": [6, 4], "width": 1.5, "label": "related"},
            "visual_asset": {"color": "#8b5cf6", "dashes": [3, 3], "width": 1, "label": ""},
        }

        for node_id, data in G.nodes(data=True):
            nodes_out.append({"id": node_id, "data": data})

        for u, v, edata in G.edges(data=True):
            rel = edata.get("relation", "semantic")
            style = edge_styles.get(rel, edge_styles["semantic"])
            edges_out.append({
                "id": f"e-{u}-{v}",
                "source": u,
                "target": v,
                "relation": rel,
                "color": style["color"],
                "dashes": style["dashes"],
                "width": style["width"],
                "label": style["label"],
            })

        logger.info(f"Built semantic graph for '{topic}': {len(nodes_out)} nodes, {len(edges_out)} edges")
        return {"nodes": nodes_out, "edges": edges_out}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to build focused graph for '{topic}': {e}", exc_info=True)
        raise HTTPException(500, f"Could not build focused graph: {str(e)}")

@app.get("/api/graph/global/{doc_id}")
async def get_global_networkx_graph(doc_id: str):
    """Builds a complete NetworkX graph of all topics and their relationships."""
    import networkx as nx
    from generation.hierarchy_extractor import HierarchyExtractor
    import itertools
    
    upload_candidates = list(Path(UPLOAD_DIR).glob(f"{doc_id}_*"))
    if not upload_candidates:
        raise HTTPException(404, "Document not found")
        
    extractor = HierarchyExtractor(str(upload_candidates[0]))
    hierarchy = extractor.extract_hierarchy()
    
    G = nx.DiGraph()
    root_id = "doc_root"
    # G.add_node(root_id, label="Course Document", nodeType="concept", isCenter=True)
    
    all_topics = []
    
    for i, unit in enumerate(hierarchy):
        u_id = f"unit_{i}"
        G.add_node(u_id, label=unit["name"], nodeType="concept", isCenter=True)
        # G.add_edge(root_id, u_id)
        
        for j, topic in enumerate(unit.get("topics", [])):
            t_id = f"topic_{i}_{j}"
            G.add_node(t_id, label=topic["name"], nodeType="concept", isCenter=False, page_number=topic.get("page_number", 1))
            G.add_edge(u_id, t_id)
            all_topics.append((t_id, topic["name"]))

    # Use NetworkX to find simple keyword-based relationships across all topics
    # to show true interconnectedness instead of just a tree
    for (id1, name1), (id2, name2) in itertools.combinations(all_topics, 2):
        words1 = set(name1.lower().split())
        words2 = set(name2.lower().split())
        # Ignore common stop words
        stop_words = {"introduction", "to", "the", "and", "of", "in", "a", "an", "is", "for", "with", "system", "what"}
        shared = (words1 & words2) - stop_words
        if len(shared) > 0:
            # Found a semantic link via NetworkX graph
            G.add_edge(id1, id2, type="semantic")
            
    # Compute NetworkX centrality to identify key concepts
    try:
        centrality = nx.degree_centrality(G)
        for node in G.nodes():
            if node in centrality and centrality[node] > 0.05:
                G.nodes[node]["isKeyConcept"] = True
    except:
        pass

    nodes = []
    edges = []
    for node, data in G.nodes(data=True):
        nodes.append({"id": node, "data": data})
    for u, v, edge_data in G.edges(data=True):
        edges.append({
            "id": f"e-{u}-{v}", 
            "source": u, 
            "target": v, 
            "isSemantic": edge_data.get("type") == "semantic"
        })
        
    return {"nodes": nodes, "edges": edges}

@app.get("/sessions")
async def get_sessions(user_id: str = "default_user"):
    sessions = chat_db.get_sessions(user_id)
    return {"sessions": sessions}

@app.get("/sessions/{session_id}")
async def get_session_messages(session_id: str):
    session = chat_db.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    messages = chat_db.get_session_messages(session_id)
    return {"session": session, "messages": messages}

class SessionUpdateRequest(BaseModel):
    title: Optional[str] = None
    topic: Optional[str] = None

@app.patch("/sessions/{session_id}")
async def update_session(session_id: str, body: SessionUpdateRequest):
    session = chat_db.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    chat_db.update_session(session_id, title=body.title, topic=body.topic)
    return {"success": True}

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    session = chat_db.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    chat_db.delete_session(session_id)
    return {"success": True}

@app.delete("/all-data")
async def wipe_all(confirm: str = ""):
    if confirm != "yes_wipe_everything":
        raise HTTPException(400, "Pass ?confirm=yes_wipe_everything to confirm.")
    store.delete_all()
    return {"success": True, "message": "All data wiped."}

from fastapi.responses import FileResponse
import os

@app.get("/api/image")
async def serve_local_image(path: str):
    """Serves cropped PDF images (diagrams, tables) to the frontend."""
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Image not found on server")
    return FileResponse(path)





class VideoScriptRequest(BaseModel):
    topic: str
    doc_id: str
    user_id: str = "default_user"
    quality: str = "balanced"  # fast | balanced | premium

@app.post("/generate-video-script")
async def generate_video_script_endpoint(body: VideoScriptRequest):
    """Generate a structured scene-by-scene video script from document context."""
    if not body.topic.strip():
        raise HTTPException(400, "Topic cannot be empty")

    try:
        query_vec = embedder.embed(body.topic)
        results = store.hybrid_search(
            query_embedding=query_vec,
            query_text=body.topic,
            user_id=body.user_id,
            doc_ids=[body.doc_id],
            chunk_types=["text", "table", "page_image"],
            n_results=10,
        )

        all_docs_list = store.get_all_documents(body.user_id)
        all_docs_map = {d["document_id"]: d["name"] for d in all_docs_list} if all_docs_list else {}
        doc_name = all_docs_map.get(body.doc_id, "Document")


        scenes = generate_video_script(body.topic, results, llm)

        return {
            "success": True,
            "topic": body.topic,
            "doc_name": doc_name,
            "scenes": scenes,
            "scene_count": len(scenes),
            "estimated_duration": sum(s.get("duration", 7) for s in scenes),
        }
    except Exception as e:
        logger.error(f"Video script generation failed: {e}", exc_info=True)
        raise HTTPException(500, f"Script generation failed: {str(e)}")

class TTSRequest(BaseModel):
    text: str
    voice: str = "af_bella"
    speed: float = 1.0

@app.post("/api/tts")
def generate_tts(body: TTSRequest):
    """Generate TTS audio using Kokoro (or fallback)."""
    try:
        from generation.kokoro_tts import synthesize_speech
        audio_bytes = synthesize_speech(body.text, body.voice, body.speed)
        from fastapi.responses import Response
        return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception as e:
        logger.error(f"TTS failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


if __name__ == "__main__":
    logger.info("Starting CogniDocs AI Learning OS...")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)

# reload

@app.get("/api/image")
async def get_image(path: str):
    if not os.path.exists(path):
        raise HTTPException(404, "Image not found")
    return FileResponse(path)
