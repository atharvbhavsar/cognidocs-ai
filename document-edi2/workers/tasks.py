from __future__ import annotations

import logging
from typing import Dict, List, Any
import os

from celery import chain, group

from workers.celery_app import celery_app
from ingestion.ocr_parser import parse_pdf_page_range
from ingestion.chunker import chunk_pages
from ingestion.embedder import Embedder
from ingestion.image_embedder import ImageEmbedder
from ingestion.chroma_store import ChromaStore
from generation.cohere_llm import CohereLLM
from generation.mindmap_generator import MindmapGenerator
import json
import redis

logger = logging.getLogger(__name__)

# Lazy loaded singletons for workers
_embedder = None
_image_embedder = None
_store = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder

def get_image_embedder():
    global _image_embedder
    if _image_embedder is None:
        _image_embedder = ImageEmbedder()
    return _image_embedder

def get_store():
    global _store
    if _store is None:
        _store = ChromaStore()
    return _store

_llm = None
def get_llm():
    global _llm
    if _llm is None:
        _llm = CohereLLM()
    return _llm

_redis_client = None
def get_redis():
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.Redis(host='localhost', port=6379, db=0)
    return _redis_client

@celery_app.task(name="workers.tasks.ocr_worker", bind=True)
def ocr_worker(self, payload: Dict) -> Dict:
    """Phase 1/3: Processes OCR and multimodal extraction for a specific page range."""
    doc_id = payload["doc_id"]
    pdf_path = os.path.join(os.getenv("UPLOAD_DIR", "./data/uploads"), payload["filename"])
    rng = payload["page_range"]
    
    logger.info(f"Worker OCR for {doc_id} pages {rng['start']}-{rng['end']}")
    pages = parse_pdf_page_range(pdf_path, doc_id, rng["start"], rng["end"])
    
    # We pass the parsed pages down the pipeline
    payload["pages"] = pages
    return payload


@celery_app.task(name="workers.tasks.chunking_worker")
def chunking_worker(payload: Dict) -> Dict:
    """Phase 8: Semantic/hierarchical chunk creation."""
    doc_id = payload["doc_id"]
    user_id = payload["user_id"]
    pages = payload.pop("pages", [])
    
    logger.info(f"Worker Chunking for {doc_id} with {len(pages)} pages")
    chunks = chunk_pages(pages, doc_id=doc_id, user_id=user_id)
    payload["chunks"] = chunks
    return payload


@celery_app.task(name="workers.tasks.image_worker")
def image_worker(payload: Dict) -> Dict:
    """Phase 6/7: Process images via CLIP and optionally Gemini/Qwen2-VL."""
    chunks = payload.get("chunks", [])
    doc_id = payload["doc_id"]
    
    image_chunks = [c for c in chunks if c["chunk_type"] in ["page_image", "embedded_image"]]
    logger.info(f"Worker Image Processing for {doc_id} ({len(image_chunks)} images)")
    
    if image_chunks:
        img_embedder = get_image_embedder()
        PAGE_IMAGE_DIR = os.getenv("PAGE_IMAGE_DIR", "./data/page_images")
        EMBED_IMAGE_DIR = os.getenv("EMBED_IMAGE_DIR", "./data/embedded_images")
        
        for chunk in image_chunks:
            img_filename = chunk["image_path"]
            abs_path = os.path.join(
                PAGE_IMAGE_DIR if chunk["chunk_type"] == "page_image" else EMBED_IMAGE_DIR,
                img_filename
            )
            # Generating CLIP embedding
            chunk["embedding"] = img_embedder.embed_image(abs_path)
    
    return payload


@celery_app.task(name="workers.tasks.embedding_worker")
def embedding_worker(payload: Dict) -> Dict:
    """Phase 9/10: Batched BGE embedding generation & ChromaDB indexing."""
    chunks = payload.get("chunks", [])
    doc_id = payload["doc_id"]
    
    text_chunks = [c for c in chunks if c["chunk_type"] not in ["page_image", "embedded_image"]]
    image_chunks = [c for c in chunks if c["chunk_type"] in ["page_image", "embedded_image"]]
    
    logger.info(f"Worker Embedding for {doc_id} ({len(text_chunks)} text chunks)")
    if text_chunks:
        embedder = get_embedder()
        texts = [c["text"] for c in text_chunks]
        # Batch embedding (size=32 usually handled inside embed_batch)
        embeddings = embedder.embed_batch(texts)
        for chunk, emb in zip(text_chunks, embeddings):
            chunk["embedding"] = emb
            
    # Index into ChromaDB
    store = get_store()
    if text_chunks:
        store.add_chunks(text_chunks)
    if image_chunks:
        store.add_image_chunks(image_chunks)
        
    payload["status"] = "indexed"
    del payload["chunks"] # don't return massive data via broker
    return payload


def _split_page_ranges(total_pages: int, workers: int = 4) -> List[Dict]:
    workers = max(1, workers)
    chunk_size = max(1, (total_pages + workers - 1) // workers)
    ranges: List[Dict] = []
    start = 1
    while start <= total_pages:
        end = min(total_pages, start + chunk_size - 1)
        ranges.append({"start": start, "end": end})
        start = end + 1
    return ranges


@celery_app.task(name="workers.tasks.enqueue_ingestion_pipeline")
def enqueue_ingestion_pipeline(doc_id: str, filename: str, total_pages: int, user_id: str = "default_user") -> Dict:
    """Distribute ingestion across worker queues in parallel page ranges."""
    ranges = _split_page_ranges(total_pages=total_pages, workers=4)

    # We map a chain of tasks for each page range
    # chain: OCR -> Chunking -> Image -> Embedding
    workflows = []
    for page_range in ranges:
        payload = {
            "doc_id": doc_id,
            "filename": filename,
            "user_id": user_id,
            "page_range": page_range,
        }
        
        pipeline = chain(
            ocr_worker.s(payload),
            chunking_worker.s(),
            image_worker.s(),
            embedding_worker.s()
        )
        workflows.append(pipeline)

    async_result = group(workflows).apply_async()
    return {
        "doc_id": doc_id,
        "status": "queued",
        "task_group_id": async_result.id,
        "ranges": ranges,
    }


@celery_app.task(name="workers.tasks.generate_knowledge_graph_task")
def generate_knowledge_graph_task(doc_id: str, user_id: str) -> Dict:
    """Async background task to extract semantic graph and save to Redis."""
    logger.info(f"Starting async graph generation for doc {doc_id}")
    try:
        # Cache key
        r = get_redis()
        cache_key = f"graph:{user_id}:{doc_id}"
        progress_key = f"graph_progress:{user_id}:{doc_id}"
        
        # Build it
        store = get_store()
        embedder = get_embedder()
        llm = get_llm()
        generator = MindmapGenerator(store=store, llm=llm, embedder=embedder, redis_client=r)
        
        # Mark as generating initially
        r.set(progress_key, json.dumps({"status": "generating", "progress": 0}))
        
        graph_data = generator.generate_graph(doc_id=doc_id, user_id=user_id, progress_key=progress_key)
        
        # Save to Redis
        r.set(cache_key, json.dumps(graph_data))
        # Clear progress key when done
        r.delete(progress_key)
        
        # Mark document as having a graph
        store.update_document(doc_id=doc_id, user_id=user_id, updates={"has_graph": True})
        
        logger.info(f"Graph generated successfully for {doc_id}")
        return {"status": "success", "doc_id": doc_id}
    except Exception as e:
        logger.error(f"Graph generation failed for {doc_id}: {e}", exc_info=True)
        try:
            r = get_redis()
            progress_key = f"graph_progress:{user_id}:{doc_id}"
            cache_key = f"graph:{user_id}:{doc_id}"
            error_data = {"status": "error", "error": str(e)}
            # Clear progress to stop "0%" polling
            r.delete(progress_key)
            # Write error to cache key
            r.set(cache_key, json.dumps(error_data))
        except Exception as redis_e:
            logger.error(f"Failed to record error to Redis: {redis_e}")
            
        return {"status": "error", "error": str(e)}
