"""
chroma_store.py  (v2 — Multimodal)
------------------------------------
100% FREE local Vector Database using ChromaDB.
Stores multi-type chunks: text, table, page_image, embedded_image.

Data stored on disk at CHROMA_PERSIST_DIR (default: ./chroma_db)
No server required - runs in-process.
"""

import logging
import os
import json
import re
import uuid
from typing import List, Dict, Optional
from pathlib import Path

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

CHUNKS_COLLECTION = "edi2_chunks_v2"
IMAGE_CHUNKS_COLLECTION = "edi2_image_chunks_v2"
DOCS_COLLECTION = "edi2_documents_v2"


class ChromaStore:
    """Local persistent vector database using ChromaDB."""

    def __init__(self):
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        logger.info(f"Initializing ChromaDB at: {persist_dir}")

        self.client = chromadb.PersistentClient(path=persist_dir)

        self.chunks_col = self.client.get_or_create_collection(
            CHUNKS_COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )
        self.image_chunks_col = self.client.get_or_create_collection(
            IMAGE_CHUNKS_COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )
        self.docs_col = self.client.get_or_create_collection(DOCS_COLLECTION)

        logger.info("ChromaDB initialized successfully.")

    # ─── Documents ────────────────────────────────────────────────────────────

    def add_document(self, doc_id: str, name: str, user_id: str,
                     file_type: str, file_size: int, page_count: int):
        """Register a document in the metadata collection."""
        try:
            self.docs_col.upsert(
                ids=[doc_id],
                documents=[name],
                metadatas=[{
                    "document_id": doc_id,
                    "name": name,
                    "user_id": user_id,
                    "file_type": file_type,
                    "file_size": file_size,
                    "page_count": page_count,
                }],
            )
            logger.info(f"Document metadata saved: {name} ({doc_id})")
        except Exception as e:
            logger.error(f"Failed to save document metadata: {e}")

    def update_document_stats(self, doc_id: str, page_count: int, chunk_count: int):
        """Update page count and chunk count after ingestion completes."""
        try:
            existing = self.docs_col.get(ids=[doc_id], include=["metadatas", "documents"])
            if not existing["ids"]:
                return
            meta = existing["metadatas"][0]
            meta["page_count"] = page_count
            meta["chunk_count"] = chunk_count
            self.docs_col.upsert(
                ids=[doc_id],
                documents=existing["documents"],
                metadatas=[meta],
            )
            logger.info(f"Updated doc stats: {doc_id} pages={page_count} chunks={chunk_count}")
        except Exception as e:
            logger.error(f"Failed to update document stats: {e}")

    def update_document(self, doc_id: str, user_id: str, updates: Dict):
        """Generic document metadata update."""
        try:
            existing = self.docs_col.get(ids=[doc_id], include=["metadatas", "documents"])
            if not existing["ids"]:
                return
            meta = existing["metadatas"][0]
            if meta.get("user_id") != user_id:
                return
            meta.update(updates)
            self.docs_col.upsert(
                ids=[doc_id],
                documents=existing["documents"],
                metadatas=[meta],
            )
        except Exception as e:
            logger.error(f"Failed to update document metadata: {e}")

    def get_all_documents(self, user_id: str) -> List[Dict]:
        """Retrieve all documents for a user."""
        try:
            results = self.docs_col.get(
                where={"user_id": user_id},
                include=["metadatas"],
            )
            return results.get("metadatas", [])
        except Exception as e:
            logger.error(f"Failed to get documents: {e}")
            return []

    def delete_document(self, doc_id: str, user_id: str):
        """Delete a document and all its chunks."""
        try:
            # Delete all chunks belonging to this doc
            chunk_results = self.chunks_col.get(
                where={"$and": [{"user_id": user_id}, {"doc_id": doc_id}]},
                include=["metadatas"],
            )
            chunk_ids = chunk_results.get("ids", [])
            if chunk_ids:
                self.chunks_col.delete(ids=chunk_ids)

            # Delete all image chunks belonging to this doc
            img_chunk_results = self.image_chunks_col.get(
                where={"$and": [{"user_id": user_id}, {"doc_id": doc_id}]},
                include=["metadatas"],
            )
            img_chunk_ids = img_chunk_results.get("ids", [])
            if img_chunk_ids:
                self.image_chunks_col.delete(ids=img_chunk_ids)

            # Delete document metadata
            self.docs_col.delete(ids=[doc_id])
            logger.info(f"Deleted document {doc_id} and {len(chunk_ids)} chunks, {len(img_chunk_ids)} image chunks.")
        except Exception as e:
            logger.error(f"Failed to delete document {doc_id}: {e}")

    # ─── Chunks ───────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[Dict]):
        """
        Store multi-type chunks. Each chunk must include:
        id, doc_id, user_id, text, embedding, page_number, chunk_type,
        image_path, caption, section_title, keywords, table_headers,
        table_title, diagram_type, figure_label.
        """
        if not chunks:
            return

        ids, embeddings, documents, metadatas = [], [], [], []

        for chunk in chunks:
            ids.append(chunk["id"])
            embeddings.append(chunk["embedding"])
            documents.append(chunk["text"])
            metadatas.append({
                "doc_id":        chunk["doc_id"],
                "user_id":       chunk["user_id"],
                "page_number":   chunk.get("page_number", 1),
                "chunk_type":    chunk.get("chunk_type", "text"),
                "image_path":    chunk.get("image_path") or "",
                "caption":       chunk.get("caption") or "",
                "figure_label":  chunk.get("figure_label") or "",
                "section_title": chunk.get("section_title") or "",
                "keywords":      chunk.get("keywords") or "",
                "table_headers": chunk.get("table_headers") or "",
                "table_title":   chunk.get("table_title") or "",
                "diagram_type":  chunk.get("diagram_type") or "",
                "layout_context": chunk.get("layout_context") or "",
            })

        try:
            batch_size = 500
            for i in range(0, len(ids), batch_size):
                self.chunks_col.add(
                    ids=ids[i:i+batch_size],
                    embeddings=embeddings[i:i+batch_size],
                    documents=documents[i:i+batch_size],
                    metadatas=metadatas[i:i+batch_size],
                )
            logger.info(f"Stored {len(chunks)} chunks in ChromaDB.")
        except Exception as e:
            logger.error(f"Failed to store chunks: {e}")

    def add_image_chunks(self, chunks: List[Dict]):
        """Store image chunks with 512-dim CLIP vectors."""
        if not chunks:
            return
        ids, embeddings, documents, metadatas = [], [], [], []
        for chunk in chunks:
            ids.append(chunk["id"])
            embeddings.append(chunk["embedding"])  # This is the 512-dim CLIP vector
            documents.append(chunk["text"])
            metadatas.append({
                "doc_id": chunk["doc_id"],
                "user_id": chunk["user_id"],
                "page_number": chunk.get("page_number", 1),
                "chunk_type": chunk.get("chunk_type", "image"),
                "image_path": chunk.get("image_path") or "",
                "caption": chunk.get("caption") or "",
                "figure_label": chunk.get("figure_label") or "",
                "gemini_caption": chunk.get("gemini_caption") or "",  # Gemini Vision at ingestion
                "llava_caption": chunk.get("llava_caption") or "",
                "bbox": str(chunk.get("bbox") or ""),  # stored as string "[x0,y0,x1,y1]"
            })
        try:
            batch_size = 500
            for i in range(0, len(ids), batch_size):
                self.image_chunks_col.add(
                    ids=ids[i:i+batch_size],
                    embeddings=embeddings[i:i+batch_size],
                    documents=documents[i:i+batch_size],
                    metadatas=metadatas[i:i+batch_size],
                )
            logger.info(f"Stored {len(chunks)} IMAGE chunks in ChromaDB.")
        except Exception as e:
            logger.error(f"Failed to store image chunks: {e}")

    def search(self, query_embedding: List[float], user_id: str,
               doc_ids: Optional[List[str]] = None,
               chunk_types: Optional[List[str]] = None,
               n_results: int = 12) -> List[Dict]:
        """
        Semantic search across chunks.
        - filter by user_id (required)
        - optionally filter by doc_ids
        - optionally filter by chunk_types (e.g. ["table", "text"])
        """
        try:
            total = self.chunks_col.count()
            if total == 0:
                return []

            # Build where filter
            conditions = [{"user_id": user_id}]

            if doc_ids and len(doc_ids) == 1:
                conditions.append({"doc_id": doc_ids[0]})
            elif doc_ids and len(doc_ids) > 1:
                conditions.append({"doc_id": {"$in": doc_ids}})

            if chunk_types and len(chunk_types) == 1:
                conditions.append({"chunk_type": chunk_types[0]})
            elif chunk_types and len(chunk_types) > 1:
                conditions.append({"chunk_type": {"$in": chunk_types}})

            where_filter = {"$and": conditions} if len(conditions) > 1 else conditions[0]

            results = self.chunks_col.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, total),
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )

            chunks = []
            docs_list = results.get("documents", [[]])[0]
            metas_list = results.get("metadatas", [[]])[0]
            dists_list = results.get("distances", [[]])[0]

            for text, meta, dist in zip(docs_list, metas_list, dists_list):
                score = max(0.0, 1.0 - dist)
                chunks.append({
                    "text":          text,
                    "doc_id":        meta.get("doc_id"),
                    "user_id":       meta.get("user_id"),
                    "page_number":   meta.get("page_number", 1),
                    "chunk_type":    meta.get("chunk_type", "text"),
                    "image_path":    meta.get("image_path") or None,
                    "caption":       meta.get("caption") or None,
                    "figure_label":  meta.get("figure_label") or None,
                    "section_title": meta.get("section_title") or "",
                    "keywords":      meta.get("keywords") or "",
                    "table_headers": meta.get("table_headers") or "",
                    "table_title":   meta.get("table_title") or "",
                    "diagram_type":  meta.get("diagram_type") or "",
                    "score":         round(score, 4),
                })

            return sorted(chunks, key=lambda x: x["score"], reverse=True)

        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    def hybrid_search(self, query_embedding: List[float], query_text: str,
                      user_id: str,
                      doc_ids: Optional[List[str]] = None,
                      chunk_types: Optional[List[str]] = None,
                      n_results: int = 10) -> List[Dict]:
        """
        Hybrid retrieval: vector similarity + keyword metadata boosting.
        
        Returns chunks ranked by combined score:
          - base:    cosine similarity  (0.0 – 1.0)
          - bonus:   keyword hit in section_title / caption / keywords / table_headers
        """
        # 1. Vector search
        base_results = self.search(
            query_embedding=query_embedding,
            user_id=user_id,
            doc_ids=doc_ids,
            chunk_types=chunk_types,
            n_results=n_results,
        )
        if not base_results:
            return []

        # 2. Build query terms for keyword boosting
        query_lower = query_text.lower()
        query_terms = set(re.findall(r'[a-z][a-z0-9]{2,}', query_lower))
        stop = {"the","a","an","is","in","on","of","to","and","or","for",
                "with","this","that","from","are","was","were","be","it"}
        query_terms -= stop

        # 3. Boost score for keyword/metadata matches
        boosted = []
        for c in base_results:
            bonus = 0.0
            fields_to_check = [
                c.get("section_title", ""),
                c.get("caption", ""),
                c.get("keywords", ""),
                c.get("table_headers", ""),
                c.get("table_title", ""),
                c.get("diagram_type", ""),
                c.get("figure_label", ""),
            ]
            combined_meta = " ".join(f for f in fields_to_check if f).lower()
            meta_terms = set(re.findall(r'[a-z][a-z0-9]{2,}', combined_meta))
            hits = len(query_terms & meta_terms)
            if hits:
                bonus = min(0.20, hits * 0.05)   # up to +0.20 for keyword hits

            c = dict(c)
            c["score"] = round(min(1.0, c["score"] + bonus), 4)
            c["keyword_hits"] = hits
            boosted.append(c)

        return sorted(boosted, key=lambda x: x["score"], reverse=True)

    def search_by_type(self, query_embedding: List[float], user_id: str,
                       chunk_type: str,
                       doc_ids: Optional[List[str]] = None,
                       n_results: int = 8) -> List[Dict]:
        """Convenience: search only a specific chunk type."""
        return self.search(
            query_embedding=query_embedding,
            user_id=user_id,
            doc_ids=doc_ids,
            chunk_types=[chunk_type],
            n_results=n_results,
        )

    def search_images(self, query_clip_embedding: List[float], user_id: str,
                      doc_ids: Optional[List[str]] = None,
                      n_results: int = 8) -> List[Dict]:
        """Search the IMAGE collection using a 512-dim CLIP embedding."""
        try:
            total = self.image_chunks_col.count()
            if total == 0:
                return []

            conditions = [{"user_id": user_id}]
            if doc_ids and len(doc_ids) == 1:
                conditions.append({"doc_id": doc_ids[0]})
            elif doc_ids and len(doc_ids) > 1:
                conditions.append({"doc_id": {"$in": doc_ids}})

            where_filter = {"$and": conditions} if len(conditions) > 1 else conditions[0]

            results = self.image_chunks_col.query(
                query_embeddings=[query_clip_embedding],
                n_results=min(n_results, total),
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )

            chunks = []
            docs_list = results.get("documents", [[]])[0]
            metas_list = results.get("metadatas", [[]])[0]
            dists_list = results.get("distances", [[]])[0]

            for text, meta, dist in zip(docs_list, metas_list, dists_list):
                score = max(0.0, 1.0 - dist)
                # Parse bbox back from stored string "[x0,y0,x1,y1]"
                bbox_raw = meta.get("bbox") or ""
                bbox = None
                if bbox_raw and bbox_raw.startswith("["):
                    try:
                        import ast
                        bbox = ast.literal_eval(bbox_raw)
                    except Exception:
                        bbox = None
                chunks.append({
                    "text": text,
                    "doc_id": meta.get("doc_id"),
                    "user_id": meta.get("user_id"),
                    "page_number": meta.get("page_number", 1),
                    "chunk_type": meta.get("chunk_type", "image"),
                    "image_path": meta.get("image_path") or None,
                    "caption": meta.get("caption") or None,
                    "figure_label": meta.get("figure_label") or None,
                    "gemini_caption": meta.get("gemini_caption") or None,
                    "llava_caption": meta.get("llava_caption") or None,
                    "bbox": bbox,
                    "score": round(score, 4),
                })
            return sorted(chunks, key=lambda x: x["score"], reverse=True)
        except Exception as e:
            logger.error(f"Image Search failed: {e}")
            return []

    def get_image_by_figure_label(self, figure_label: str, user_id: str,
                                  doc_ids: Optional[List[str]] = None) -> List[Dict]:
        """
        TIER-1: Exact figure label match — pure DB lookup, zero AI cost.
        When user asks for 'fig 7', this returns it directly and instantly.
        """
        try:
            total = self.image_chunks_col.count()
            if total == 0:
                return []

            # Build where filter with exact figure_label match
            conditions = [
                {"user_id": user_id},
                {"figure_label": figure_label},
            ]
            if doc_ids and len(doc_ids) == 1:
                conditions.append({"doc_id": doc_ids[0]})
            elif doc_ids and len(doc_ids) > 1:
                conditions.append({"doc_id": {"$in": doc_ids}})

            where_filter = {"$and": conditions}

            results = self.image_chunks_col.get(
                where=where_filter,
                include=["documents", "metadatas"],
            )

            chunks = []
            for text, meta in zip(results.get("documents") or [], results.get("metadatas") or []):
                chunks.append({
                    "text": text,
                    "doc_id": meta.get("doc_id"),
                    "user_id": meta.get("user_id"),
                    "page_number": meta.get("page_number", 1),
                    "chunk_type": meta.get("chunk_type", "embedded_image"),
                    "image_path": meta.get("image_path") or None,
                    "caption": meta.get("caption") or None,
                    "figure_label": meta.get("figure_label") or None,
                    "score": 1.0,  # perfect score — exact match
                })
            logger.info(f"  [TIER-1] Exact label '{figure_label}' → {len(chunks)} result(s)")
            return chunks
        except Exception as e:
            logger.error(f"get_image_by_figure_label failed: {e}")
            return []

    def get_image_chunks_by_pages(self, pages: List[int], user_id: str,
                                  doc_ids: Optional[List[str]] = None) -> List[Dict]:
        """
        Directly fetch image chunks from specific page numbers.
        This is a last-resort fallback when CLIP search returns nothing.
        Returns chunks sorted by page number.
        """
        try:
            total = self.image_chunks_col.count()
            if total == 0:
                return []

            # Build where filter
            conditions = [{"user_id": user_id}]
            if doc_ids and len(doc_ids) == 1:
                conditions.append({"doc_id": doc_ids[0]})
            elif doc_ids and len(doc_ids) > 1:
                conditions.append({"doc_id": {"$in": doc_ids}})

            # Add page filter - OR across pages
            if len(pages) == 1:
                conditions.append({"page_number": pages[0]})
            elif len(pages) > 1:
                conditions.append({"page_number": {"$in": pages}})

            where_filter = {"$and": conditions} if len(conditions) > 1 else conditions[0]

            results = self.image_chunks_col.get(
                where=where_filter,
                include=["documents", "metadatas"],
            )

            chunks = []
            docs_list = results.get("documents") or []
            metas_list = results.get("metadatas") or []

            for text, meta in zip(docs_list, metas_list):
                chunks.append({
                    "text": text,
                    "doc_id": meta.get("doc_id"),
                    "user_id": meta.get("user_id"),
                    "page_number": meta.get("page_number", 1),
                    "chunk_type": meta.get("chunk_type", "embedded_image"),
                    "image_path": meta.get("image_path") or None,
                    "caption": meta.get("caption") or None,
                    "figure_label": meta.get("figure_label") or None,
                    "score": 0.5,  # Default score for direct page lookup
                })
            logger.info(f"  [PAGE LOOKUP] Found {len(chunks)} image chunks from pages {pages}")
            return chunks
        except Exception as e:
            logger.error(f"get_image_chunks_by_pages failed: {e}")
            return []

    def delete_all(self):
        """Wipe all data (use with caution)."""
        try:
            self.client.delete_collection(CHUNKS_COLLECTION)
            self.client.delete_collection(IMAGE_CHUNKS_COLLECTION)
            self.client.delete_collection(DOCS_COLLECTION)
            self.chunks_col = self.client.get_or_create_collection(
                CHUNKS_COLLECTION, metadata={"hnsw:space": "cosine"}
            )
            self.image_chunks_col = self.client.get_or_create_collection(
                IMAGE_CHUNKS_COLLECTION, metadata={"hnsw:space": "cosine"}
            )
            self.docs_col = self.client.get_or_create_collection(DOCS_COLLECTION)
            logger.warning("All data wiped from ChromaDB.")
        except Exception as e:
            logger.error(f"Failed to wipe data: {e}")

    def get_stats(self) -> Dict:
        return {
            "total_chunks": self.chunks_col.count(),
            "total_images": self.image_chunks_col.count(),
            "total_documents": self.docs_col.count(),
        }
