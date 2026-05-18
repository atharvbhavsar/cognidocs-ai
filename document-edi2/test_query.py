import sys
import os
os.environ["CHROMA_PERSIST_DIR"] = r"d:\edi2_final\document-edi2\chroma_db"
from ingestion.chroma_store import ChromaStore
from ingestion.embedder import Embedder

store = ChromaStore()
stats = store.get_stats()
print("Chroma Stats:", stats)

docs = store.get_all_documents("default_user")
print("Docs:", docs)

if docs:
    doc_id = docs[0]['document_id']
    emb = Embedder()
    vec = emb.embed("hello world")
    res = store.search(vec, "default_user", doc_ids=[doc_id], n_results=5)
    print(f"Search results for doc {doc_id}:", len(res))
    if res:
        print("First result keys:", res[0].keys())
        print("First result chunk_type:", res[0].get("chunk_type"))
