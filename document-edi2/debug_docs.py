#!/usr/bin/env python3
import sys
sys.path.insert(0, '.')
from ingestion.chroma_store import ChromaStore

store = ChromaStore()
docs = store.get_all_documents('default_user')
print("\n=== Stored Documents ===")
for d in docs:
    print(f"ID: {d.get('document_id')}")
    print(f"Name: {d.get('name')}")
    print(f"Pages: {d.get('page_count')}")
    print("---")
