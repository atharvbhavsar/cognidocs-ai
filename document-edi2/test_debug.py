import sys
import os
from pprint import pprint

sys.path.append(r'd:\edi2_final\document-edi2')

from ingestion.chroma_store import ChromaStore
from ingestion.image_embedder import ImageEmbedder

store = ChromaStore()
image_embedder = ImageEmbedder()

qv = "2iter and 3iter architecture"
clip_vec = image_embedder.embed_text(qv)

img_rs = store.search_images(
    query_clip_embedding=clip_vec,
    user_id="test_user", # wait, we need the actual user_id, but chroma_store filters by it.
    doc_ids=None,
    n_results=8,
)

print("CLIP Results:")
for i, res in enumerate(img_rs):
    print(f"{i+1}. Score: {res.get('score')} | Type: {res.get('chunk_type')} | Path: {res.get('image_path')} | Cap: {res.get('caption')}")

print("\n---")
# Let's get all images to see what they are
all_imgs = store.image_chunks_col.get(include=["documents", "metadatas"])
print(f"Total images in DB: {len(all_imgs.get('documents', []))}")

# Keyword search logic
EXPANSIONS = {
    "two-tier": ["2-tier", "client-server", "database tier", "client tier", "architecture"],
    "three-tier": ["3-tier", "application tier", "presentation tier", "database tier", "architecture"],
    "architecture": ["system design", "layers", "components", "modules", "flowchart", "two-tier", "three-tier", "tier"]
}
STOP_WORDS = {"and", "the", "are", "for", "with", "this", "that", "from", "page", "show", "image", "diagram", "figure", "illustration"}
text_terms = [t for t in qv.lower().split() if len(t) > 2 and t not in STOP_WORDS]
expanded_terms = list(text_terms)
for term in text_terms:
    for key, vals in EXPANSIONS.items():
        if key in term or term in key:
            expanded_terms.extend(vals)
expanded_terms = list(set(expanded_terms))

print(f"Expanded terms: {expanded_terms}")

keyword_images = []
for doc_text, meta in zip(all_imgs.get("documents", []), all_imgs.get("metadatas", [])):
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
        if ctype == "embedded_image":
            base_score = 0.55
        else:
            base_score = 0.20
        score = base_score + (hits * 0.12)
        keyword_images.append({
            "score": score,
            "hits": hits,
            "type": ctype,
            "path": meta.get("image_path"),
            "caption": meta.get("caption"),
            "section": meta.get("section_title")
        })

keyword_images = sorted(keyword_images, key=lambda x: x["score"], reverse=True)
print("\nKeyword Results:")
for i, res in enumerate(keyword_images[:10]):
    print(f"{i+1}. Score: {res['score']} (Hits: {res['hits']}) | Type: {res['type']} | Path: {res['path']} | Cap: {res['caption']} | Sec: {res['section']}")
