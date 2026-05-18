import logging
import json
import os
from typing import Dict, List
from ingestion.chroma_store import ChromaStore
from generation.cohere_llm import CohereLLM
from ingestion.embedder import Embedder
from generation.concept_extractor import ConceptExtractor
from generation.relationship_builder import RelationshipBuilder
import concurrent.futures
logger = logging.getLogger(__name__)

class MindmapGenerator:
    def __init__(self, store: ChromaStore, llm: CohereLLM, embedder: Embedder, redis_client=None):
        self.store = store
        self.extractor = ConceptExtractor(llm)
        self.builder = RelationshipBuilder(embedder)
        self.redis = redis_client

    def generate_graph(self, doc_id: str, user_id: str, progress_key: str = None) -> Dict:
        """
        Orchestrates extracting concepts from a document and building a semantic graph.
        Returns JSON formatted for React Flow.
        """
        logger.info(f"Generating Knowledge Graph for doc_id: {doc_id}")
        
        # 1. Fetch all chunks for this document
        all_chunks = self.store.search(
            query_embedding=[0.0] * 384, # Dummy query, we just want everything
            user_id=user_id,
            doc_ids=[doc_id],
            n_results=1000  # Hack to get all chunks
        )
        
        if not all_chunks:
            return {"nodes": [], "edges": [], "chapters": []}

        # 2. Group by section_title
        sections = {}
        images_and_tables = []
        for c in all_chunks:
            sec = c.get('section_title') or "General"
            
            # Keep diagrams and tables separate to link them to concepts
            if c.get("chunk_type") in ["table", "page_image", "embedded_image"]:
                images_and_tables.append(c)
                continue
                
            if sec not in sections:
                sections[sec] = []
            sections[sec].append(c.get('text', ''))

        # 3. Extract Hierarchy (Chapters/Topics) INSTANTLY without LLM
        all_concepts = []
        
        # Filter sections that are substantial enough
        for section_title, texts in sections.items():
            combined_text = "\n".join(texts)
            if len(combined_text) > 200:
                all_concepts.append({
                    "name": section_title,
                    "summary": combined_text[:150] + "...",
                    "section": section_title
                })
                
        if self.redis and progress_key:
            self.redis.set(progress_key, json.dumps({"status": "generating", "progress": 50}))

        # 4. Build Linear/Hierarchical Relationships (Skip O(n^2) embedding comparisons)
        edges = []
        for i in range(len(all_concepts) - 1):
            edges.append({
                "id": f"e-{all_concepts[i]['name']}-{all_concepts[i+1]['name']}",
                "source": all_concepts[i]['name'],
                "target": all_concepts[i+1]['name'],
                "type": "smoothstep",
                "animated": True,
                "style": {"stroke": "#8b5cf6", "strokeDasharray": "5,5"}
            })
            
        if self.redis and progress_key:
            self.redis.set(progress_key, json.dumps({"status": "generating", "progress": 85}))

        # 5. Format for React Flow
        react_nodes = []
        x_offset = 0
        y_offset = 0
        
        # Create Concept Nodes
        for c in all_concepts:
            node_id = c["name"]
            react_nodes.append({
                "id": node_id,
                "type": "customNode",
                "position": {"x": x_offset, "y": y_offset},
                "data": {
                    "label": c["name"],
                    "summary": c["summary"],
                    "section": c["section"],
                    "nodeType": "concept"
                }
            })
            x_offset += 250
            if x_offset > 1000:
                x_offset = 0
                y_offset += 150

        # Create Diagram/Table Nodes and link to matching concepts
        for item in images_and_tables:
            item_type = "diagram" if "image" in item.get("chunk_type", "") else "table"
            label = item.get("diagram_type") or item.get("table_title") or item.get("caption") or f"Unnamed {item_type}"
            node_id = f"{item_type}_{item.get('id', '')}"
            
            # Find closest chapter based on section_title
            related_concept = None
            item_section = item.get("section_title")
            for c in all_concepts:
                if c["section"] == item_section:
                    related_concept = c["name"]
                    break
            
            react_nodes.append({
                "id": node_id,
                "type": "customNode",
                "position": {"x": x_offset, "y": y_offset},
                "data": {
                    "label": label,
                    "summary": item.get("text", "")[:100] + "...",
                    "nodeType": item_type,
                    "imagePath": item.get("image_path")
                }
            })
            
            x_offset += 250
            if x_offset > 1000:
                x_offset = 0
                y_offset += 150
                
            if related_concept:
                edges.append({
                    "id": f"e-{node_id}-{related_concept}",
                    "source": related_concept,
                    "target": node_id,
                    "type": "smoothstep",
                    "animated": True,
                    "style": {"stroke": "#8b5cf6", "strokeDasharray": "5,5"}
                })

        # Format edges for React flow
        react_edges = []
        for e in edges:
            if "type" in e and e["type"] == "smoothstep":
                react_edges.append(e) # Diagram edges
            else:
                react_edges.append({
                    "id": e["id"],
                    "source": e["source"],
                    "target": e["target"],
                    "animated": False,
                    "label": str(e.get("weight", "")),
                    "style": {"stroke": "#9ca3af"}
                })

        # Extract Chapters for Sidebar
        chapters = list(sections.keys())

        return {
            "nodes": react_nodes,
            "edges": react_edges,
            "chapters": chapters
        }

