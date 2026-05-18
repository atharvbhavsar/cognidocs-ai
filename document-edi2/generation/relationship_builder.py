import logging
import numpy as np
from typing import List, Dict, Tuple
from ingestion.embedder import Embedder

logger = logging.getLogger(__name__)

def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot_product / (norm_a * norm_b))

class RelationshipBuilder:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder

    def build_relationships(self, concepts: List[Dict], threshold: float = 0.82) -> List[Dict]:
        """
        Creates semantic edges between concepts using vector similarity.
        Only highly related concepts (similarity > threshold) get an edge.
        """
        edges = []
        
        # 1. Embed all concepts (using name + summary for richer context)
        for c in concepts:
            text_to_embed = f"{c['name']}: {c['summary']}"
            c['embedding'] = self.embedder.embed(text_to_embed)

        # 2. Pairwise comparison
        n = len(concepts)
        for i in range(n):
            for j in range(i + 1, n):
                sim = cosine_similarity(concepts[i]['embedding'], concepts[j]['embedding'])
                
                # Boost similarity if they are in the same section
                if concepts[i].get('section') == concepts[j].get('section'):
                    sim += 0.05
                    
                if sim > threshold:
                    edges.append({
                        "id": f"e-{concepts[i]['name']}-{concepts[j]['name']}",
                        "source": concepts[i]['name'],
                        "target": concepts[j]['name'],
                        "weight": round(sim, 3),
                        "type": "semantic"
                    })
        
        # Cleanup large embeddings from concept dicts before returning
        for c in concepts:
            c.pop('embedding', None)
            
        logger.info(f"Built {len(edges)} semantic edges for {n} concepts.")
        return edges
