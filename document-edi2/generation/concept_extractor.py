import logging
from typing import List, Dict
from generation.cohere_llm import CohereLLM

logger = logging.getLogger(__name__)

class ConceptExtractor:
    def __init__(self, llm: CohereLLM):
        self.llm = llm

    def extract_concepts_for_section(self, section_title: str, combined_text: str) -> List[Dict]:
        """
        Uses the LLM to extract key academic/technical concepts from a section's text.
        """
        # Truncate text to fit context window comfortably (e.g. 3000 chars)
        prompt_text = combined_text[:3000]
        
        prompt = f"""
You are an expert educational AI. Analyze the following text from the section "{section_title}".
Extract the 3 to 6 most important core concepts, theories, or entities mentioned.

Return the result STRICTLY as a JSON list of objects with the following keys:
- "name": (string) The short name of the concept (e.g., "Cardinality", "Foreign Key")
- "summary": (string) A 1-2 sentence simple explanation of what this is.

Do not output any markdown code blocks (like ```json), just the raw JSON array.

Text:
{prompt_text}
"""
        try:
            # Reusing the existing ask method but forcing JSON structure
            response = self.llm.ask(prompt)
            # Basic cleanup of markdown wrappers if LLM still includes them
            clean_resp = response.replace("```json", "").replace("```", "").strip()
            
            import json
            concepts = json.loads(clean_resp)
            if not isinstance(concepts, list):
                return []
                
            valid_concepts = []
            for c in concepts:
                if isinstance(c, dict) and "name" in c and "summary" in c:
                    valid_concepts.append({
                        "name": str(c["name"]).title(),
                        "summary": str(c["summary"]),
                        "section": section_title
                    })
            return valid_concepts
            
        except Exception as e:
            logger.error(f"Concept extraction failed for section '{section_title}': {e}")
            return []
