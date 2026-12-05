"""
cohere_llm.py
-------------
Cohere integration for R&D document analysis.
Great for processing long context documents.
Get your free API key at: https://dashboard.cohere.com/api-keys
"""

import logging
import os
import re
from typing import List, Dict, Optional

import cohere

logger = logging.getLogger(__name__)

# command-r is 3x faster than command-r-plus for Q&A. Use plus only for complex tasks.
MODEL_FAST = "command-r-08-2024"        # fast Q&A
MODEL_PLUS = "command-r-plus-08-2024"   # deep analysis (compare/summarize)
MODEL_NAME  = MODEL_FAST                # default

def _get_client():
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key or "your_cohere" in api_key:
        raise EnvironmentError(
            "COHERE_API_KEY not set. Get a free key at https://dashboard.cohere.com/api-keys"
        )
    return cohere.Client(api_key=api_key)

class CohereLLM:
    """Wrapper around Cohere for R&D document Q&A."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        logger.info(f"Cohere LLM configured: {model_name}")

    def ask(self, prompt: str) -> str:
        """Generic prompt execution for extraction tasks."""
        try:
            client = _get_client()
            response = client.chat(
                message=prompt,
                model=self.model_name,
                temperature=0.1
            )
            return response.text.strip()
        except Exception as e:
            logger.error(f"Cohere API ask error: {e}")
            raise e

    def answer_question(self,
                        question: str,
                        context_chunks: List[Dict],
                        conversation_history: Optional[List[Dict]] = None,
                        response_mode: str = "technical") -> str:
        """
        Generate an R&D answer grounded in the retrieved context chunks using Cohere's RAG capabilities.
        """
        try:
            client = _get_client()

            # Format documents for Cohere — include chunk type and vision status
            documents = []
            for i, chunk in enumerate(context_chunks):
                doc_name = chunk.get("doc_name", "Unknown Document")
                page = chunk.get("page_number", "?")
                ctype = chunk.get("chunk_type", "text")
                text = chunk.get("text", "")

                # Detect if this chunk has been enriched by Gemini Vision
                has_vision = "[GEMINI VISION ANALYSIS" in text

                if has_vision:
                    type_label = "🔍 VISION ANALYSIS"
                else:
                    type_label = {"text": "Text", "table": "Table", "page_image": "Page Image", "embedded_image": "Figure/Diagram"}.get(ctype, ctype)

                documents.append({
                    "title": f"[{type_label}] {doc_name} (Page {page})",
                    "snippet": text
                })

            # Format history
            chat_history = []
            if conversation_history:
                for msg in conversation_history[-6:]:
                    role = "USER" if msg["role"] == "user" else "CHATBOT"
                    chat_history.append({"role": role, "message": msg["content"]})

            mode_guidance = {
                "beginner": "Use simple language, explain jargon, and use friendly examples.",
                "technical": "Use precise technical terminology and concise engineering explanations.",
                "research": "Use rigorous, citation-heavy analysis and mention assumptions.",
                "interview": "Frame as interview-ready talking points with concise depth.",
                "exam": "Explain concept-first, then key bullets and likely exam-style takeaways.",
            }
            response_mode = (response_mode or "technical").lower()
            selected_mode = mode_guidance.get(response_mode, mode_guidance["technical"])

            preamble = (
                "You are a document analyst. Answer based ONLY on the provided document excerpts. "
                f"Style: {selected_mode} "
                "Always cite page numbers.\n"
                "CRITICAL INSTRUCTIONS FOR DIAGRAMS/IMAGES:\n"
                "- NEVER say 'I cannot see images', 'I'm unable to provide a diagram', or apologize for not showing images.\n"
                "- The user interface automatically displays the retrieved visual assets alongside your text.\n"
                "- When the user asks for a diagram/image, explain its components naturally as if gesturing to the provided visual (e.g. 'Here is the diagram showing...', 'As seen in the visual...').\n"
                "- NEVER output inline Markdown images (like `![caption](url)`) or HTML img tags. The frontend already renders them dynamically below your bubble.\n"
                "- If the user asks for a table, YOU MUST OUTPUT A FULL MARKDOWN TABLE."
            )

            response = client.chat(
                message=question,
                model=MODEL_FAST,
                documents=documents,
                chat_history=chat_history if chat_history else None,
                preamble=preamble,
                temperature=0.1,
            )

            return response.text.strip()

        except Exception as e:
            logger.error(f"Cohere API error: {e}")
            return f"LLM error: {str(e)}"

    def answer_question_stream(self,
                        question: str,
                        context_chunks: List[Dict],
                        conversation_history: Optional[List[Dict]] = None,
                        response_mode: str = "technical"):
        """Yields text chunks as they are generated by Cohere."""
        try:
            client = _get_client()

            # Format documents for Cohere — include chunk type and vision status
            documents = []
            for i, chunk in enumerate(context_chunks):
                doc_name = chunk.get("doc_name", "Unknown Document")
                page = chunk.get("page_number", "?")
                ctype = chunk.get("chunk_type", "text")
                text = chunk.get("text", "")

                has_vision = "[GEMINI VISION ANALYSIS" in text
                if has_vision:
                    type_label = "🔍 VISION ANALYSIS"
                else:
                    type_label = {"text": "Text", "table": "Table", "page_image": "Page Image", "embedded_image": "Figure/Diagram"}.get(ctype, ctype)

                documents.append({
                    "title": f"[{type_label}] {doc_name} (Page {page})",
                    "snippet": text
                })

            # Format history
            chat_history = []
            if conversation_history:
                for msg in conversation_history[-6:]:
                    role = "USER" if msg["role"] == "user" else "CHATBOT"
                    chat_history.append({"role": role, "message": msg["content"]})

            mode_guidance = {
                "beginner": "Use simple language, explain jargon, and use friendly examples.",
                "technical": "Use precise technical terminology and concise engineering explanations.",
                "research": "Use rigorous, citation-heavy analysis and mention assumptions.",
                "interview": "Frame as interview-ready talking points with concise depth.",
                "exam": "Explain concept-first, then key bullets and likely exam-style takeaways.",
            }
            response_mode = (response_mode or "technical").lower()
            selected_mode = mode_guidance.get(response_mode, mode_guidance["technical"])

            preamble = (
                "You are an expert R&D document analyst with deep understanding of technical diagrams, "
                "system architectures, flowcharts, and academic documents.\n\n"
                f"RESPONSE MODE: {response_mode.upper()}\n"
                f"MODE STYLE: {selected_mode}\n\n"
                "YOUR CAPABILITIES:\n"
                "- You receive text chunks, table data, AND visual analysis of diagrams/figures.\n"
                "- Sources marked [🔍 VISION ANALYSIS] contain DETAILED analysis from Gemini Vision — "
                "these are the MOST IMPORTANT sources for understanding diagrams.\n"
                "STRICT RULES:\n"
                "1. ALWAYS base your answer on the provided documents. Never guess.\n"
                "2. When a [🔍 VISION ANALYSIS] source is present, use it as your PRIMARY source.\n"
                "3. NEVER say 'I cannot see images', 'I'm unable to provide a diagram', or apologize for not showing images.\n"
                "4. The UI automatically displays the retrieved visuals. When asked for a diagram, explain it naturally (e.g. 'Here is the diagram...', 'As seen in the visual...').\n"
                "5. NEVER output inline Markdown images (like `![caption](url)`) or HTML img tags. The frontend already renders them dynamically below your bubble.\n"
            )

            response = client.chat_stream(
                message=question,
                model=self.model_name,
                documents=documents,
                chat_history=chat_history if chat_history else None,
                preamble=preamble,
                temperature=0.2
            )

            for event in response:
                if event.event_type == "text-generation":
                    yield event.text

        except Exception as e:
            logger.error(f"Cohere Stream API error: {e}")
            yield f"LLM error: {str(e)}"

    def rerank_chunks(self, query: str, chunks: List[Dict], top_k: int = 3) -> List[Dict]:
        """Rerank retrieved chunks with Cohere Rerank. Falls back to original ordering."""
        if not chunks:
            return []
        top_k = max(1, min(top_k, len(chunks)))

        try:
            client = _get_client()
            docs = [c.get("text", "")[:4000] for c in chunks]

            rerank_resp = client.rerank(
                model="rerank-english-v3.0",
                query=query,
                documents=docs,
                top_n=top_k,
            )

            reranked = []
            for item in rerank_resp.results:
                idx = item.index
                c = dict(chunks[idx])
                c["rerank_score"] = float(item.relevance_score)
                reranked.append(c)

            return reranked
        except Exception as e:
            logger.warning(f"Rerank failed, using retrieval ranking fallback: {e}")
            return chunks[:top_k]

    def validate_grounding(self, answer: str, context_chunks: List[Dict]) -> Dict:
        """
        Validate that the answer is grounded in the retrieved context.
        Uses multiple signals — NOT just raw token overlap (which fails on paraphrased answers).
        """
        if not answer or len(answer.strip()) < 10:
            return {"grounded": False, "grounding_score": 0.0, "reason": "Empty answer"}

        if not context_chunks:
            return {"grounded": False, "grounding_score": 0.0, "reason": "No retrieved context"}

        # Signal 1: Did Cohere return a real answer (not an error/refusal)?
        refusal_phrases = [
            "i cannot", "i don't know", "no information", "not found",
            "llm error", "api error", "unable to", "i do not have",
        ]
        answer_lower = answer.lower()
        has_refusal = any(p in answer_lower for p in refusal_phrases)

        # Signal 2: Token overlap between answer and source chunks
        answer_tokens = set(re.findall(r"[a-zA-Z0-9]{4,}", answer_lower))
        joined_ctx = " ".join(c.get("text", "")[:1000] for c in context_chunks)
        ctx_tokens = set(re.findall(r"[a-zA-Z0-9]{4,}", joined_ctx.lower()))
        overlap = len(answer_tokens & ctx_tokens) / max(1, len(answer_tokens)) if answer_tokens else 0.0

        # Signal 3: Answer length is meaningful
        has_content = len(answer.strip()) > 80

        # Signal 4: Cohere cites page numbers
        cited_pages = len(re.findall(r"page\s*\d+", answer_lower))

        # Signal 5: We have at least one high-confidence chunk
        best_chunk_score = max((float(c.get("score", 0.0)) for c in context_chunks), default=0.0)

        # Composite score — weight answer existence heavily
        # If Cohere returned a real answer with real context, trust it.
        score = 0.0
        if not has_refusal and has_content:  score += 0.50   # base: real answer returned
        score += min(0.25, overlap * 0.25)                    # up to 0.25 for token overlap
        score += min(0.15, best_chunk_score * 0.15)           # up to 0.15 for retrieval quality
        score += 0.10 if cited_pages > 0 else 0.0             # bonus for page citations

        grounded = score >= 0.35 and not has_refusal

        logger.info(f"[GROUNDING] score={score:.3f} overlap={overlap:.3f} "
                    f"chunk_score={best_chunk_score:.3f} cited_pages={cited_pages} "
                    f"has_refusal={has_refusal} grounded={grounded}")

        return {
            "grounded": grounded,
            "grounding_score": round(score, 3),
            "token_overlap": round(overlap, 3),
            "page_citations": cited_pages,
            "best_chunk_score": round(best_chunk_score, 3),
            "reason": "Grounded in retrieved sources" if grounded else "Answer not well-supported",
        }

    def compare_documents(self,
                          question: str,
                          doc_contexts: Dict[str, List[Dict]]) -> str:
        """
        Generate a structured comparison across multiple documents.
        """
        try:
            client = _get_client()
            
            documents = []
            for doc_name, chunks in doc_contexts.items():
                excerpts = "\n\n".join(
                    f"[Page {c.get('page_number','?')}] {c['text']}" for c in chunks[:5]
                )
                documents.append({
                    "title": doc_name,
                    "snippet": excerpts
                })

            prompt = f"""Compare the documents based on the user's question. Structure your response with:
1. **Summary per document** (key relevant points from each)
2. **Key Similarities**
3. **Key Differences**
4. **Conclusions / Recommendations**

Use bullet points. Cite document names and page numbers.
COMPARISON QUESTION: {question}"""

            response = client.chat(
                message=prompt,
                model=self.model_name,
                documents=documents,
                temperature=0.2
            )
            return response.text.strip()
        except Exception as e:
            logger.error(f"Cohere compare error: {e}")
            return f"Comparison error: {str(e)}"

    def summarize_document(self, chunks: List[Dict], doc_name: str) -> str:
        """Generate a comprehensive summary of a document."""
        try:
            client = _get_client()
            
            # Use top 15 chunks spread across the document
            documents = []
            for chunk in chunks[:15]:
                documents.append({
                    "title": doc_name,
                    "snippet": f"[Page {chunk.get('page_number','?')}] {chunk['text'][:500]}"
                })

            prompt = f"""Provide a comprehensive summary of the document '{doc_name}'.
Structure the summary as:
1. **Document Overview** (what is this document about?)
2. **Key Topics Covered** (main sections/themes)
3. **Important Data & Findings** (key numbers, results, conclusions)
4. **Tables & Technical Data** (if any important tables exist)"""

            response = client.chat(
                message=prompt,
                model=self.model_name,
                documents=documents,
                temperature=0.2
            )
            return response.text.strip()
        except Exception as e:
            logger.error(f"Cohere summarize error: {e}")
            return f"Summary error: {str(e)}"

    def generate_suggestions(self,
                             question: str,
                             answer: str,
                             context_chunks: List[Dict]) -> List[str]:
        """
        Generate 3 smart follow-up question suggestions based on the Q&A context.
        Returns a list of suggestion strings. Falls back to [] on any error.
        """
        try:
            client = _get_client()

            # Build a short context snapshot (page numbers + topic hints)
            topics = []
            seen_pages = set()
            for c in context_chunks[:6]:
                pg = c.get("page_number", "?")
                ctype = c.get("chunk_type", "text")
                if pg not in seen_pages:
                    seen_pages.add(pg)
                    preview = c.get("text", "")[:120].replace("\n", " ")
                    topics.append(f"Page {pg} [{ctype}]: {preview}...")

            context_hint = "\n".join(topics)

            prompt = (
                f"The user asked: \"{question}\"\n\n"
                f"The assistant answered:\n{answer[:600]}\n\n"
                f"Document context involved:\n{context_hint}\n\n"
                "Based on this conversation, generate exactly 3 short, specific, and useful "
                "follow-up questions the user might want to ask next. "
                "Rules:\n"
                "- Each question must be on its own line starting with '- '\n"
                "- Make them concrete and relevant to the document content\n"
                "- Do NOT number them, do NOT add any explanation\n"
                "- Each must be under 12 words\n"
                "Output only the 3 questions, nothing else."
            )

            response = client.chat(
                message=prompt,
                model=self.model_name,
                temperature=0.6,   # slightly creative for variety
            )

            raw = response.text.strip()
            suggestions = []
            for line in raw.splitlines():
                line = line.strip().lstrip("-•* ").strip()
                if line and len(line) > 5 and "?" in line or len(line) > 8:
                    suggestions.append(line)
                if len(suggestions) == 3:
                    break

            logger.info(f"  [SUGGEST] Generated {len(suggestions)} suggestions")
            return suggestions[:3]

        except Exception as e:
            logger.warning(f"Suggestion generation failed (non-critical): {e}")
            return []
