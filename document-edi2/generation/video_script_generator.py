"""
video_script_generator.py
--------------------------
Generates structured educational video scripts from document context.
Each scene contains visual data (entities, arrows, steps) + narration.
"""
import json
import logging
import re
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


SCENE_PROMPT = """You are a world-class AI/ML Engineer and Professor creating a highly engaging, cinematic educational video. 
Given the topic and document excerpts, produce a JSON array of video scenes.

SCENE TYPES AND THEIR visual_data format:
- "intro":    {{ "tagline": "short punchy phrase" }}
- "concept":  {{ "term": "main term", "definition": "clear definition", "bullets": ["point1", "point2", "point3"] }}
- "diagram":  {{ "title": "diagram title", "nodes": [{{"id":"n1","label":"Entity A"}}, {{"id":"n2","label":"Entity B"}}], "edges": [{{"from":"n1","to":"n2","label":"relates to"}}] }}
- "flow":     {{ "title": "process name", "steps": [{{"icon":"🔍","title":"Step 1","desc":"short desc"}}, ...] }}
- "compare":  {{ "title": "comparison title", "left": {{"label":"A","points":["p1","p2"]}}, "right": {{"label":"B","points":["p1","p2"]}} }}
- "summary":  {{ "key_points": ["point 1", "point 2", "point 3", "point 4"] }}

RULES:
1. Generate 5-8 scenes total. Always start with "intro", end with "summary".
2. Use "diagram" for architecture/relationships and "flow" for processes.
3. NLP HUMANIZATION: Break sentences into smaller, rhythmic chunks using ellipses (...). Convert robotic narration into an interactive, human-like teaching script.
4. KEYWORD EMPHASIS: You MUST capitalize the most IMPORTANT keywords and entities so the TTS engine stresses them. (e.g. "A one-to-many relationship... connects ONE teacher... to MANY students.")
5. INTERACTIVE TEACHING: Ask rhetorical questions, pause for thinking, and address the student directly. (e.g. "Now observe this carefully... Notice how the Student entity on the left connects...")
6. NARRATION PACING: Make the voice sound expressive, educational, and passionate like a real teacher in a classroom.
7. visual_data must be valid JSON matching the exact schema provided.
8. Return ONLY a valid JSON array. No markdown, no explanation.

Topic: {topic}

Document Context:
{context}

Return a JSON array of scenes. Each scene:
{{
  "type": "intro|concept|diagram|flow|compare|summary",
  "title": "Scene Title",
  "narration": "What the narrator says while this scene plays (2-3 sentences)",
  "duration": 7,
  "visual_data": {{ ... depends on type ... }}
}}
"""


def generate_video_script(topic: str, context_chunks: List[Dict], llm) -> List[Dict]:
    """
    Generate a structured scene-by-scene video script from document context.
    Returns list of scene dicts ready for the frontend SceneEngine.
    """
    # Build context from top chunks
    context_text = "\n\n".join(
        f"[Page {c.get('page_number', '?')}] {c.get('text', '')[:400]}"
        for c in context_chunks[:8]
        if c.get('text')
    )

    if not context_text.strip():
        return _fallback_script(topic)

    prompt = SCENE_PROMPT.format(topic=topic, context=context_text[:4000])

    try:
        raw = llm.ask(prompt)
        # Extract JSON array from response
        json_match = re.search(r'\[[\s\S]*\]', raw)
        if not json_match:
            logger.warning("No JSON array found in LLM response, using fallback")
            return _fallback_script(topic)

        scenes = json.loads(json_match.group(0))

        # Validate and sanitize
        validated = []
        for s in scenes:
            if not isinstance(s, dict):
                continue
            validated.append({
                "type": s.get("type", "concept"),
                "title": str(s.get("title", ""))[:80],
                "narration": str(s.get("narration", ""))[:500],
                "duration": max(5, min(15, int(s.get("duration", 7)))),
                "visual_data": s.get("visual_data", {})
            })

        if not validated:
            return _fallback_script(topic)

        logger.info(f"Generated {len(validated)} scenes for topic: {topic}")
        return validated

    except Exception as e:
        logger.error(f"Script generation failed: {e}")
        return _fallback_script(topic)


def _fallback_script(topic: str) -> List[Dict]:
    """Returns a minimal fallback script if LLM fails."""
    return [
        {
            "type": "intro",
            "title": topic,
            "narration": f"Welcome to this educational video about {topic}. Let's explore the key concepts together.",
            "duration": 6,
            "visual_data": {"tagline": "AI-Powered Learning"}
        },
        {
            "type": "concept",
            "title": "Overview",
            "narration": f"Here is an overview of {topic}. This topic covers fundamental principles that are essential to understand.",
            "duration": 8,
            "visual_data": {
                "term": topic,
                "definition": "A fundamental concept in this domain.",
                "bullets": ["Core principles", "Key relationships", "Practical applications"]
            }
        },
        {
            "type": "summary",
            "title": "Key Takeaways",
            "narration": f"In this video, we explored {topic} and its core concepts. Keep these points in mind for deeper understanding.",
            "duration": 7,
            "visual_data": {"key_points": [f"Understanding {topic}", "Core relationships", "Practical usage", "Next steps"]}
        }
    ]
