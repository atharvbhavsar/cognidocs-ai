"""
pipeline_test.py - Standalone pipeline diagnostic (v2 - full end to end)
Run from project root: python pipeline_test.py
"""
import os, sys, logging, json
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger("pipeline_test")

def section(name):
    print(f"\n{'='*60}\n  STAGE: {name}\n{'='*60}")

# ─── Check env vars ─────────────────────────────────────────
section("0. Environment Variables")
cohere_key = os.getenv("COHERE_API_KEY", "")
openrouter_key = os.getenv("OPENROUTER_API_KEY", "")
print(f"COHERE_API_KEY   = {'✅ set (' + cohere_key[:8] + '...)' if cohere_key else '❌ MISSING'}")
print(f"OPENROUTER_API_KEY = {'✅ set (' + openrouter_key[:8] + '...)' if openrouter_key else '⚠️  not set (optional)'}")

# ─── Test Cohere API directly ────────────────────────────────
section("1. Direct Cohere API Test")
try:
    import cohere
    client = cohere.Client(cohere_key)
    resp = client.chat(
        message="Say HELLO in 3 words.",
        model="command-r-plus-08-2024",
        temperature=0.0,
    )
    print(f"✅ Cohere API works! Response: {resp.text.strip()}")
    COHERE_OK = True
except Exception as e:
    print(f"❌ COHERE API FAILED: {e}")
    COHERE_OK = False

# ─── Test Cohere Rerank ──────────────────────────────────────
section("2. Cohere Rerank Test")
if COHERE_OK:
    try:
        rr = client.rerank(
            model="rerank-english-v3.0",
            query="What is database normalization?",
            documents=["Database normalization reduces redundancy.", "Python is a programming language.", "SQL is used for databases."],
            top_n=2,
        )
        print(f"✅ Rerank works! Top result score: {rr.results[0].relevance_score:.3f}")
    except Exception as e:
        print(f"❌ RERANK FAILED: {e}")
else:
    print("⏭  Skipped (Cohere API not working)")

# ─── Full RAG pipeline test ───────────────────────────────────
section("3. Full RAG Pipeline Test")
if COHERE_OK:
    try:
        # Simulate what /ask does
        question = "What tables are in this document?"
        fake_chunks = [
            {"text": "Table 1: Student Info with columns ID, Name, Age. Alice 23, Bob 25, Charlie 22.", "chunk_type": "table", "page_number": 1, "doc_id": "test", "doc_name": "sample_tables.pdf"},
            {"text": "Table 2: Sales data with columns Month and Sales. Jan 10000, Feb 12000.", "chunk_type": "table", "page_number": 1, "doc_id": "test", "doc_name": "sample_tables.pdf"},
        ]

        from generation.cohere_llm import CohereLLM
        llm = CohereLLM()

        # Test rerank
        reranked = llm.rerank_chunks(question, fake_chunks, top_k=2)
        print(f"✅ Rerank returned {len(reranked)} chunks")

        # Test answer generation
        answer = llm.answer_question(
            question=question,
            context_chunks=reranked,
            conversation_history=None,
            response_mode="technical",
        )
        print(f"✅ LLM Answer ({len(answer)} chars):\n{'-'*40}")
        print(answer[:600])
        print(f"{'-'*40}")

        # Test validate_grounding
        validation = llm.validate_grounding(answer, reranked)
        print(f"\n📊 Grounding validation:")
        print(json.dumps(validation, indent=2))

        if validation["grounding_score"] < 0.35:
            print("\n⚠️  GROUNDING SCORE TOO LOW — this is why answers show 'not found'!")
            print("   The validate_grounding logic is too strict.")
        else:
            print("\n✅ Grounding score is fine.")

    except Exception as e:
        print(f"❌ RAG PIPELINE FAILED: {e}")
        import traceback; traceback.print_exc()
else:
    print("⏭  Skipped")

print("\n" + "="*60)
print("  DONE")
print("="*60)
