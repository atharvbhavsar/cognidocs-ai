"""Test: Does Cohere RAG (with documents) work with SDK v5?"""
import os
from dotenv import load_dotenv
load_dotenv()

import cohere

key = os.getenv("COHERE_API_KEY")
print(f"cohere SDK: {cohere.__version__}")

c = cohere.Client(key)

# Test 1: Basic chat (already confirmed working)
print("\n--- Test 1: Basic Chat ---")
try:
    r = c.chat(message="hello", model="command-r-08-2024")
    print(f"OK: {r.text[:50]}")
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")

# Test 2: Chat with documents (RAG) - the format used in cohere_llm.py
print("\n--- Test 2: RAG with documents ---")
try:
    docs = [{"title": "Test Doc", "snippet": "Python is a programming language."}]
    r = c.chat(
        message="What is Python?",
        model="command-r-08-2024",
        documents=docs,
        preamble="You are a helpful assistant.",
        temperature=0.1,
    )
    print(f"OK: {r.text[:80]}")
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")

# Test 3: Chat with chat_history
print("\n--- Test 3: Chat with history ---")
try:
    history = [{"role": "USER", "message": "Hi"}, {"role": "CHATBOT", "message": "Hello!"}]
    r = c.chat(
        message="What did I say?",
        model="command-r-08-2024",
        chat_history=history,
        temperature=0.1,
    )
    print(f"OK: {r.text[:80]}")
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")

# Test 4: Rerank
print("\n--- Test 4: Rerank ---")
try:
    rr = c.rerank(
        model="rerank-english-v3.0",
        query="What is DBMS?",
        documents=["DBMS stands for Database Management System", "Python is fun"],
        top_n=1,
    )
    print(f"OK: top result index={rr.results[0].index}, score={rr.results[0].relevance_score:.3f}")
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")

print("\n--- DONE ---")
