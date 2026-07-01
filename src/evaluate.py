"""
evaluate.py — Measure retrieval quality with labeled query-answer pairs.

This is what separates "I built a search tool" from 
"I built a search tool with 91% top-3 accuracy."

Run after indexing: python src/evaluate.py
"""

import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path
from search import search, load_collection


MODEL_NAME = "all-MiniLM-L6-v2"

# Labeled test set: (query, expected_substring_in_top_result)
# The expected string just needs to appear somewhere in one of the top-k results.
TEST_CASES = [
    ("how do models learn from data", "gradient descent"),
    ("what is an embedding", "Embeddings convert text into vectors"),
    ("how to prevent overfitting", "overfitting"),
    ("what is RAG", "Retrieval-Augmented Generation"),
    ("how does attention work in transformers", "self-attention"),
    ("difference between precision and recall", "Precision measures how many retrieved"),
    ("how to handle missing data in pandas", "Null values"),
    ("what are tokens in LLMs", "Tokens are the basic unit"),
    ("how to store secrets in python", "Environment variables store secrets"),
    ("what is cosine similarity", "cosine similarity"),
    ("how does BERT work", "BERT was pre-trained"),
    ("what is chunking in RAG", "Chunking splits long documents"),
    ("how does temperature affect LLM output", "Temperature controls LLM randomness"),
    ("what is a context manager", "Context managers"),
    ("difference between iloc and loc", "iloc uses integer positions"),
]


def evaluate(top_k: int = 3):
    print(f"\n── Evaluation: Top-{top_k} Retrieval Accuracy ──\n")

    model = SentenceTransformer(MODEL_NAME)
    collection = load_collection()

    hits = 0
    misses = []

    for query, expected in TEST_CASES:
        results = search(query, model, collection, k=top_k)
        retrieved_docs = [doc.lower() for _, doc in results]
        expected_lower = expected.lower()

        hit = any(expected_lower in doc for doc in retrieved_docs)

        status = "✓" if hit else "✗"
        top_score = results[0][0] if results else 0
        print(f"  {status}  [{top_score:.3f}]  {query}")

        if hit:
            hits += 1
        else:
            misses.append((query, expected, results))

    accuracy = hits / len(TEST_CASES) * 100

    print(f"\n{'─' * 50}")
    print(f"Result: {hits}/{len(TEST_CASES)} correct  →  {accuracy:.1f}% top-{top_k} accuracy")
    print(f"{'─' * 50}")

    if misses:
        print(f"\nMissed queries:")
        for query, expected, results in misses:
            print(f"\n  Query:    {query}")
            print(f"  Expected: {expected}")
            print(f"  Got:      {results[0][1][:80]}...")

    return accuracy


if __name__ == "__main__":
    evaluate(top_k=3)
