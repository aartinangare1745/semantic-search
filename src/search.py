"""
search.py — Interactive CLI to query your indexed notes.
Run indexer.py first to build the index.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path


MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "notes"
DB_PATH = str(Path(__file__).parent.parent / "chroma_db")
TOP_K = 3


def load_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        return client.get_collection(COLLECTION_NAME)
    except Exception:
        print("Index not found. Run `python src/indexer.py` first.")
        exit(1)


def search(query: str, model: SentenceTransformer, collection: chromadb.Collection, k: int = TOP_K):
    """
    Embed the query and retrieve top-k most similar notes.
    Returns list of (score, document) tuples.
    """
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "distances"],
    )

    docs = results["documents"][0]
    distances = results["distances"][0]

    # Chroma with cosine space returns distances (0 = identical, 2 = opposite)
    # Convert to similarity score: 1 - (distance / 2) → range [0, 1]
    similarities = [round(1 - (d / 2), 3) for d in distances]

    return list(zip(similarities, docs))


def print_results(query: str, results: list):
    print(f"\n{'─' * 60}")
    print(f"Query: {query}")
    print(f"{'─' * 60}")
    for rank, (score, doc) in enumerate(results, 1):
        bar = "█" * int(score * 20)
        print(f"\n  #{rank}  [{score:.3f}]  {bar}")
        print(f"       {doc}")
    print(f"\n{'─' * 60}\n")


def run_cli():
    print("\n── Semantic Search over Your Notes ──")
    print("Loading model and index...")

    model = SentenceTransformer(MODEL_NAME)
    collection = load_collection()

    count = collection.count()
    print(f"Ready. {count} notes indexed.")
    print("Type a question or topic. Type 'quit' to exit.\n")

    while True:
        try:
            query = input("Search → ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break

        results = search(query, model, collection)
        print_results(query, results)


if __name__ == "__main__":
    run_cli()
