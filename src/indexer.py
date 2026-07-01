"""
indexer.py — Load notes, embed them, store in Chroma.
Run this once before using search.py.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path
import re


NOTES_FILE = Path(__file__).parent.parent / "notes" / "notes.txt"
MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "notes"
DB_PATH = str(Path(__file__).parent.parent / "chroma_db")


def load_notes(path: Path) -> list[str]:
    """
    Load notes from a text file.
    Skips blank lines and comment lines starting with #.
    Each non-empty line is treated as one note.
    """
    notes = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                notes.append(line)
    return notes


def build_index(notes: list[str]) -> tuple[int, chromadb.Collection]:
    """
    Embed all notes and store in a persistent Chroma collection.
    Returns (note_count, collection).
    """
    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Embedding {len(notes)} notes...")
    embeddings = model.encode(notes, show_progress_bar=True, convert_to_numpy=True)

    client = chromadb.PersistentClient(path=DB_PATH)

    # Delete existing collection so re-indexing is clean
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}  # Use cosine distance
    )

    # Chroma needs string IDs
    ids = [str(i) for i in range(len(notes))]

    collection.add(
        documents=notes,
        embeddings=embeddings.tolist(),
        ids=ids,
    )

    print(f"\nIndexed {len(notes)} notes into Chroma at: {DB_PATH}")
    return len(notes), collection


if __name__ == "__main__":
    notes = load_notes(NOTES_FILE)
    print(f"Found {len(notes)} notes in {NOTES_FILE}\n")
    count, _ = build_index(notes)
    print(f"\nDone. Run `python src/search.py` to start searching.")
