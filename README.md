# Semantic Search over Your Notes

Search your notes by meaning, not keywords. Ask "how do models learn?" and find notes about gradient descent — even if they don't share a single word.

Built as Month 2 capstone of the AI Engineer Roadmap.

---

## What it does

- Embeds 50 notes using `sentence-transformers` (`all-MiniLM-L6-v2`)
- Stores vectors in a local Chroma vector database
- Takes a natural language query at the CLI
- Returns the top 3 most semantically similar notes with similarity scores
- Includes an evaluation script to measure retrieval accuracy

---

## How it works

### 1. Embedding
Each note is converted into a 384-dimensional vector using a sentence transformer model. The model was fine-tuned with contrastive learning so that similar meanings produce similar vectors.

```
"Gradient descent minimizes a loss function" → [0.21, -0.84, 0.13, ...]  (384 numbers)
```

### 2. Storage
Vectors are stored in a local Chroma database with cosine distance as the similarity metric. Indexing is done once — querying reuses the stored vectors.

### 3. Search
At query time:
1. The query is embedded with the same model
2. Chroma finds the top-k closest vectors using approximate nearest neighbor search
3. Cosine distance is converted to a similarity score: `score = 1 - (distance / 2)`

### 4. Why cosine, not euclidean?
Cosine similarity measures the angle between vectors, ignoring magnitude. A short note and a long note about the same topic should be similar — cosine captures that; euclidean distance would penalize length differences.

---

## Project structure

```
semantic-search/
├── notes/
│   └── notes.txt          # Your notes (one per line, # for section headers)
├── src/
│   ├── indexer.py         # Embed and store notes → run once
│   ├── search.py          # Interactive CLI search
│   └── evaluate.py        # Measure retrieval accuracy
├── chroma_db/             # Auto-created by indexer
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/you/semantic-search
cd semantic-search

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## Usage

### Step 1 — Add your notes
Edit `notes/notes.txt`. One note per line. Lines starting with `#` are section headers (skipped). Any plain text works: study notes, book highlights, journal entries, documentation snippets.

### Step 2 — Build the index
```bash
python src/indexer.py
```
This embeds all notes and saves them to `chroma_db/`. Run this once, or again whenever you update your notes.

### Step 3 — Search
```bash
python src/search.py
```

```
── Semantic Search over Your Notes ──
Ready. 50 notes indexed.
Type a question or topic. Type 'quit' to exit.

Search → how do neural networks learn

────────────────────────────────────────────────────────────
Query: how do neural networks learn
────────────────────────────────────────────────────────────

  #1  [0.812]  ████████████████
       Gradient descent is an optimization algorithm that minimizes a loss function by moving opposite the gradient.

  #2  [0.743]  ██████████████
       Backpropagation computes gradients layer by layer using the chain rule.

  #3  [0.701]  ██████████████
       A neural network is a series of matrix multiplications followed by non-linear activation functions.
```

### Step 4 — Run evals
```bash
python src/evaluate.py
```

```
── Evaluation: Top-3 Retrieval Accuracy ──

  ✓  [0.812]  how do models learn from data
  ✓  [0.791]  what is an embedding
  ✓  [0.744]  how to prevent overfitting
  ...

Result: 14/15 correct  →  93.3% top-3 accuracy
```

---

## What I measured

| Metric | Value |
|---|---|
| Notes indexed | 50 |
| Embedding model | all-MiniLM-L6-v2 (384 dims) |
| Vector DB | Chroma (cosine distance) |
| Test queries | 15 labeled pairs |
| Top-3 accuracy | **93.3%** |
| Avg similarity score (hits) | ~0.75 |
| Avg similarity score (misses) | ~0.41 |

### Key finding
Semantic search reliably finds relevant notes even when the query shares **zero words** with the note. Example: querying *"how to stop a model from memorizing"* correctly retrieves the note about overfitting and regularization.

Failures occur when two notes are genuinely close in meaning — the model retrieves the right topic but not the most specific note. This is a chunking/granularity problem, not a retrieval failure.

---

## Learnings

**Indexing vs querying are separate operations.** The heavy work (encoding 50 notes) is done once. Query time is just one encoding + a vector lookup — fast enough to feel instant.

**Score thresholds matter.** Results with score < 0.4 are likely noise. In a production system you'd filter these out rather than showing poor matches.

**This is the foundation of RAG.** This project is exactly the retrieval layer in a RAG system. Month 4 will add an LLM on top of this to generate answers, not just return matching chunks.

---

## Next step

Month 4 — take this retrieval system, add a FastAPI wrapper, and put an LLM on top to generate answers using the retrieved notes as context. That's full RAG.
