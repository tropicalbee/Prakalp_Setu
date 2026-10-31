# Prakalp Setu

Prakalp Setu is a multilingual assistant for Indian government welfare schemes. A citizen can ask by text or voice in 11 languages. It finds matching schemes in a dataset of 4,594 records, asks one question at a time, checks eligibility rules in code, and explains the result in simple language with its sources.

Eligibility results are guidance. They are never an official decision.

## How a message is answered

```mermaid
flowchart LR
    U[Citizen] --> UI[React client]
    UI -->|typed SSE| API[FastAPI]
    API --> R[Route and understand]
    R -->|one question| A[Ask]
    R --> S[Hybrid search]
    S --> E[Eligibility rules]
    S --> C[Application checklist]
    E --> W[Write answer]
    C --> W
    W --> G[Number check]
    G --> API
```

1. The router classifies the message. The model also rewrites it as a standalone English query, because the dataset and embedding model are English. Fixed rules take over if the model fails.
2. Hybrid search runs BM25 and vector search, merges the two rankings with Reciprocal Rank Fusion, and adds a match on scheme names that tolerates misspelled and romanised spellings.
3. Eligibility runs in plain Python, scheme by scheme, on each scheme's full eligibility section. Anything it cannot read safely stays unknown.
4. The model writes up to three short sentences from that evidence.
5. A grounding check compares every amount in the draft with the evidence. If one is not there, or the model is unavailable, the citizen gets the sources in place of a summary.

Replies are sent once they pass that check, so the client shows progress stages while it waits instead of a token stream.

## Stack

The frontend uses React, Vite, and Tailwind CSS. The backend uses Python, FastAPI, and LangGraph, with state in SQLite. Search uses ChromaDB with `all-MiniLM-L6-v2` embeddings and an in-process BM25 index. Groq provides the language model, Sarvam AI provides speech to text, and Firestore holds the cloud copy of chats a user chose to save.

## Setup

You need Python 3.13, Node.js 22, a Groq API key, and a Sarvam AI key for voice. Firebase is optional.

```bash
git clone https://github.com/tropicalbee/Prakalp_Setu.git
cd Prakalp_Setu

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env    # then add your keys

cd frontend
npm ci
```

The search index is not in the repository. Build it once, which takes a while on CPU:

```bash
python rebuild_db.py --build
```

## Run

```bash
uvicorn main:app --port 8000          # from the project root
npm run dev                           # from frontend/
```

Open http://localhost:5173. Check http://localhost:8000/health to see which index is active and whether hybrid search is on. Startup takes about 30 seconds while the indexes load.

## Test

```bash
python -m unittest discover -s tests      # backend, includes real-dataset quality gates
cd frontend && npm run lint && npm test && npm run build
npm run test:browser                      # Playwright, needs ports 8000 and 5173 free
```

## Evaluate

```bash
python tests/evaluate_retrieval_quality.py --index scheme_db_versions/<version> --record
python tests/evaluate_end_to_end.py --record      # needs a running server, uses your Groq key
```

Scores are in [docs/evaluation-results.md](docs/evaluation-results.md), and the raw results are in [docs/evaluation/](docs/evaluation/). The latest audit is in [docs/audit-report.md](docs/audit-report.md).

## Author

[@tropicalbee](https://github.com/tropicalbee)
