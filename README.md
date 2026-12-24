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
3. Eligibility runs in plain Python, scheme by scheme, on each scheme's full eligibility section. Anything it cannot read safely stays unknown. A "Before you apply" card quotes the record's exclusions, limits on combining schemes, deadlines and documents word for word.
4. The model writes up to three short sentences from that evidence.
5. A grounding check compares every figure, its unit and every web address in the draft with the evidence. If one is not there, or the model is unavailable, the citizen gets sentences quoted from the scheme record in place of a summary.

Scheme records come from myScheme and have not been verified. Source cards link to the scheme's myScheme page and to a government address when the record's text has one, and both links are labelled as not verified.

Replies are sent once they pass that check, so the client shows progress stages while it waits instead of a token stream.

## Stack

The frontend uses React, Vite, and Tailwind CSS. The backend uses Python, FastAPI, and LangGraph, with state in SQLite. Search uses ChromaDB with `all-MiniLM-L6-v2` embeddings and an in-process BM25 index. NVIDIA, Gemini or Groq provides the language model, and Sarvam AI provides speech to text. Chats are stored only in the app's own SQLite database.

## Setup

You need Python 3.13, Node.js 22, an API key for NVIDIA, Gemini or Groq, and a Sarvam AI key for voice. One model key is enough. The providers you have keys for are tried in that order.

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
npm run test:browser-ui                   # Playwright with a mocked API, needs port 5174 free
npm run test:browser                      # Playwright with the real backend, needs ports 8000, 5173 and 8787 free
```

Both browser tests run offline. The second one starts the backend with a local stand-in for the model, `tests/fake_groq.py`, so it needs the search index but no API key.

## Proved rules

`lean/Eligibility.lean` models the last step of the eligibility check in [Lean 4](https://lean-lang.org/) and proves four things about it:

- "Likely" is said only when a scheme has rules and all of them are met.
- A rule that clearly fails always gives "unlikely".
- "Unlikely" always rests on a known fact that fails a stated rule, so a missing answer never rules anyone out.
- When a scheme states different limits for different groups, meeting any one of them is enough not to be ruled out by them.

The proofs cover the Lean model, not the Python code itself. `tests/lean_agreement.py` therefore runs 20,000 random cases through both, and GitHub repeats this on every push with new cases. Neither shows that a scheme's English text was read correctly.

You do not need Lean to run the app.

## Run in production

Set these before you expose the app. `.env.example` describes every setting.

| Setting | Value |
| --- | --- |
| `APP_ENV` | `production`. The app then refuses to start without a signing key, turns off `/docs`, and sends HTTPS-only headers and cookies. |
| `SESSION_SIGNING_KEY` | At least 32 random bytes. Changing it signs everyone out. |
| `CORS_ALLOWED_ORIGINS` | The exact address of the frontend. |
| `RESUME_COOKIE_SAMESITE` | Leave it as `lax` when the frontend and API share a site. Use `none` only when they do not. |
| `RATE_LIMIT_STORAGE_URI` | A shared store such as Redis if you run more than one server process. Limits are counted per process otherwise. |

Chats are stored in one SQLite file, so run the app on one machine with a persistent disk. Build the frontend with `VITE_API_BASE_URL` set to the API's address.

## Evaluate

```bash
python tests/evaluate_retrieval_quality.py --index scheme_db_versions/<version> --record
python tests/evaluate_end_to_end.py --record      # needs a running server, uses your Groq key
```

Scores are in [docs/evaluation-results.md](docs/evaluation-results.md), and the raw results are in [docs/evaluation/](docs/evaluation/). The latest audit is in [docs/audit-report.md](docs/audit-report.md).

## Author

[@tropicalbee](https://github.com/tropicalbee)
