<p align="center">
  <img src="frontend/public/logo-128.png" alt="" width="88" height="88">
</p>

<h1 align="center">Prakalp Setu</h1>

<p align="center">
  Ask about Indian government welfare schemes in your own language.<br>
  An AI agent looks things up. Code decides eligibility.
</p>

<p align="center">
  <a href="https://github.com/tropicalbee/Prakalp_Setu/actions/workflows/ci.yml"><img src="https://github.com/tropicalbee/Prakalp_Setu/actions/workflows/ci.yml/badge.svg" alt="Quality gates"></a>
  <img src="https://img.shields.io/badge/Python-3.13-3776AB" alt="Python 3.13">
  <img src="https://img.shields.io/badge/React-19-149ECA" alt="React 19">
  <img src="https://img.shields.io/badge/LangGraph-1.1-1C3C3C" alt="LangGraph 1.1">
  <img src="https://img.shields.io/badge/Lean-4-6B4FBB" alt="Lean 4">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-3B7A57" alt="Apache License 2.0"></a>
</p>

![An answer comparing two schemes, with the steps the agent took](.github/images/answer.png)

You can type or speak in 11 languages. Prakalp Setu searches 4,594 scheme records from [myScheme](https://www.myscheme.gov.in/), asks for missing details one at a time, and answers in plain words with its sources.

Results are guidance. They are never an official decision.

**Contents:** [What it does](#what-it-does) · [How it works](#how-it-works) · [Results](#results) · [Run it](#run-it) · [Settings](#settings) · [API](#api) · [Test it](#test-it) · [Project layout](#project-layout) · [Privacy and security](#privacy-and-security) · [Troubleshooting](#troubleshooting) · [Known limits](#known-limits) · [Contributing](#contributing)

## What it does

| | |
| --- | --- |
| Finds schemes | Understands everyday wording, spelling mistakes, and Hindi or Bengali typed in English letters |
| Compares them | Reads several schemes for one question, such as "which pays more?" or "can I take both?" |
| Checks eligibility | Applies age, income, state and other rules in code, and says what it still needs to know |
| Prepares you to apply | Quotes who cannot apply, clashes with other schemes, deadlines and documents, word for word |
| Tracks your application | Gives you a checklist to tick off |
| Talks normally | Greets, thanks and remembers the conversation. Reading replies aloud is off until you turn it on |
| Protects your details | Removes ID and phone numbers before saving, and keeps chats for 24 hours unless you choose 30 days |

<table>
  <tr>
    <td width="50%"><img src=".github/images/thinking.png" alt="The agent's steps while it works"></td>
    <td width="50%"><img src=".github/images/before-you-apply.png" alt="Conditions quoted from the scheme record"></td>
  </tr>
  <tr>
    <td align="center">Each step is shown while the agent works</td>
    <td align="center">"Before you apply" quotes the record</td>
  </tr>
</table>

## How it works

```mermaid
flowchart TD
    M[Your message] --> R{Router}
    R -->|greeting or small talk| C[Chat reply]
    R -->|one scheme, or finding schemes| F[Fixed path]
    R -->|comparison or several questions| A[Agent]
    F --> S[(Hybrid search)]
    A <--> T[Search, read, check eligibility]
    T --> S
    F --> E[Eligibility rules in code]
    T --> E
    F --> G{Answer checks}
    A --> G
    G -->|pass| O[Reply with sources]
    G -->|fail| Q[Quote the record instead]
    A -.->|gives up| F
```

Simple questions take the fixed path, because it is faster. Comparisons go to the agent. It chooses its own tools, but it can only read, and it stops after 6 model calls or 40 seconds. If it fails, the fixed path answers.

### What the model is not allowed to do

| The model tries to | What happens |
| --- | --- |
| Say you are eligible | The agent's draft is rejected. The result on screen comes from code |
| State an amount or link that is not in the record | The draft is rejected, and the record is quoted if the correction fails |
| Say two schemes can be combined when the record is silent | The agent's draft is rejected |
| Use an unknown tool or a scheme it did not find | The call returns an error, and nothing runs |
| Name a scheme in small talk | The reply is dropped, and the question goes to search |

These checks catch what code can check. A model can still misread a question, so every answer shows its sources.

### Eligibility rules, proved

[`lean/Eligibility.lean`](lean/Eligibility.lean) models the decision step in [Lean 4](https://lean-lang.org/) and proves that:

- "likely" needs at least one rule, and every rule met
- a rule that clearly fails always gives "unlikely"
- a missing answer never rules anyone out
- when a scheme has different limits for different groups, meeting any one of them is enough not to be ruled out by them

The proofs cover the Lean model. On every push, GitHub runs 20,000 random cases through both the model and the Python code to check that they agree. Neither shows that a scheme's English text was read correctly.

## Results

Measured with real models on 30 questions that compare schemes or ask several things at once, in English, Hindi and Bengali:

| | Without the agent | With the agent |
| --- | ---: | ---: |
| Covered the right schemes | 17 of 30 | 25 of 30 |
| Gave every amount asked about | 9 of 26 | 19 of 26 |
| Gave a wrong amount | 0 | 0 |
| Median time | 4.9 s | 11.2 s |

The agent was tuned on these questions, so expect lower scores on new ones.

| Other checks | Result |
| --- | ---: |
| Right scheme listed first, 14 single-scheme questions in 11 languages | 14 of 14 |
| Right scheme first in search, labelled questions | 90% |
| Search on 60 questions with new wording | 18 found |
| Median search time | 105 ms |

The last search score is the weak spot. Every run, including the bad ones, is in the [evaluation results](docs/evaluation-results.md).

## Stack

| Part | Built with |
| --- | --- |
| Interface | React 19, Vite, Tailwind CSS, shadcn/ui |
| API and workflow | Python 3.13, FastAPI, LangGraph |
| Search | BM25 and ChromaDB vectors (`all-MiniLM-L6-v2`), merged with Reciprocal Rank Fusion |
| Models | NVIDIA, Gemini or Groq, tried in that order |
| Voice input | Sarvam AI |
| Storage | SQLite |
| Checks | unittest, Playwright, Lean 4, GitHub Actions |

## Run it

You need Python 3.13, Node.js 22 and one API key from NVIDIA, Gemini or Groq. Voice input also needs a Sarvam AI key.

```bash
git clone https://github.com/tropicalbee/Prakalp_Setu.git
cd Prakalp_Setu

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add your key

python rebuild_db.py --build    # builds the search index once, slow on a CPU

cd frontend
npm ci
```

Then start both parts, each in its own terminal:

```bash
uvicorn main:app --port 8000    # from the project root
npm run dev                     # from frontend/
```

Open http://localhost:5173. The API takes about 30 seconds to load its indexes. http://localhost:8000/health shows which index and models are in use.

Free model plans may use what you send to improve their products, so avoid real personal details while testing.

## Test it

```bash
python -m unittest discover -s tests    # backend

cd frontend
npm run lint
npm test
npm run test:browser-ui                 # page only, with a mocked API
npm run test:browser                    # whole app, with a local stand-in for the model
```

None of these need an API key. The last one needs the search index and ports 8000, 5173 and 8787.

To score answers with real models, start the API and run `python tests/evaluate_agent.py` or `python tests/evaluate_end_to_end.py --record`. Set `AGENT_ENABLED=0` to compare against the fixed path.

## Project layout

| Path | What is there |
| --- | --- |
| `agent.py` | The tool loop and its limits |
| `orchestration.py` | The LangGraph workflow and routing |
| `eligibility.py`, `profile_facts.py` | Reading rules from schemes and facts from messages |
| `retrieval.py`, `name_index.py`, `lexical_index.py` | Search |
| `grounding.py` | Checks on figures, links, language and claims |
| `before_you_apply.py` | Conditions quoted from a scheme record |
| `provider_io.py`, `model_clients.py` | Model providers and switching between them |
| `conversation_state.py`, `privacy.py`, `session_security.py` | Storage, redaction and sessions |
| `lean/` | The proofs |
| `frontend/` | The React app |
| `tests/` | Tests and evaluation scripts |

## API

| Request | What it does |
| --- | --- |
| `GET /health` | Shows the index, models and providers in use |
| `POST /sessions/anonymous` | Starts a session |
| `POST /sessions/{id}/resume` | Restores a session after a refresh |
| `POST /chat` | Answers a message as a stream of `status`, `token`, `sources`, `result` and `done` events |
| `POST /transcribe` | Turns speech into text |
| `GET /conversations/{id}` | Returns a chat's history |
| `POST /conversations/{id}/checklist` | Ticks a checklist item |
| `GET /conversations/{id}/export` | Downloads a chat |
| `DELETE /conversations/{id}` | Deletes a chat |

While the API runs in development, http://localhost:8000/docs lists the full request formats.

## Settings

`.env.example` describes every setting. These matter most:

| Setting | Value |
| --- | --- |
| `NVIDIA_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY` | At least one is needed |
| `SARVAM_API_KEY` | Needed for voice input |
| `MODEL_PROVIDERS` | The order to try them in. Default `nvidia,gemini,groq` |
| `AGENT_ENABLED` | `0` turns the agent off |
| `APP_ENV` | `production` turns on HTTPS-only cookies and headers, and turns off `/docs` |
| `SESSION_SIGNING_KEY` | At least 32 random bytes. The app will not start in production without it |
| `CORS_ALLOWED_ORIGINS` | The exact address of the frontend |
| `RATE_LIMIT_STORAGE_URI` | A shared store such as Redis, if you run more than one server process |

Chats live in one SQLite file, so run the API on one machine with a disk that persists. Build the frontend with `VITE_API_BASE_URL` set to the API's address.

## Privacy and security

- ID and phone numbers are removed from messages before they are saved or sent to a model. Names and other details you type are not, so they still reach the AI provider.
- Chats are stored in a local SQLite file. They are deleted after 24 hours, or after 30 days if you choose to save them. You can export or delete a chat from the menu.
- Deleted text is overwritten in the database file.
- Sessions use signed tokens. JavaScript cannot read the cookie that restores a chat.
- Requests are rate limited, and logs leave out message text.

Found a security problem? Please contact [@tropicalbee](https://github.com/tropicalbee) privately before opening an issue.

## Troubleshooting

| Problem | Try this |
| --- | --- |
| The page says the server is starting | Wait about 30 seconds. The API loads its indexes first |
| `/health` shows `hybrid_search: false` | Build the index with `python rebuild_db.py --build` |
| "No model provider has an API key" | Add an NVIDIA, Gemini or Groq key to `.env` |
| Replies quote the record in English | The models are busy or out of free quota. Wait, or add another provider's key |
| Replies are slow | A provider may be timing out. Leave it out, for example `MODEL_PROVIDERS=gemini,groq` |
| Replies are not read aloud | Turn on "Read replies aloud" in the menu. Some browsers have no voice for some languages |

## Known limits

- Scheme records are a copy of myScheme and may be out of date. Links open the live page.
- The code can check about 8% of eligibility clauses by itself. It shows the rest for a person to read.
- Hindi, Bengali and English get the most testing. The wording in other languages still needs a native reader.
- The app looks after one person at a time, not a whole family.
- When the agent gives up and the fixed path answers, a reply can still say two schemes go together without support in the record. Check with the office.

More detail is in the [evaluation results](docs/evaluation-results.md) and the [audit report](docs/audit-report.md).

## Contributing

1. Create a branch from `main`.
2. Add a test that fails without your change.
3. Run the commands in [Test it](#test-it).
4. Open a pull request. GitHub runs the backend, frontend, browser and proof checks.

If you change search or answers, record the run in `docs/evaluation/`, including runs that got worse. Do not open `tests/unseen_questions.json` while tuning search, because it only works as a test if nobody has read it.

## License

The code is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 tropicalbee. The license does not cover the scheme text, which comes from myScheme. See [NOTICE](NOTICE).

## Credits

Scheme information comes from [myScheme](https://www.myscheme.gov.in/), a Government of India platform. This project is independent and is not affiliated with it.

Made by [@tropicalbee](https://github.com/tropicalbee).
