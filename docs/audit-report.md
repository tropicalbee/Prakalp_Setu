# Audit report, 2026-10-31

This lists what was broken in Prakalp Setu, what fixed each problem, and what is still open. Before the audit, all 131 backend tests, all 7 frontend tests, lint, and the build passed, so none of these bugs were visible to the test suite. They appeared only when the code ran against the real dataset, the real model, or a real browser.

Measured results are in [evaluation-results.md](evaluation-results.md).

## Search

| What was broken | Effect | Fix |
| --- | --- | --- |
| BM25 had no term frequency. The index builder used a function that removes repeated words, so every count was 1. | Ranking ignored how often a word appeared. | New `index_terms` keeps repeats. A test on the real data checks this. |
| The default `scheme_db` index has empty scheme names and no scheme IDs. | When `SCHEME_DB_PATH` was unset, every vector hit was thrown away, so hybrid search was BM25 only. | The server now picks the index version built from the current dataset. The old index is used only as a last resort, with vector search off and a logged warning. |
| Vector and BM25 scores were blended with hand-set weights. | The two score scales are not comparable, so the blend was unreliable. | Reciprocal Rank Fusion merges the rankings. |
| Scheme names, tags, and categories had no extra weight, and tags were not indexed. | Asking for "PM Kisan" returned PM-KUSUM. | Field weighting for names and tags, plus a scheme name index that favours rare words, plus common shorthand such as PM, Mudra, and Ayushman Bharat. |
| FAQ chunks are 36% of the index and crowded out other sections. | Results were one scheme's FAQ repeated. | Ranking now works per scheme, with at most two passages each. |
| Filters ran after a top 40 vector search across all states. | State filters left few or no vector results. | The vector search fetches five times more when a filter is active. |
| The vector query was a list of stopword-stripped terms. | Embeddings lost the sentence meaning. | English queries are embedded as written. |
| The embedding model reads only English, and queries were not translated. | `छात्रवृत्ति` matched a "Cash Award" at 0.25. | The router rewrites every question as an English query. |
| The stemmer did not exist. | "benefits" and "benefit" were different words. | A light plural stemmer for English, plus prefix matching for inflected Indian-language words. |
| Zero-width joiners split Telugu and Malayalam words. | Words such as స్కాలర్‌షిప్ never matched. | Joiners are removed before tokenizing. |
| The confidence score could not reject unrelated text. | 80% of off-topic queries were accepted. | Confidence now uses how much of the query's rare information a passage contains, plus vector similarity. |

## Routing and answers

| What was broken | Effect | Fix |
| --- | --- | --- |
| The router was keyword only, and two of its word lists could never match. | 17 of the 33 suggestion chips were refused, including all three in Odia. "PM Kisan" and "Ayushman Bharat" got "I can help only with government schemes". | A bounded model step reads the message in any language and returns validated JSON. Fixed rules remain as the fallback. |
| Naming a scheme started eligibility intake. | "What is the Bihar Student Credit Card Scheme?" got "Which state do you live in?" | Named schemes go straight to an explanation. |
| A question with no named scheme could be treated as a request about one scheme. | A Tamil scholarship question landed on a housing grant. | Eligibility on one scheme now needs a real name match. Everything else starts intake. |
| Only one scheme was assessed, using only whichever chunks ranked highly. | Eligibility was often empty, and an ineligible scheme could be the only one shown. | Up to five schemes are assessed from their full eligibility sections, then ranked. The two best are shown, and the rest are listed as alternatives. |
| Nothing checked the model's answer. | A wrong amount would reach the citizen. | Every amount in a draft must appear in the evidence, the assessment, or the user's words. |
| A model failure ended the turn with an error. | No answer at all during a provider outage or rate limit. | The citizen sees the scheme and its sources, with a translated explanation. |
| Replies sometimes came back in English. | The final evaluation caught a Gujarati answer written in English. | The answer's script is checked. One correction is allowed, and then the translated fallback is used. |
| Prompts sent up to 12,000 characters per section, with scores and internal fields. | Groq returned 429 on many turns, so four of the eleven languages lost their summary in a test run. | Prompts carry only the fields the writer needs, at 5,000 characters per section. Reasoning effort and output length are capped. |
| Ticking a checklist item called the model. | A rate limit could block a simple tick. | Progress updates now use a translated fixed reply. |
| Stale workflow state carried across turns. | A failed search changed the next refusal message, and the stored trace grew without limit. | State is reset each turn, and the trace keeps the latest 40 entries. |

## Eligibility

| What was broken | Effect | Fix |
| --- | --- | --- |
| A regex read a capture group that did not exist. | 25 real eligibility chunks raised `IndexError` and failed the whole turn. | Age parsing was rewritten. A test now runs all 5,597 eligibility chunks. |
| The most common wording, "the applicant should be between 18 and 40 years", was not parsed. | Age rules stayed unknown. | Age ranges and limits in the wordings found in the data are parsed. |
| Children's ages were read as the applicant's age. | A parent of 40 could be marked unlikely for a child benefit. | Clauses about a child, spouse, or parent stay with a human reviewer. |
| "not less than 180000" could be read as age 180. | False rejections. | Age rules need age wording. |
| Years such as 2023-24 could be read as an income limit. | False rejections. | Income limits need a rupee marker or a unit. |
| A number such as `1.5.2` crashed the parser. | The turn failed. | Bad numbers are ignored. |
| Only 26 state names were recognised outside English. | "केरल" was treated as off-topic and intake broke. | 92 names plus 12 abbreviations, and the model can resolve the rest. Its answer must match the fixed state list. |
| "21 साल" and "2 लाख" were not understood. | Intake repeated or read the income as 2 rupees. | Numbers next to other words now work, and lakh, thousand, and crore are read in every script. |
| Yes or no questions kept an English word inside the translated question. | Hindi users saw "student". | Labels are translated into all 11 languages. |

## Privacy and API

| What was broken | Effect | Fix |
| --- | --- | --- |
| Delete and expiry removed only the local copy. | Firestore kept chats after the user was told they were deleted. | Deletion reaches Firestore first, and a failure can be retried. Expired chats are removed too. |
| Saved chats had no expiry in Firestore. | Cloud retention could not be enforced. | Each document now carries `expires_at`. |
| The consent text said nothing about outside services. | Users could not make an informed choice. | The privacy panel explains the AI and speech services and the cloud copy. |
| Privacy controls were hidden on phones. | Mobile users could not reach consent or export. | They are available at every width. |
| The Firestore write ran before the reply was sent. | A slow write delayed the answer by up to 10 seconds. | The reply goes first, and the write finishes after it. |
| The chat limit was 5 per minute per IP address. | Normal intake hit the limit, and people on one network shared it. | 30 per minute per session, configurable, with a real `Retry-After`. |
| `/docs` and `/openapi.json` were public in production. | Unneeded exposure. | They are off when `APP_ENV` is production. |
| The Firebase key path depended on the working directory. | Starting from another folder silently turned off cloud saving. | The path is project relative and configurable. |
| There was no health check, and info logs were never configured. | Nobody could tell which index or mode was live. | `/health` reports status without secrets, and each run logs its route and timing without message text. |
| Large uploads were read before the size check. | Wasted memory and disk. | Middleware rejects an oversized `Content-Length` before the form is parsed. |

## Interface

| What was broken | Fix |
| --- | --- |
| On a 360px phone the header overflowed and the send button was cut off. | Rebuilt the page as a flex layout with a compact header. |
| Pressing Enter in an Indian-language input method sent the message early. | Enter is ignored during composition. |
| Most of the interface stayed English in every language, and rate limit text showed Hindi to everyone else. | All 62 interface string groups are translated into 11 languages, and a test keeps them complete. |
| The page title was "frontend", and `lang` never changed. | Title, description, favicon, and `lang` are correct. |
| Odia used a code browsers do not know, and with no matching voice an English voice read Indian text. | Odia maps to `or-IN`. With no voice available, the app says so and shows text. |
| The text box did not grow, and focus was lost after each message. | It grows to 200px, and focus returns on devices with a mouse. |
| Voice transcripts were sent without review, and an empty transcript failed silently. | The words go into the input to check first. Empty results show a message. |
| Sessions were renewed for chat only. | Every call now renews through one helper. |
| Showing the eligibility or checklist card depended on the last message, and a result event with both dropped one. | Replies are updated by ID, and both cards are kept. |
| The display cleaner removed `>` and `_`, so "income > 2 lakh" lost its meaning. | Markdown is removed only where it really is Markdown. |
| Controls had no names, focus rings were removed, and contrast was low. | Controls are labelled, focus rings are back, and grey text is darker. |
| Evidence cards showed internal headers and raw Markdown. | Cards show a clean excerpt with translated labels. |
| The delete button used a refresh icon and reset the language to English. | It uses a bin icon and keeps the language. |
| The 677 KB logo loaded at 32px. | A 22 KB version is used. The favicon was still the Vite default and is now the project logo. |
| A random ID call failed on phones testing over plain HTTP. | A fallback generates the ID. |
| The API address broke the resume cookie on 127.0.0.1. | The default address follows the page's host. |
| The consent box snapped back during the session swap. | It updates at once and reverts only on failure. |

## Project

`requirements.txt` was UTF-16 and is now UTF-8 with the same 172 pins. The README described code that no longer exists, and its setup stopped after `git clone`, so it was rewritten. `.env.example` was missing and now lists every setting. CI picks up the new quality gates because they run with the backend tests.

## Decisions to check

The reply is sent whole after the number check, so there is no token streaming. Showing tokens first would let a rejected figure reach the screen, and the model writes three short sentences in about 2 seconds. The client shows progress stages instead.

Voice transcripts now wait for review, as the implementation plan asks. This adds one tap for people who prefer to only speak.

## Open items

These need your approval or a resource I do not have.

| Item | Why it matters | What is needed |
| --- | --- | --- |
| Firebase key permissions | The admin key sits in the project folder. Git history shows it was never committed, but I could not check what it is allowed to do. | Review its roles in the Firebase console. |
| Scheme source links | The data came from myScheme and is unverified, so every answer says official verification is needed and "likely" can never appear. Cards now link to the myScheme page and to a government address in the text, both labelled as not verified. | Review a sample of links by hand. |
| Groq capacity | Repeated evaluation runs used up the budget for `gpt-oss-120b` in one day. The app stays usable, but users then see sources without a summary. | A paid tier, or set `GROQ_ROUTER_MODEL` to a smaller model. `gpt-oss-20b` scored as well in the final run. |
| Firestore TTL | `expires_at` is written, but the cleanup policy lives in Firebase. | Turn on a TTL policy for `chats.expires_at`. |
| Better models | A multilingual embedding model and a cross-encoder reranker should lift paraphrase search. | Approve the downloads and a full reindex. |
| Native speaker review | I wrote the interface strings, and one Tamil test answer mistranslated a word. | A reviewer for each language. |
| Voice replies in every language | Browsers lack voices for several languages, such as Assamese. | Approve a paid text-to-speech service. |
| Trim dependencies | `gradio` and eight packages only it uses are out of `requirements.txt`. They are still installed in `.venv`. | A clean reinstall when convenient. |

## Cleanup for you to run

I do not delete files. These are safe to remove once you have reviewed them:

```powershell
Remove-Item frontend\src\App.css, frontend\src\assets\hero.png, frontend\src\assets\react.svg, frontend\src\assets\vite.svg
Remove-Item frontend\public\favicon.svg, frontend\public\icons.svg
Remove-Item -Recurse -Force data\browser-memory-*, data\npm-cache
Remove-Item -Recurse -Force scheme_db_versions\v1-07a6c6c484c1b05d, scheme_db_versions\v2-659cb1d94b51d4e7
```

`frontend/README.md` is still the Vite template, and `scheme_db` is unused while the matching version exists. Keep `scheme_db` until you are sure you want no fallback.
