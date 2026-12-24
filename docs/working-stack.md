# Working stack

Work happens from the top down. When a task is finished, fill in its "After" number on the scoreboard and tick it here. Baseline recorded on 2026-12-24 at commit `77a8afb`.

## Scoreboard

"First version" is the code before the October audit, taken from [evaluation-results.md](evaluation-results.md). "Now" was measured on 2026-12-24 unless a note says otherwise. Targets are goals, not results.

### Search

| Metric | First version | Now | Change so far | Target | After |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recall@10, 25 labelled queries | 0.591 | 0.909 | +54% | 0.95 | 0.909 |
| MRR | 0.504 | 0.910 | +81% | 0.93 | 0.910 |
| Right scheme first (Hit@1) | 0.400 | 0.900 | +125% | 0.92 | 0.900 |
| Off-topic queries rejected by search | 1 of 5 | 3 of 5 | +200% | 5 of 5 | 3 of 5 |
| Reworded questions found, unseen set | 4 of 16 | 7 of 16 | +75% | 12 of 16 on a new set | |
| Reworded questions with the right scheme first, unseen set | 3 of 16 | 3 of 16 | none | 8 of 16 on a new set | |
| Indian-language questions found without the router model | not measured | 0 of 10 | | 6 of 10 | 5 of 10 |
| Misspelled scheme names found | not measured | 14 of 14 | | 14 of 14 | 14 of 14 |
| Median search time | 44 ms | 299 ms | 6.8 times slower | under 150 ms | 105 ms |

The unseen-set numbers are from 2026-10-31. That set has now been scored more than once, so new work needs a new one. Its first column is the run 0 baseline, which already had the repaired search. The 299 ms run shared the CPU with other checks; the October run measured 241 ms.

### Correctness

| Metric | Now | Target | After |
| --- | ---: | ---: | ---: |
| Schemes with exclusion rules that the eligibility check ignores | 731 of 731 | 0 | 0 (11 hold only text such as "NA") |
| Schemes with age or income rules that conflict once merged | 94 | 0 | 0 |
| Schemes whose merged age rules nobody can satisfy | 9 | 0 | 0 |
| Schemes with an upper age limit read as a lower one | 11 | 0 | |
| Schemes with no rule the code can check except state | 2,830 of 4,594 (62%) | under 40% | 2,923 of 4,594 (64%), worse |
| Eligibility clauses the code can read | 9.1% | 25% | 8.0%, worse |
| Profile messages read correctly, hard cases | 3 of 25 | 23 of 25 | 102 of 102 on a larger set |

The 25 profile messages were picked to be difficult, so 3 of 25 says where the parser breaks. It is not an estimate of everyday accuracy.

### Database, speed and dependencies

| Metric | Now | Target | After |
| --- | ---: | ---: | ---: |
| Database time per turn, 1 user | 74 ms | under 20 ms | 1 ms |
| Database time per turn, 8 users at once | 635 ms | under 100 ms | 26 ms |
| Database time per turn, 32 users at once | 2,424 ms | under 300 ms | 99 ms |
| Stored workflow data per turn | 71 KB | under 15 KB | |
| Expired chats still stored in the local database | 4 of 4 | 0 | |
| Schemes with an official source link | 0 of 4,594 | 2,900 or more | 0 verified; 63% have an unverified government link |
| Known npm vulnerabilities, all packages | 12 (2 critical) | 0 | 0 |
| Known npm vulnerabilities, shipped packages | 4 (1 critical) | 0 | 0 |

### Full answers

| Metric | October, model available (run 5) | Now, Groq limit reached (run 6) | Target with the limit reached | After |
| --- | ---: | ---: | ---: | ---: |
| Right scheme first | 14 of 14 | 8 of 14 | 14 of 14 | 14 of 14 |
| Correct figures | 10 of 10 | 1 of 7 | no wrong figures | |
| Off-topic questions refused | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |
| Questions answered before the first 429 | not measured | 2 | not set | |
| Failed model calls | not recorded | 25 | under 3 | |

Run 5 used `gpt-oss-20b` and run 6 used the default `gpt-oss-120b`, so the two runs show different conditions, not a code regression. A clean `gpt-oss-120b` run is still owed.

Backend tests: 203 passed. Frontend tests: 15 passed. Lint and build passed. None of the problems below fails a test, so every fix needs a new test that fails first.

Empty "After" cells were not measured again. The answer scores in "After" come from a local stand-in that always reports the Groq limit as reached, so no model wrote them.

The two rows marked "worse" are the cost of tasks 1.2 and 1.3. The code now leaves a clause for a person to check when it cannot tell whose age or income it describes.

A new blind set of 60 questions and 15 off-topic ones gives the closest view of new wording:

| Blind set | Before | After |
| --- | ---: | ---: |
| Questions found | 12 of 60 | 18 of 60 |
| Indian-language questions found | 0 of 20 | 6 of 20 |
| English questions found | 12 of 40 | 12 of 40 |
| Off-topic rejected | 13 of 15 | 12 of 15 |

## Methods used so far

Search runs in this order for each question:

1. The router model rewrites the question as one English query.
2. BM25 scores passages by word match, with extra weight on scheme names and tags. A plural stemmer, spelling aliases and Indian-language aliases run before it.
3. A second BM25 index scores one short profile per scheme.
4. Vector search uses `all-MiniLM-L6-v2` embeddings in ChromaDB.
5. Reciprocal Rank Fusion merges the BM25 and vector rankings.
6. Name matching favours rare words, with character trigrams for misspellings.
7. A scope bonus favours national schemes when the state is unknown, and state schemes when it is known.
8. A confidence limit rejects weak results.

| Method tried | Result | Shipped |
| --- | --- | --- |
| Repaired BM25 with field weights | Largest single gain | Yes |
| Vector search with MiniLM | Recovered one more query | Yes |
| Reciprocal Rank Fusion | Replaced hand-set weights | Yes |
| Scheme name matching | Moved the right scheme to first place | Yes |
| Scheme profiles and scope bonus | Dev set went from 7 to 10 of 14 first | Yes |
| Character trigrams | 12 of 14 misspelled names first | Yes |
| `multilingual-e5-small` embeddings | Tied with MiniLM | No |
| Cross-encoder reranker | Worse at all 12 settings | No |
| Word bigrams | Worse, 7 of 14 first instead of 10 | No |

These have not been tried: several rewrites of one question merged with rank fusion, likely citizen questions generated for each scheme and added to the index, and translated scheme names in the index.

## Tasks

### 0. Keep answering when the Groq limit is reached

- [x] 0.1 Record which Groq limit was hit. The log shows only "RateLimitError", so the per-minute and daily limits look the same.
- [x] 0.2 Send routing to a smaller model through `GROQ_ROUTER_MODEL`, and try a second model before giving up on a summary.
- [x] 0.3 Match scheme names in every supported language without the model. In run 6, "PM Kisan" was not found in Hindi, Bengali, Malayalam, Punjabi, Odia or Assamese. Leftover grammar words such as "के" and "কৰক" pull the match score below the limit.
- [x] 0.4 Build a short answer from the source text when no model is available, in place of "I could not write a checked summary".

### 1. Stop wrong eligibility results

- [x] 1.1 Include exclusions in the eligibility check. 731 schemes list people who cannot apply, and the check never loads that section.
- [x] 1.2 Read "should not have completed the age of 60" as an upper limit. It is read as "at least 60" in 11 schemes, so the wrong people are ruled out.
- [x] 1.3 Stop merging rules that belong to different groups, such as separate ages for bride and groom or for each school class. One unmet rule marks the whole scheme "unlikely".
- [x] 1.4 Stop storing false profile facts. "मैं काम करने में असमर्थ हूँ" (I am unable to work) saves the state as Assam. "I am 12 pass" saves age 12. "My son age 5" saves the applicant's age as 5. "I do not live in Bihar" saves Bihar.
- [x] 1.5 Convert monthly income to yearly. "20000 per month" is stored as 20,000 a year, and "15-20 thousand monthly" as 15.
- [x] 1.6 Read facts offered in Indian languages. "मेरी उम्र 45 साल है" is ignored and the age is asked again.
- [x] 1.7 Tighten the number check. It accepts any figure below 13, such as a wrong "4% interest". It accepts a wrong amount if the user said it first. It also accepts "2,000 a year" when the source says 2,000 per instalment.

### 2. Bring the frontend and backend back in step

- [x] 2.1 Keep links in answers. The chat removes every web address, so "Apply at https://pmkisan.gov.in before 31 March" shows as "Apply at before 31 March".
- [x] 2.2 Answer a question asked during intake. "What is the Bihar Student Credit Card Scheme?" is taken as the answer "Bihar", and the app then asks for age.
- [x] 2.3 Let people skip a question. "No" repeats the same question without end.
- [x] 2.4 Read the whole message. Search and routing use only the first 500 of 4,000 allowed characters, so a question at the end of a long message is lost.
- [x] 2.5 Recover when a new session fails after deleting a chat or changing the save setting. The input stays locked until the page is reloaded.
- [x] 2.6 Update checklist items without posting English chat messages such as "Mark item 1 complete" in every language.
- [x] 2.7 Keep Marathi as Marathi. Typing Marathi while the app is in English switches it to Hindi.
- [x] 2.8 Fix voice input. Deleting the chat does not stop the microphone, a language changed during recording is ignored, and a recording cannot be discarded.
- [x] 2.9 Load browser voices before the first spoken reply, so an English voice does not read an Indian language.
- [x] 2.10 Translate the eligibility and checklist cards. Rule explanations such as "Age must be at least 18.", the safety note and the checklist steps are in English for every language.
- [x] 2.11 Split `App.jsx` and test it. The main component is 823 lines, and all 15 frontend tests cover helper files only.
- [x] 2.12 Add an error boundary, so one rendering error does not blank the page.

Tasks 2.5, 2.8 and 2.9 come from reading the code and still need a browser check.

### 3. Repair the chat database and privacy

- [x] 3.1 Remove expired chats on a schedule. They are removed only when someone opens a new session, so 24-hour chats from October are still stored.
- [x] 3.2 Overwrite deleted data. Deleted messages stay readable in the database file.
- [x] 3.3 Block writes to a deleted chat. A reply still running can save its state after deletion, and the expiry cleanup never finds it.
- [x] 3.4 Keep the local record when a cloud delete fails during cleanup. Today the record is removed anyway, so the cloud copy can no longer be found.
- [x] 3.5 Report an error when a saved chat is deleted while Firestore is unavailable. The app reports success and the cloud copy stays.
- [x] 3.6 Remove the single database lock, turn on write-ahead logging and keep fewer checkpoints.

Tasks 3.4 and 3.5 come from reading the code.

### 4. Add official source links

- [x] 4.1 Confirm where the dataset came from. This needs the project owner.
- [x] 4.2 Extract government links already present in the scheme text. 2,927 schemes (64%) contain a gov.in or nic.in address.
- [ ] 4.3 Review a sample by hand before any link is shown as official.
- [x] 4.4 Extract required documents. 4,052 schemes mention documents in the text, but the documents field is empty in all of them.

### 5. Improve search on new wording

- [x] 5.1 Write a new unseen set of at least 50 questions across many schemes and languages.
- [ ] 5.2 Try several rewrites per question, merged with rank fusion.
- [ ] 5.3 Try generated citizen questions in the index.
- [x] 5.4 Add Indian-language scheme names, so search still works when the router model is down.
- [x] 5.5 Cut search time.

Each trial gets its own row in [evaluation-results.md](evaluation-results.md), including the ones that fail.

### 6. Test answers properly

- [x] 6.1 Test at least 30 different schemes. 12 of the 17 answer cases ask about PM Kisan.
- [x] 6.2 Turn the 25 hard profile messages into a permanent test.
- [x] 6.3 Measure the one-question rule and reading level.
- [x] 6.4 Run the browser test in CI.

### 7. Prepare for production

- [ ] 7.1 Set `SESSION_SIGNING_KEY`, `CORS_ALLOWED_ORIGINS` and `APP_ENV`.
- [ ] 7.2 Choose hosting. The resume cookie works only when the frontend and API share a site.
- [x] 7.3 Change the limit of 10 new sessions per minute per IP address. Many Indian mobile users share one address.
- [x] 7.4 Update the npm packages with known vulnerabilities.
- [x] 7.5 No longer needed. Firebase was removed and chats are stored only in SQLite.
- [ ] 7.6 Add deployment files. The project has none.
- [x] 7.7 Add security headers. The API sends no content security policy, `X-Content-Type-Options` or frame protection.
- [ ] 7.8 Move rate limits to a shared store before running more than one server process. They are kept in memory now.
- [x] 7.9 Widen redaction. Voter ID numbers and phone numbers written as "9876 543210" are stored and sent to the model.

### 8. Clean up, last

- [x] 8.1 Remove `gradio` and other unused packages from `requirements.txt`.
- [ ] 8.2 Remove leftover template files and old browser test folders. The user runs the deletion commands, which are listed in [audit-report.md](audit-report.md).

### 9. Work added after the audit

- [x] 9.1 Try NVIDIA, then Gemini, then Groq for each model call.
- [x] 9.2 Show a "Before you apply" card with exclusions, clashes with other schemes, time limits and documents, each quoted from the record.
- [x] 9.3 Prove properties of the eligibility rules in Lean 4, and compare the Python code with them in CI.
- [x] 9.4 Add an agent for comparisons and questions with several parts. It has three read-only tools. Code checks its draft, and the fixed path answers when the draft fails.
- [x] 9.5 Rebuild the interface with shadcn/ui.
- [ ] 9.6 Test the agent on questions that were not used to fix it.

### What is still open

- 4.3: someone needs to review a sample of the links by hand.
- 4.4 covers 717 schemes whose FAQ clearly lists documents. In the last three samples of 40, 1 to 5 schemes had a wrong or broken item before the fixes that followed.
- 5.2: search accepts several rewrites, but the router does not produce them yet. Measuring this needs the real model.
- 5.3: generated questions also need the real model.
- 7.1, 7.2, 7.6: these depend on where the app will be hosted.
- 7.8: `RATE_LIMIT_STORAGE_URI` now accepts a shared store. Nobody has tested it with one.
- 8.2: the files to delete are listed in [audit-report.md](audit-report.md).

## Not checked

- Task 2.9 with real voices. The browser tests silence speech.
- Real voice input, spoken replies and physical phones.
- Translation quality, which needs a native reader for each language.
- Known vulnerabilities in the Python packages.

No secret files or secret-shaped strings were found in the Git history or tracked files.
