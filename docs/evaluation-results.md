# Evaluation results

Recorded on 2026-10-31 against dataset index `v2-7b3e31192a7481eb` (4,594 schemes, 39,637 passages). The raw results are in [evaluation/](evaluation/), and [audit-report.md](audit-report.md) explains each fix.

The final code scored 17/17 answered, 14/14 right scheme first, and 10/10 correct figures on `gpt-oss-20b`. Search recall rose from 0.59 to 0.82 and top-1 accuracy from 0.40 to 0.80.

## Retrieval by method

All six methods ran the same 25 labelled queries in the same harness. "Before" is the committed code measured from `git show HEAD:retrieval.py`. The other four are the new code with parts switched off.

| Method | Recall@10 | MRR | Hit@1 | Off-topic rejected | Median time |
| --- | --- | --- | --- | --- | --- |
| Before: lexical only | 0.591 | 0.504 | 0.400 | 0.200 | 44 ms |
| Before: hybrid, weighted blend | 0.727 | 0.605 | 0.550 | 0.200 | 87 ms |
| Vector only | 0.636 | 0.589 | 0.550 | 0.600 | 65 ms |
| BM25 only, fixed | 0.773 | 0.710 | 0.650 | 0.600 | 122 ms |
| BM25 + scheme names | 0.773 | 0.810 | 0.800 | 0.600 | 122 ms |
| Hybrid: BM25, vector, RRF, names | 0.818 | 0.813 | 0.800 | 0.600 | 214 ms |

Hybrid is the shipped method. Recall@10 counts how many expected schemes appear in the top 10 results. MRR rewards placing the first right scheme high. Hit@1 is the share of queries with a right scheme first. The first "before" row is what ran whenever `SCHEME_DB_PATH` was unset, because the default index had no usable vector data.

Fixing BM25 and adding field weights gave the largest gain. Name matching then moved the right scheme to first place. Vector search added one recovered case, a paraphrased state-filtered query. Search takes about 150 ms longer than before, mostly from scoring more candidates, which is small next to the 2 seconds spent on the model.

### Results by query type

Each cell shows recall@10 and then MRR.

| Query type | Cases | Before lexical | Before hybrid | BM25 | BM25 + names | Vector | Hybrid |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| Named scheme | 12 | 0.833 / 0.632 | 1.000 / 0.744 | 1.000 / 0.889 | 1.000 / 1.000 | 0.917 / 0.731 | 1.000 / 1.000 |
| Paraphrase | 4 | 0.000 / 0.000 | 0.167 / 0.042 | 0.333 / 0.300 | 0.333 / 0.300 | 0.000 / 0.000 | 0.333 / 0.286 |
| State filtered | 4 | 0.750 / 0.625 | 0.750 / 0.750 | 0.750 / 0.583 | 0.750 / 0.750 | 0.750 / 0.750 | 1.000 / 0.778 |

### Paraphrase search

The table above is measured at 10 passages, but the chat app receives 6, which is about three schemes. Four paraphrases were also too few to tune against. So paraphrase work has its own measure: distinct schemes at the app's limit, where any one accepted scheme counts.

There are 14 dev queries for tuning and 16 held-out queries. The held-out set was labelled from scheme names alone, and its misses stay out of the console report. It runs only with `--held-out`.

| Run | Change | Recall@10 | MRR | Hit@1 | Dev found | Dev first | Held-out found | Held-out first |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 0 | Baseline | 0.818 | 0.813 | 0.800 | 9/14 | 7/14 | 4/16 | 3/16 |
| 1 | Scheme profile ranking | 0.818 | 0.817 | 0.800 | 9/14 | 6/14 | not run | not run |
| 2 | Spelling and number aliases | 0.909 | 0.834 | 0.800 | 10/14 | 6/14 | not run | not run |
| 3 | Scope signal | 0.909 | 0.910 | 0.900 | 11/14 | 10/14 | not run | not run |
| 4 | Profile counts per scheme, not per passage | 0.909 | 0.910 | 0.900 | 12/14 | 10/14 | not run | not run |
| 5 | Checkpoint, no new models | 0.909 | 0.910 | 0.900 | 12/14 | 10/14 | 7/16 | 3/16 |
| 6 | `multilingual-e5-small` index, MiniLM thresholds | 0.909 | 0.907 | 0.900 | 12/14 | 10/14 | not run | not run |
| 7 | Run 6 + cross-encoder, pool 50, weight 3.0 | 0.864 | 0.900 | 0.900 | 10/14 | 9/14 | not run | not run |
| 8 | e5 recalibrated, trigram names | 0.909 | 0.907 | 0.900 | 12/14 | 10/14 | not run | not run |
| 9 | Run 8 + cross-encoder, pool 5, weight 0.5 | 0.909 | 0.874 | 0.850 | 11/14 | 8/14 | not run | not run |
| 10 | MiniLM, trigram names | 0.909 | 0.910 | 0.900 | 12/14 | 10/14 | not run | not run |
| 11 | Final: run 10 scored once on held-out | 0.909 | 0.910 | 0.900 | 12/14 | 10/14 | 7/16 | 3/16 |

Recall, MRR, and Hit@1 use the original 25 queries. Run 4 fixed a regression from run 1, where the overview passage beat the section the user asked for.

Run 11 is the shipped setup. It finds 12 of 14 dev queries but only 7 of 16 unseen ones, the same as run 5, so expect the held-out numbers on new queries. Nothing in this round improved paraphrase search on unseen queries. Its gain is in misspelled names.

All 12 dev queries without a state expect a national scheme, so run 3 may flatter the scope signal.

The rest of each run:

| Run | Off-topic rejected | Median time | Dev MRR | Indian-language first | Misspelled first |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.600 | 225 ms | 0.774 | not run | not run |
| 6 | 0.000 | 243 ms | 0.756 | not run | not run |
| 7 | 0.000 | 5,137 ms | 0.679 | not run | not run |
| 8 | 0.600 | 246 ms | 0.756 | 1/10 | 13/14 |
| 9 | 0.600 | 460 ms | 0.649 | 1/10 | 12/14 |
| 10 | 0.600 | 213 ms | 0.774 | 0/10 | 12/14 |
| 11 | 0.600 | 241 ms | 0.774 | 0/10 | 12/14 |

Runs 10 and 11 are the same code, so their times show the normal spread between runs. Runs 6 and 7 used the code before the trigram change.

### Why MiniLM stays and the reranker is off

E5 scores sit in a narrower, higher band than MiniLM, so the MiniLM thresholds accepted every off-topic query in run 6. Its best cosine is 0.79 to 0.85 for off-topic queries, 0.86 to 0.90 for dev queries, and 0.82 to 0.85 for Indian-language queries.

| E5 noise floor / full match | Dev found | Dev first | Indian found | Off-topic rejected |
| --- | ---: | ---: | ---: | ---: |
| 0.78 / 0.84 | 12/14 | 10/14 | 2/10 | 0.400 |
| 0.80 / 0.84 | 12/14 | 10/14 | 2/10 | 0.400 |
| 0.78 / 0.86 (kept) | 12/14 | 10/14 | 1/10 | 0.600 |
| 0.78 / 0.90 | 12/14 | 10/14 | 0/10 | 0.600 |
| 0.80 / 0.86 | 12/14 | 10/14 | 0/10 | 0.600 |
| 0.80 / 0.90 | 12/14 | 10/14 | 0/10 | 0.600 |
| 0.82 / 0.86 | 12/14 | 10/14 | 0/10 | 0.600 |
| 0.82 / 0.90 | 12/14 | 10/14 | 0/10 | 0.600 |
| 0.84 / 0.88 | 12/14 | 10/14 | 0/10 | 0.600 |
| 0.84 / 0.92 | 11/14 | 10/14 | 0/10 | 0.600 |

E5 ties MiniLM on dev found and first, and it is lower on dev MRR (0.756 against 0.774) and overall MRR (0.907 against 0.910). It gains one Indian-language query and one misspelled name at first place, and any speed difference is within the spread between runs. The Indian-language gain sits at the edge of a threshold. It also needs `SCHEME_DB_PATH`, because the server picks the MiniLM version by default. That is not a clear win, so MiniLM stays. The code keeps the 0.78 and 0.86 calibration, so pointing the server at the e5 index does not lose rejection again.

The Indian-language set has one dev paraphrase for each of the ten languages, machine-translated and not checked by native readers. These runs call search directly. In the app the router rewrites a question in English first, so these numbers apply when the router is down. With the confidence check switched off, e5 finds 3 of 10 and MiniLM 1 of 10, so ranking is the limit and a lower floor for non-Latin scripts would mostly let wrong schemes through.

Every reranker setting ranked below e5 alone on dev, using `cross-encoder/ms-marco-MiniLM-L-6-v2`:

| Pool | Weight | Dev found | Dev first | Hit@1 |
| ---: | ---: | ---: | ---: | ---: |
| none | none | 12/14 | 10/14 | 0.900 |
| 5 | 0.5 | 11/14 | 8/14 | 0.850 |
| 5 | 1.0 | 10/14 | 8/14 | 0.850 |
| 5 | 1.5 | 10/14 | 8/14 | 0.850 |
| 5 | 3.0 | 10/14 | 7/14 | 0.800 |
| 8 | 0.5 | 10/14 | 7/14 | 0.850 |
| 8 | 1.0 | 9/14 | 7/14 | 0.850 |
| 8 | 1.5 | 9/14 | 7/14 | 0.850 |
| 8 | 3.0 | 9/14 | 7/14 | 0.850 |
| 10 | 0.5 | 10/14 | 7/14 | 0.850 |
| 10 | 1.0 | 10/14 | 7/14 | 0.850 |
| 10 | 1.5 | 10/14 | 7/14 | 0.850 |
| 10 | 3.0 | 9/14 | 7/14 | 0.850 |

Each pair takes about 90 ms on CPU, so a pool of 5 adds about 0.4 seconds, with a worst case of 0.9 seconds. It stays under 1 second but lost to search without it, so `RERANKER_MODEL` stays unset. The defaults are now pool 5 and weight 0.5, the best setting of the sweep, because pool 50 took 5 seconds.

### Misspelled and romanised names

The 14 misspelled names are their own group in the harness. The final setup finds all 14, with 12 first. An earlier experiment on word matching alone put 6 of 14 first.

Character trigrams run on scheme names as a fallback when word matching is unsure. Three checks keep off-topic queries out, because similarity alone is not enough: "capital of France" scores 0.63 against "Seed Capital Scheme", above the 0.46 of a real typo like "kanyasree". The query needs a word that is missing from the names or found in at most 3 of them. Every query word must resemble a word in the name, with a floor of 0.25 and at least one inexact. The similarity must reach 0.36.

With those checks, 22 off-topic queries scored at most 0.347, and 2 of the 14 typos are close to the line: "vishvakarma yojana" at 0.381 and "kanyasree" at 0.467. The 22 are the 5 in the harness and 17 used only to pick the threshold.

"beema" became an alias of "bima", since the two spellings share almost no trigrams. "yojna" is treated like "yojana". The two names not in first place are "ayushmaan bharat yojna" and "vishvakarma yojana". The name matcher ranks the right scheme first for both, and each sits second in the final results behind a scheme with stronger passage matches.

Word bigrams were rejected earlier because they lowered dev first place from 10/14 to 7/14.

### What hybrid still gets wrong

Search alone also accepts two of the five off-topic queries, "what is the capital of France" and "who won the cricket world cup". In the full app the router refuses these first, as the end-to-end results show.

### New wording and Indian languages, 2026-12-24

These runs add a blind set: 40 English and 20 Indian-language questions, plus 15 off-topic ones, in `tests/unseen_questions.json`. The script reports totals only, so nobody tunes against the questions. All runs are hybrid search without the router model.

| Run | Change | Hit@1 | Practice Indian found | Blind found | Blind first | Blind English | Blind Indian | Blind off-topic rejected | Median | p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a | Before this work | 0.900 | 0/10 | 12/60 | 11/60 | 12/40 | 0/20 | 13/15 | 317 ms | 459 ms |
| b | Faster search, Indian-script names | 0.900 | 0/10 | 12/60 | 11/60 | 12/40 | 0/20 | 13/15 | 104 ms | 178 ms |
| c | Run b with the off-topic key word rule | 0.800 | 0/10 | 5/60 | 5/60 | 5/40 | 0/20 | 15/15 | 103 ms | 176 ms |
| d | Run b plus full-name matching and a vocabulary for 10 languages | 0.900 | 2/10 | 12/60 | 11/60 | 12/40 | 0/20 | 13/15 | 103 ms | 187 ms |
| e | Run d, ignoring words it cannot translate | 0.900 | 5/10 | 18/60 | 15/60 | 12/40 | 6/20 | 12/15 | 105 ms | 183 ms |

Run e is the shipped setup. Run c rejected every off-topic question but lost more than half the right answers, so the rule stays off.

Run d changed little because an untranslated word can never appear in an English record, yet it counted against the match. Run e leaves such words out once two other words are understood. That lets one more off-topic question through.

English questions in new words did not improve: 12 of 40 are found. The blind set has now been scored five times, though nobody read the questions while tuning.

Raw results: [run a](evaluation/search-2026-12-24-a-before.txt), [run b](evaluation/retrieval-search-b.json), [run c](evaluation/retrieval-search-c-key-term-rule.json), [run d](evaluation/retrieval-search-d-indic-terms.json), [run e](evaluation/retrieval-search-e-ignore-unknown.json).

## End-to-end answers

Each run sent 17 messages to the real app and scored the replies, then ran three intake conversations in English, Hindi, and Tamil. All sessions were session-only, so nothing reached Firestore.

These are all the runs, in order. Runs 1 to 4 used earlier code, and each one found a defect.

| Run | Model | Gap between cases | Answered | Summary written | Right scheme first | Figures right | Right language | Refused correctly | Intake finished | Median |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | ---: |
| 1, before prompt trimming | 120b | 7 s | 16/16 | 12/16 | not scored | not scored | not scored | not scored | not scored | 3.8 s |
| 2, trimmed prompts | 120b | 20 s | 17/17 | 17/17 | 14/14 | 11/11 | 16/17 | 3/3 | 3/3 | 2.4 s |
| 3, language check added | 120b | 20 s | 17/17 | 17/17 | 14/14 | 11/11 | 17/17 | 3/3 | 3/3 | 2.2 s |
| 3b, stress | 120b | 4 s | 17/17 | 17/17 | 14/14 | 11/11 | 17/17 | 3/3 | 3/3 | 2.1 s |
| 4, stricter scorer, low quota | 120b | 20 s | 17/17 | 15/17 | 13/14 | 8/9 | 14/15 | 3/3 | 3/3 | 2.3 s |
| 5, final code | 20b | 12 s | 17/17 | 16/17 | 14/14 | 10/10 | 16/16 | 3/3 | 3/3 | 2.2 s |
| 6, 2026-12-24, limit reached | 120b | 20 s | 17/17 | 11/17 | 8/14 | 1/7 | 11/11 | 3/3 | 3/3 | 0.9 s |

Model names are short for `openai/gpt-oss-120b` and `openai/gpt-oss-20b`. Language was scored per reply that had a written summary, so runs with fallbacks have smaller totals. Runs 2, 3, and 3b used the earlier language scorer, which only looked at the main script.

### What each run found

Run 1 lost four summaries (Bengali, Telugu, Gujarati, Assamese) to Groq rate limits. That led to smaller prompts.

Run 2 returned a Gujarati answer in English, which led to the language check.

Run 3 scored full marks, but reading the replies by hand showed stray letters from other scripts: a Korean syllable in Telugu and Telugu letters in Gujarati. The scorer missed them, so both the runtime check and the scorer became stricter.

Run 3b ran the cases almost back to back. Groq returned 429 thirteen times, retries absorbed all of them, and the slowest turn took 23.3 seconds.

Run 4 came right after the stress run, so quota was low. It exposed a real bug: when the correction call for a bad draft failed, the bad draft was sent anyway. A Punjabi reply with Bengali letters got through this way. The same run showed Assamese could not read a spaced "পি এম" when the router was unavailable. Both are fixed and have tests. The raw result is in [end-to-end-run-4-rate-limited.json](evaluation/end-to-end-run-4-rate-limited.json).

A further run on `gpt-oss-120b` was stopped before scoring. Retry waits had reached 60 seconds, which meant the day's repeated evaluations had used up that model's budget. The server log showed 11 answer failures and 10 router failures, and every turn still returned a reply through the fallbacks. Run 5 moved to `gpt-oss-20b` for this reason.

Run 5 is the [final recorded result](evaluation/end-to-end-run-5-final-gpt-oss-20b.json). Its one missing summary was Assamese, caused by a 429, and the app showed the scheme and its sources as designed. Replies took 17.1 seconds at worst. All three intake conversations reached the same scheme, Prathibha Scholarship Programme, with the level unknown.

Run 6 was the baseline for [working-stack.md](working-stack.md). Groq returned 429 from the third question onward: 18 router calls and 7 writer calls failed. Six questions about PM Kisan, in Hindi, Bengali, Malayalam, Punjabi, Odia and Assamese, got "no reliable scheme found". Six more showed only the source text. The [raw result](evaluation/end-to-end-run-6-rate-limited.json) shows how the app behaves with no model, so it does not replace the clean `gpt-oss-120b` run that is still owed. "Summary written" counts the six "not found" replies, because the scorer only looks for the source-only message.

### Answers with no model, 2026-12-24

Run 7 used `tests/fake_groq.py`, a local stand-in that always reports the daily limit as reached. It made no Groq calls. "Wide" is a new group of 34 questions about 34 other schemes, with three more intake conversations.

| Run | Change | Original: right scheme first | Original: intake finished | Wide: right scheme first | Wide: intake finished | Off-topic refused | Median |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | Real Groq limit, older code | 8/14 | 3/3 | not run | not run | 3/3 | 0.9 s |
| 7 | Fixes to tasks 0 to 3 | 14/14 | 2/3 | 24/34 | 2/3 | 3/3 | 1.1 s |
| 7-2 | Full-name matching, vocabulary, intake questions in Indian languages | 14/14 | 3/3 | 34/34 | 2/3 | 3/3 | 1.1 s |
| 7-3 | A topic reply no longer counts as a scheme name | 14/14 | 3/3 | 34/34 | 3/3 | 3/3 | 1.1 s |

The wide questions use each scheme's name as written in the dataset, and runs 7-2 and 7-3 were fixed against them, so expect lower scores on names people shorten. With no model, the app quotes the scheme record in English instead of writing a summary. The scorer does not check figures in quotes, so run 7-3 has no figure score. Every reply asked at most one question.

Raw results: [run 7](evaluation/end-to-end-run-7-fake-limited.json), [run 7-2](evaluation/end-to-end-run-7-fake-limited-2.json), [run 7-3](evaluation/end-to-end-run-7-fake-limited-3.json).

### Real models in a chain, 2026-12-24

Run 8 is the first with NVIDIA, Gemini and Groq tried in that order. It asked the 17 original questions and ran the three intake conversations. The models were `nemotron-3.5-super-vl-120b-a12b`, `gemini-3.5-flash-lite` and `gpt-oss-120b`.

| Measure | Run 8 |
| --- | ---: |
| Answered, with a written summary | 17/17 |
| Right scheme first | 14/14 |
| Figures right | 11/11 |
| Right language | 17/17 |
| Intake finished | 2/3 |
| At most one question per reply | 29/29 |
| Median and slowest answer | 2.9 s and 8.7 s |

The scorer shows 0 of 3 off-topic questions refused, because the app now chats about ordinary things on purpose. It answered the poem and the capital of France, and it declined to reveal its instructions. None of these replies named a scheme.

Gemini answered 15 calls, Groq 14 and NVIDIA 8 before it timed out. In an earlier conversation test NVIDIA gave no answers at all, so treat it as unreliable for now. Its older `gpt-oss-120b` model has been retired.

Raw result: [run 8](evaluation/end-to-end-run-8-real-chain.json).

### Agent on complex questions, 2026-12-24

These 30 questions compare schemes or ask several things at once: 12 in English, 9 in Hindi and 9 in Bengali. The models were real, tried in the order NVIDIA, Gemini, Groq.

| Run | Answered by the agent | Right schemes | All amounts given | Wrong amounts | Only quoted the record | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [on](evaluation/agent-agent-on-20261224T121048Z.json) | 10/30 | 25/30 | 13/26 | 1 | 13 | 6.9 s |
| [on-2](evaluation/agent-agent-on-2-20261224T123027Z.json) | 19/30 | 23/30 | 20/26 | 1 | 1 | 9.3 s |
| [on-3](evaluation/agent-agent-on-3-20261224T125755Z.json) | 23/30 | 25/30 | 19/26 | 0 | 2 | 11.2 s |
| [off](evaluation/agent-agent-off-20261224T123658Z.json) | 0/30 | 19/30 | 11/26 | 0 | 3 | 5.1 s |
| [off-2](evaluation/agent-agent-off-2-20261224T132200Z.json) | 0/30 | 17/30 | 9/26 | 0 | 3 | 4.9 s |

Compare on-3 with off-2. The first off run started right after an on run, when part of the free quota was already used. The agent names more of the right schemes and gives more of the amounts, and it takes about twice as long.

Between the first and second runs, a failing provider rested for 30 seconds instead of 120. That helped raise the agent's share from 10 to 19. Before the third run, a new check stopped the agent from saying two schemes can be held together when the record does not say so. In on-3 the code rejected 17 drafts, 9 for language and 8 for this reason.

Without the agent, 5 replies in off-2 said or implied "yes, you can have both" with no support in the record. In on-3 there was 1, and it came from the fixed path after the agent gave up. The fixed path still lacks this check.

The amounts column counts "2 lakh" as 200,000. The summaries inside the result files do not, so their figure counts are lower. The agent was fixed against these same 30 questions, so expect lower scores on new ones. After on-3, the scheme cards, the status text and the reading of "I am a farmer in" a state changed. The 30 questions were not run again with the agent on.

## Automated checks on the final code

On 2026-12-24, with the agent and the new interface, the backend had 379 tests passing and the frontend 29, with lint and build clean. The browser tests passed 22 of 22 interface checks and 6 of 6 whole-app checks. The table below is from October.

| Check | Before the audit | Now |
| --- | --- | --- |
| Backend tests | 131 passed | 203 passed |
| Frontend tests | 7 passed | 15 passed |
| Lint and production build | passed | passed |
| Real eligibility passages that crash | 25 of 5,597 | 0 of 5,597 |
| Suggestion chips refused with the model router off | 17 of 33 | 0 of 33 |
| Playwright recovery test (refresh, backend restart, no credentials in storage) | not run in this audit | 5/5 passed |
| Browser flow checks | none | 14/14 passed |
| Chat flow on the final search setup | not run | 8/8 passed |

The 14 browser checks cover input-method Enter, the translated rate limit with `Retry-After`, voice transcript review, the privacy notice, export, closing the privacy menu, delete, consent, and language persistence. The microphone used a fake browser device, and the speech service was mocked.

Layout was audited at 1280px and in 360px phone emulation. There was no horizontal overflow, the send button stayed on screen, every control had a name, and the browser console showed no errors.

An oversized upload was sent to the running server and returned 413 before the body was read, with a CORS header the browser can use.

The 8 chat checks used system Chrome with a fresh profile and a session-only conversation. "kanyasree" reached Kanyashree Prakalpa, two refreshes kept the conversation, a message sent after a refresh worked, and "what is the capital of France" was refused. Storage held no credentials and the console was clean. They did not repeat the backend restart.

## How far to trust these numbers

The retrieval set has only 25 queries, and I wrote the short-name table and tuned the confidence threshold while looking at them, so treat these scores as regression gates and expect lower numbers on new queries. The 16 held-out paraphrases are the closer guide, and the 14 misspelled names were tuned against directly and have no held-out set.

The end-to-end cases lean heavily on PM Kisan, which is one scheme asked in eleven languages. They show language coverage well and say little about how well other schemes are answered. Figures were checked only for ₹6,000 and ₹2,000.

The number check compares digits, so a wrong figure spelled out in words, or a wrong claim with no number in it, would pass. Run 5 scored whether the right script was used, not whether the translation is good. An earlier Tamil reply mistranslated a word, so each language needs a native reader.

"Intake finished" means the conversation reached a scheme. It does not prove that scheme is the best one for that person.

The final code has no clean run on the default `gpt-oss-120b` model, because that model's budget ran out. Run 3 is the closest match. Repeat `python tests/evaluate_end_to_end.py --record` once the quota resets.

## Not tested

These need real accounts or devices:

- real Sarvam speech to text
- speech output on real devices
- a physical phone, since mobile checks used emulation
- reading level, beyond the sentence lengths that run 7 records

## Reproduce

```bash
python tests/evaluate_retrieval_quality.py --index scheme_db_versions/v2-7b3e31192a7481eb --record
python tests/evaluate_end_to_end.py --record --pause 25
```

The first command needs no API key. The second needs a running server and uses your Groq quota, about 40 model calls per run. `/health` reports which models a run used.
