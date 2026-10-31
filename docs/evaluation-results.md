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

Recall, MRR, and Hit@1 use the original 25 queries. Run 4 fixed a regression from run 1, where the overview passage beat the section the user asked for. Search takes about 225 ms, roughly 10 ms more than the previous code.

Run 5 finds 12 of 14 dev queries but only 7 of 16 unseen ones, and first place on the held-out set did not move, so expect the held-out numbers on new queries.

All 12 dev queries without a state expect a national scheme, so run 3 may flatter the scope signal.

A multilingual embedding model and a reranker come next. The code supports both, has only been tested with stand-ins, and leaves them off until the models are downloaded. The `all-MiniLM-L6-v2` score thresholds will need recalibrating for a new embedding model.

### What hybrid still gets wrong

Search alone also accepts two of the five off-topic queries, "what is the capital of France" and "who won the cricket world cup". In the full app the router refuses these first, as the end-to-end results show.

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

Model names are short for `openai/gpt-oss-120b` and `openai/gpt-oss-20b`. Language was scored per reply that had a written summary, so runs with fallbacks have smaller totals. Runs 2, 3, and 3b used the earlier language scorer, which only looked at the main script.

### What each run found

Run 1 lost four summaries (Bengali, Telugu, Gujarati, Assamese) to Groq rate limits. That led to smaller prompts.

Run 2 returned a Gujarati answer in English, which led to the language check.

Run 3 scored full marks, but reading the replies by hand showed stray letters from other scripts: a Korean syllable in Telugu and Telugu letters in Gujarati. The scorer missed them, so both the runtime check and the scorer became stricter.

Run 3b ran the cases almost back to back. Groq returned 429 thirteen times, retries absorbed all of them, and the slowest turn took 23.3 seconds.

Run 4 came right after the stress run, so quota was low. It exposed a real bug: when the correction call for a bad draft failed, the bad draft was sent anyway. A Punjabi reply with Bengali letters got through this way. The same run showed Assamese could not read a spaced "পি এম" when the router was unavailable. Both are fixed and have tests. The raw result is in [end-to-end-run-4-rate-limited.json](evaluation/end-to-end-run-4-rate-limited.json).

A further run on `gpt-oss-120b` was stopped before scoring. Retry waits had reached 60 seconds, which meant the day's repeated evaluations had used up that model's budget. The server log showed 11 answer failures and 10 router failures, and every turn still returned a reply through the fallbacks. Run 5 moved to `gpt-oss-20b` for this reason.

Run 5 is the [final recorded result](evaluation/end-to-end-run-5-final-gpt-oss-20b.json). Its one missing summary was Assamese, caused by a 429, and the app showed the scheme and its sources as designed. Replies took 17.1 seconds at worst. All three intake conversations reached the same scheme, Prathibha Scholarship Programme, with the level unknown.

## Automated checks on the final code

| Check | Before the audit | Now |
| --- | --- | --- |
| Backend tests | 131 passed | 185 passed |
| Frontend tests | 7 passed | 15 passed |
| Lint and production build | passed | passed |
| Real eligibility passages that crash | 25 of 5,597 | 0 of 5,597 |
| Suggestion chips refused with the model router off | 17 of 33 | 0 of 33 |
| Playwright recovery test (refresh, backend restart, no credentials in storage) | not run in this audit | 5/5 passed |
| Browser flow checks | none | 14/14 passed |

The 14 browser checks cover input-method Enter, the translated rate limit with `Retry-After`, voice transcript review, the privacy notice, export, closing the privacy menu, delete, consent, and language persistence. The microphone used a fake browser device, and the speech service was mocked.

Layout was audited at 1280px and in 360px phone emulation. There was no horizontal overflow, the send button stayed on screen, every control had a name, and the browser console showed no errors.

An oversized upload was sent to the running server and returned 413 before the body was read, with a CORS header the browser can use.

## How far to trust these numbers

The retrieval set has only 25 queries, and I wrote the short-name table and tuned the confidence threshold while looking at them. There is no held-out set, so treat these scores as regression gates and expect lower numbers on new queries.

The end-to-end cases lean heavily on PM Kisan, which is one scheme asked in eleven languages. They show language coverage well and say little about how well other schemes are answered. Figures were checked only for ₹6,000 and ₹2,000.

The number check compares digits, so a wrong figure spelled out in words, or a wrong claim with no number in it, would pass. Run 5 scored whether the right script was used, not whether the translation is good. An earlier Tamil reply mistranslated a word, so each language needs a native reader.

"Intake finished" means the conversation reached a scheme. It does not prove that scheme is the best one for that person.

The final code has no clean run on the default `gpt-oss-120b` model, because that model's budget ran out. Run 3 is the closest match. Repeat `python tests/evaluate_end_to_end.py --record` once the quota resets.

## Not tested

These need real accounts or devices:

- saving to and deleting from real Firestore, which ran only through session-only chats
- real Sarvam speech to text
- speech output on real devices
- a physical phone, since mobile checks used emulation
- reading level and the one-question rule, which no metric measures yet

## Reproduce

```bash
python tests/evaluate_retrieval_quality.py --index scheme_db_versions/v2-7b3e31192a7481eb --record
python tests/evaluate_end_to_end.py --record --pause 25
```

The first command needs no API key. The second needs a running server and uses your Groq quota, about 40 model calls per run. `/health` reports which models a run used.
