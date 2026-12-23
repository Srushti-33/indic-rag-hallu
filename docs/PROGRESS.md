# Progress log

Dated log of what was done, what broke, and what's next. Newest first.

---

## 2026-12-23

**Done**

- **Demo follow-up to #161.** A check that waits for a stopped one says so, and the wait has its own entry instead of counting as model loading. The four figures in `docs/figures/demo/` show the new layout: `scripts/screenshot_demo.sh` now takes 1600 by 1100 pixels, because the three panes fill the window, and starts without loading the models. The checked examples are still those of the 4 December run; they are made again after T64.
- **The annotation tool opens from Docker** (`--host`, guidelines §11), and the first labelling tasks are handed out: the Hindi judge probe (#177), the practice round (#178) and the Marathi claim cuts (#166).
- **Our system against each baseline on the same test answers (T74, D-080).** `scripts/compare_systems.py` gives the difference of every metric with a paired interval, per language and pooled, and how often B5 could not place its flagged words. Tested with stand-in models; it needs the finished test run (T71).
- **From the annotators' files to the gold set (T70, D-079).** `scripts/build_gold.py`: `adjudicate` lists the answers that need a final decision, `build` writes the labelled gold file only when every answer has a label, `agreement` reports kappa and alpha before adjudication with intervals. Tested on made-up labels; no gold answer is labelled yet. Open: who gives the final label in each language.
- **T61 session 2 of 3 done: Bengali, Tamil and Malayalam (D-047).** Run `20261222-222609-t61-translate-885e371b` kept 957 (bn), 923 (ta) and 925 (ml) of 1,000 responses; every record was read back through the schema. Tamil and Malayalam lose about as many responses with several hallucinated spans as Punjabi. Translated so far: all but te and kn, which are session 3.
- **The one test run is specified and coded, before any detector ran on a test answer (D-078, T71).** `scripts/run_test_eval.py`: `freeze` copies every val decision into a committed file, `run --rehearse` must give the val numbers again, `run --final` works once per language and set, `pool` combines the languages and writes the inputs of the objective 05 figures. Tested with stand-in models only. Open: ours + C3 (T63/T64), and which val set gives the thresholds for the human gold answers.
- **Hindi claims are cut at और / तथा / एवं only after a finite verb (D-077, T53).** It replaces the list guard, which still cut pairs without a comma. On the 312 stored val answers the rules now make 23 cuts instead of 56 (`results/m1/claim_cuts_hi.json`). Known miss: verbs that are not listed. The README's Hindi numbers are from the old rule until T64. Next: the maintainer checks `docs/claim_cuts_hi.md`.
- **Code for three later tasks, one PR each, no new results.** Paper tables: `scripts/export_paper.py` (T77, D-074), tried on the committed val results. Objective 05 figures: `analysis/retrieval_vs_halluc.py` (T75, D-075), tested on made-up inputs only. Model card for the C3 aligner: `scripts/make_model_card.py` (T79, D-076), tested on made-up inputs only. Open question for T75: who labels the seven languages without a gold set.
- **T61 session 1 of 3 done: Punjabi and Gujarati (D-047).** Run `20261222-125159-t61-translate-4b912590` kept 924 (pa) and 962 (gu) of 1,000 responses; every record was read back through the schema. Punjabi drops more responses with several hallucinated spans than the other languages. Translated so far: hi, mr, pa, gu. Next: the Hindi judge probe (T62), then T61 session 2 (bn, ta, ml).

---

## 2026-12-22

**Done**

- **Marathi claims are cut at आणि / व / तसेच only after a finite verb (D-073, T53).** The Hindi list guard was measured first and leaves most of the wrong cuts, which are pairs without a comma. On the 358 stored val answers the rules now make 19 cuts instead of 113 (`scripts/measure_claim_cuts.py`, `results/m1/claim_cuts_mr.json`). Known miss: past-tense verbs that are not listed. Next: a Marathi speaker fills in `docs/claim_cuts_mr.md`; the same question is measured for Hindi; `guard_natural.json` is made again before T64.
- **T62 judge probe set up (D-072), not yet run.** The B3 judge said NO to 169 of 172 answers on its first run, so before any scale-up it labels 150 Hindi train answers made under degraded retrieval, and a person checks 40 of them blind against a pass mark fixed first. `scripts/t62_probe.py` (`sample`, `score`); the GPU runner's active commands are now the probe's, with the T61 run lines commented.
- **Evidence attribution measured (Hindi val pilot, no model rerun).** `scripts/analyze_attribution.py` writes `results/m1/attribution_val_hi.json` from run `20261220-152639`. Of 127 SUPPORTED claims in faithful answers (verbatim gold-passage sentences), 90 point at the gold passage and 37 at a passage that does not contain the claim; for 36 of the 37 the gold passage also passes its fold's entail threshold, so the verdict mostly holds and the citation is what misses. "Does not contain the claim" means word for word: whether a cited passage states it in other words is not measured. 22 of the 37 cited passages are longer than the gold one (not a test of why). The rule (`best_passage_id` = most entailing passage) is unchanged: a word-overlap rule would score perfectly on this set by construction, so it must be judged on natural answers. Next: decide the attribution rule.
- `@claude` reviews are set to `claude-sonnet-5-6` at medium effort (`claude.yml`, D-045); the action pin moves to `42fe31c`, whose CLI (2.1.355) knows that model. The workflow runs from `main`, so it takes effect after the merge; check the model in the log of the first review after that.

---

## 2026-12-21

**Done**

- Demo redesign (UI only): three panes (left sidebar with examples, how it works and legend; middle question, answer, Generate and Check; right result gauge, claim cards and evidence with score rings); the sidebar closes to an icon rail (the logo reopens it); the sidebar and result panel scroll on their own while the middle stays fixed; a light theme (default) and a dark theme, chosen on the Settings page, which follows it; a new logo and tab icon; a live check clears the sidebar's example selection. Review fixes (PR #161): the data label (`source_note()`: val answers, synthetic injected errors, run ID, commit, thresholds) is shown again at the top of the Result panel and in the exported report; the report also names the question; example chips are named from each example's own label; the page uses system fonts and makes no request to an outside font service. The claims table is now cards (`render_claim_cards`) because a table does not fit the narrow panel, and the `viz.py` renderers take their colours from CSS variables. Detector, thresholds, retrieval, generation and `results/` are unchanged; a live Check, Generate and Export report were run in the new page. The figures in `docs/figures/demo/` are the old layout and need regenerating with `scripts/screenshot_demo.sh` before reuse. Second round of review fixes: Settings fits a phone; the Scores tab shows each claim's NLI scores against every retrieved passage (`render_score_matrix`); a date mismatch is marked like a number mismatch; "Edit answer" can be cancelled back to the checked answer; a live check resets the example selection, note and last-run box as it starts; the report carries the question the shown result was made for, and the data label only for a checked example; unused `_SHOW` removed. Third round (CodeRabbit on 212abe0): "Export report" saves only a finished result; a passage without a retrieval score shows a dash in the Scores tab; the report, cancel-edit and used-passage tests now check behaviour (the script tests run where Node is installed; the dev and CI image has none, so they are skipped there). Own review before re-review: a phone can scroll the page again (the lock was scoped away by Gradio's CSS prefixing and now sits in `<head>`); choosing an example or New check cancels a running check; an empty answer is rejected before anything is reset; icon buttons and tabs are named for screen readers and the example radios are reachable by keyboard; the selected chip shows in the dark theme; darker grey text in the light theme; dead CSS removed.
- **Marathi claim-splitting native review (#147, D-044, T53).** Reviewed all 14 supplied examples: 4 right, 7 wrong and 3 unsure. Reviewed the included and excluded conjunctions and recommended retaining the leading हा in row 12. Checked six additional AI-assisted, native-speaker-validated Marathi sentences in Docker. Added four regression tests for correctly handled examples; the two incorrect cuts are to be documented in the PR. The Marathi review status remains `pending`. No changes to the decomposition rules, algorithm or `results/`.
- **GPU runner ready for T61 session 1 of 3 (pa, gu).** `notebooks/gpu_runner.ipynb` now runs the IndicTrans2 environment, the RAGTruth download and `translate_ragtruth.py run --langs pa gu --require-clean` (about 7-9 h by the D-047 estimate). The Hindi val commands are kept as comments, marked done. Sessions 2 (bn ta ml) and 3 (te kn) are commented lines; commit each session's `ragtruth_translation.json` summary to `main` before starting the next, because the run merges it per language. Next: start session 1 on Kaggle.

---

## 2026-12-20

**Done**

- **First B3/B4 session on Kaggle done (T58/T59/T64, D-064).** Smoke run (33 min) and full Hindi val run (106 min) completed on `main` at `9bc02b5`, clean tree, so the Hindi claims use D-069/D-070. `results/m1/val_hi.json` is replaced and the README table regenerated by `make_tables.py`; it now has B3, B4 (max token entropy, CCP) and the `bge-m3` retrieval row. All 172 judge replies parsed.
- **B3 reading, before anyone tunes it.** The Gemma judge answers NO (nothing unsupported) for 169 of 172 answers, and its P(YES) is on average lower for the injected-error answers than for the faithful ones (counted from `b3_judge.val.zero_shot.jsonl`), so AUROC is below 0.5. It does not notice the injected NUMERICAL and TEMPORAL changes of this val pilot set (no ENTITY or LOCATION injections were measured). The prompt is not changed: it was fixed before evaluation (D-048). To be reported as measured; the real test is the natural-hallucination val set (T62).
- Malayalam refusal patterns (D-071, T52): 3 patterns for `ml`, written from the val answers only. 13 of 539 distinct val sentences are now refusals (2 before); 0 sentences of the retrieved passages match. Unreviewed (D-037).
- #131: Added a reproducible evidence-overlap guard threshold figure generated
from `results/m1/guard_natural.json`, with distinct line styles and markers,
the chosen threshold, regression tests and a link under D-061 explaining
the proxy-faithful limitation.
- **Verified BibTeX bibliography (#130).** Added `docs/refs.bib` with all 17 works from sections 1 and 2 of `docs/related_work.md`, copied from official ACL Anthology and arXiv citation exports. Used ACL proceedings entries where available, retained linked arXiv identifiers in `eprint`, and shortened citation keys. Added `tests/test_refs_bib.py` to check unique keys and coverage of every linked ACL and arXiv identifier using `re`, with no new dependencies. Metadata differences are to be documented in the PR. No changes to `results/`.

---

## 2026-12-19

**Done**

- **List guard for the Hindi claim rules (D-070, T53).** `और`, `तथा` and `एवं` are no longer cut points when the clause before them ends in the last item of a comma-separated list; `decompose.yaml` has a `list_guard` block per language. On the stored Hindi val answers 5 of 312 change (all lists that were cut in two), Marathi, Bengali and Kannada none. Marathi waits for the native review (issue #147). Hindi runs are redone in T64.
- **No claim without a letter or digit (D-069, T53).** A closing quotation mark after a sentence end was a claim of its own in 2 of 312 Hindi val answers, and would have been scored UNSUPPORTED. `decompose` now drops pieces with no letter, mark or digit. Reading the cuts of real answers also showed that the rules cut lists at "और", "आणि" and "व"; that waits for the native speakers (issue #147 for Marathi).
- **The paper draft goes in a private repository (D-068, T77).** `YousufFFFF/indic-rag-hallu-paper` is created (private). This repo has no `paper/` folder and gitignores it; CLAUDE.md and the plan say so. Tables and figures will be exported by scripts from `results/` when there are results to export.
- **Demo screenshots regenerated** with `scripts/screenshot_demo.sh`, so the four figures in `docs/figures/demo/` show the verdict marks of #142 (light theme, the four checked examples).
- **GPU runner holds the first B3/B4 session (D-064, T58/T59).** The Malayalam rerun (D-062) was started on Kaggle on 19 Dec, so its commands are out of `notebooks/gpu_runner.ipynb`. In their place: the IndicTrans2 environment, the smoke run (`--smoke 20`, every system on the longest prompts, nothing written to `results/m1`), then the full Hindi val run of ours, B1-B5 and the guard with `bge-m3`. The notebook stops at the first failing command, so the full run starts only if the smoke run passed. Before it: `google/gemma-3-12b-it` is gated "manual", so the account behind `HF_TOKEN` must have accepted its licence.
- **B4 crash after scoring fixed (review of #144, before the first GPU run).** `run_val_eval.py` freed the B4 generator (`del forcer`) and then read `forcer.backend` for the summary, so every B4 run, the smoke run included, would have died with `UnboundLocalError` right after the GPU work. The setting is now read before the free; a test runs the B4 part with stand-ins and failed with exactly this error before the fix.
- #133: Added accessible verdict marks before highlighted claims in
  the demo answer and reused the same marks in the legend. Added
  screen-reader labels and tests covering all three verdicts.
  Preserved existing colours, tooltips and answer text.
- #129: Completed the native-speaker review of all 16 existing Marathi
  refusal examples. Agreed with all existing classifications. Reviewed
  eight additional AI-assisted Marathi refusal examples, of which three
  matched the current detector and were added to NATIVE_HEDGES. The five
  unmatched examples will be documented in the PR for maintainer review.
  Updated the Marathi native-review comments without changing any
  refusal patterns.
- **Marathi refusal patterns follow the native review (D-067, T45).** The five natural refusals from #129 that the patterns missed now match, through strict patterns that list the allowed words. Three holes from D-063 are closed, where a fact such as "गांधींना नोबेल पारितोषिक दिलेले नाही" counted as a refusal. No match changed on the Marathi val answers, the IndicQA passages or RAGTruth train/val.
- **Issue #134 (GitHub contribution templates).** Added a pull request
  template with the required sections and contribution checklist,
  and small-task and bug-report issue templates with YAML front matter.
  Updated `CONTRIBUTING.md` to mention the templates. No Python code,
  dependencies or research results changed.

## 2026-12-18

**Done**
- **Issue #132 — Group bootstrap confidence intervals.** Added
  `group_bootstrap` in `src/indichallu/eval/intervals.py` with seeded
  group-level resampling, percentile confidence intervals, invalid-draw
  tracking and input validation. Addressed review feedback by strengthening
  sampling-with-replacement assertions and loading the inclusive 1% dropped-draw
  threshold from `configs/eval/intervals.yaml`. Added ten CPU-only tests,
  including the exact 1% boundary and a configuration regression test.
  Full Docker test suite: 3,651 passed, 2 skipped and 5 deselected.
  Ruff linting and formatting checks passed. Existing `paired_gap` and
  research results remain unchanged.
- **Annotation pilot ready (D-066, T66).** `scripts/sample_pilot.py` draws 20 blind val answers per gold language with a fixed mix; the hi and mr files are drawn (private). `scripts/compare_annotations.py` lists every disagreement of two annotators with space for its cause. Guidelines v0.2: the checks before the pilot are done. Next: two annotators per language label the 20 items, then the guidelines become v1.0 by 31 Jan.
- **Val results over several languages (D-065, T64, reporting part).** `scripts/pool_val.py` combines the per-language val runs into pooled, macro and worst-language results, after checking that they share one setup and that the stored records give the stored numbers. `make_tables.py` shows them in the README once two languages have results; until then nothing changes. Next: the GPU runs for the languages, then the outcome panel.
- **Six small issues opened for teammates** (#129-#134): Marathi refusal sentences, `refs.bib`, the guard figure, bootstrap intervals, verdict marks in the demo, PR and issue templates.
- **B3/B4 made ready for their first GPU run (D-064, T58/T59).** `run_val_eval.py` kept the embedder loaded for the whole run, the cause of the T56 out-of-memory error (D-060); it is now released after retrieval, and the NLI model before the judge. `--smoke N` tries every system on the longest-evidence records first and writes nothing to `results/m1`. Speed per record and peak memory per GPU are recorded. Next: after the Malayalam rerun, the smoke run and then the full Hindi val run on Kaggle.
- **Refusal patterns widened (D-063, T45/T56).** From T56's val answers (hi, mr, bn, kn) I added patterns for the hedges the provisional ones missed, read every newly matched sentence (none was a factual claim), and kept sentences with a factual half out. Tests use the real sentences. The added mr, bn and kn patterns wait for a native speaker; ml, gu, pa, ta, te have no val generations to check against yet. The D-061 guard counts will shift a little and are rerun in T64.
- **T56 session 2 finished (ml, kn, commit cd539a4).** 12 runs completed, no empty answers, no out-of-memory error. Malayalam answers were cut at 256 tokens (Qwen2.5-7B: about half), so Malayalam is rerun with 512 (D-062): `max_new_tokens_by_lang` in the three generator configs, `GeneratorConfig.for_language`, tests, and the notebook now holds the six Malayalam runs (about 7 h, run after this merges). The six 256-token runs are set aside, not used.

## 2026-12-17

**Broke**
- **T56 session 1 ran out of GPU memory (D-060).** Qwen3-4B finished hi val, hi test and bn val, 150 answers each, with no empty answers. bn test stopped at question 118: a long Bengali prompt, with the generator and the still-loaded `bge-m3` embedder both on GPU 0, while the second T4 sat idle.

**Done**
- **Issue #68 — strict resource-level validation.** Made
  `Language.resource_level` a required strict integer in the range
  0–5. Added tests covering all nine configured languages, all six
  valid classes, missing values, nulls, strings, floats, booleans
  and out-of-range integers. Independently verified the existing
  Joshi et al. (2020) classes and source SHA-256 checksum.
  Existing provenance and D-055 are retained.
- **Overlap guard measured on natural answers (D-061, T65).** `scripts/measure_guard_natural.py` on the 9 val runs: 96.1% of off-topic copies flagged at 0.50, 2.9% of answers whose gold text was in the shown passages flagged; threshold 0.50 for all languages, switched on in T64. Ten of the 21 flagged faithful-proxy answers I read are hedges the refusal patterns do not catch (follow-up: widen them on real generations, with native speakers).
- **T56 session 1 finished (Kaggle, T4 x2, commit 9799799, D-060).** All 15 remaining runs completed (Qwen3-4B bn test, mr val and test; Qwen2.5-7B and Llama-3.1-8B on hi, bn, mr, val and test), 150 questions each; with the three Qwen3-4B runs kept from 16 Dec that makes all 18. No empty answers. Mean 5.4-16.5 s per answer, longest prompt 22,429 tokens, no out-of-memory error. Checked for degenerate output: no answer in the wrong script; Llama-3.1-8B has 4 answers that loop or run on into invented follow-up questions and 10 bare-number answers (Qwen: 2 bare numbers). Left in: they are what the generator produced, and the T62/T68 labellers see them as they are. The runs are in `results/runs/` (gitignored: test answers stay private). Gold samples for hi and mr drawn with `scripts/sample_gold.py` (D-058): 300 answers each, two blind sets of 180, in `data/annotations/` (gitignored).
- **T56 session 2 set up (ml, kn).** The notebook's command list now holds session 2 (estimated 5.5 h); session 1's commands are removed.
- **Fix (D-060).** The embedder is freed before the generator loads, the generators and the B3 judge spread over both T4s (`device: balanced`), and the runner sets `expandable_segments`. None of this changes an answer or a cache key. The three completed runs are kept, and the notebook resumes session 1 at bn test (about 6.5 h left).
- **Annotation tool checked in a browser (issue #97, #116).** Every case of the check passes in Chrome 158: Hindi selection, emoji, `\r\n`, partial-word widening, resume, restored spans. The one bug found, an empty mouse selection, is fixed: the answer box is interactive and read-only in the page, with typed edits also undone on the server. D-050 records the check.
- **Issue #94 (T66 Marathi annotation examples).** Reviewed the Marathi passage, question and M1–M6 in `docs/annotation_guidelines.md` for naturalness, spelling, labels and span boundaries against §3–§7. Added "लहान" to M3 to preserve the eligibility restriction in the passage. All existing labels and spans were retained. Removed the Marathi native-check pending marker and recorded the review in §10.
- **Config model resources checks (#107, #111).** The test introduced in #107 recursively checks that config `model_id` and `revision` references are recorded in `docs/RESOURCES.md`. Issue #111 extends it to Hugging Face `model` and `hf_source` references with their sibling `hf_revision`, ignoring Ollama tags. Parametrized tests now use made-up RESOURCES text instead of the live documentation. All 13 targeted tests pass in Docker. No missing models or revisions were found, so RESOURCES.md is unchanged.
- **Issue #95 (T66 Hindi annotation examples).** Completed the native Hindi review of the passages, questions and H1–H17, S17. Verified wording, labels, spans, types, relations and explanations against the annotation guidelines. No example changes were needed. Recorded the review in §10.

## 2026-12-16

**Done**
- **T62 labelling rules, before any T62 generation (D-059).** `scripts/label_natural.py` labels train answers made under degraded retrieval with the B3 judge, by the human annotation rules: full refusals without the judge, `NO` as faithful, `YES` as hallucinated with the judge's spans located and widened to whole words, never inside a refusal sentence. Empty answers, replies with no verdict and `YES` replies with no located span are dropped and counted. Val and test runs are refused. Sizes wait for the judge's speed on the T4. In `summary.json`, `judged` counts cached replies too; the speed is over `judge_fresh_replies` only.
- **T68 gold sample fixed and coded, before any test answer existed (D-058).** 300 answers per language (hi, mr), 100 per generator, with gold shown or not in proportion; 60 double-annotated, the rest alternating so each of the two annotators labels 180. `scripts/sample_gold.py` (config `configs/annotation/gold.yaml`) turns one language's three T56 test runs into blind item files for the annotation tool, with new ids in a shuffled order, and a private key back to the runs, all under `data/annotations/` (git-ignored). Tests cover the strata, the double share, the set sizes, determinism and that the tool loads the files. T56 session 1 (hi, bn, mr) is running on Kaggle as a saved version; the sampler runs on its hi and mr test answers when they arrive.
- **#112 merged** (T56 pilot outcome, cap 150).
- **T56 speed pilot done, cap fixed (D-051 outcome).** All three generators answered the 20 Hindi val questions on the T4: Qwen3-4B 14.1 s, Qwen2.5-7B 13.1 s and Llama-3.1-8B 6.6 s per answer, with no degenerate output. `scripts/t56_plan.py` writes `results/m1/t56_pilot.json`, with the pilot summary and the per-language estimate. Cap: 150 per split per language, about 25 GPU-hours for all nine. hi, bn, mr, kn and ml go first, in two sessions whose commands are in the runner notebook; gu, pa, ta and te follow their prompt reviews.
- **#110 merged** (T4 attention fix and runner interpreter, D-057).
- **T56 speed pilot: out of memory on the T4, fixed (D-057).** The first generator (Qwen3-4B, float16) failed in its first prefill. With no attention mask, transformers asked SDPA for grouped-query attention, which the T4 can only serve with the math kernel: the whole attention matrix, 8.16 GiB for a ~11.7k-token Hindi prompt. On GPUs below compute capability 8.0 the HF backend now repeats the key/value heads before SDPA, so the memory-efficient kernel can run. The switch is recorded in the T56, B3 and B4 runs. Checked on CPU with a tiny Qwen3 (same logits, no `enable_gqa`), then on the T4: Qwen3-4B answered all 20 pilot questions (prompts up to 13,151 tokens, 14.1 s per answer on average). In that rerun Qwen2.5-7B (4-bit) could not find `bitsandbytes`, most likely because the saved Kaggle copy of the notebook predates the `gpu` extra. The runner now runs `python` commands under the kernel's interpreter and checks the 4-bit packages before any GPU time; the Kaggle copy is to be replaced with a fresh one.
- **C5 cross-lingual transfer, before any training (D-056).** Two arms of the T63-selected aligner, same recipe: `source-only` (every Hindi train pair, 14,441 in the current build) and `size-matched` (the same number of pairs per source, kind and label, sampled from all nine languages). So the comparison changes the languages of the pairs, not their number or make-up. `scripts/train_aligner.py train --c5-arm <arm>` trains an arm; `c5-summary` writes `results/m1/c5_transfer.json` with the per-language AUROC gap on RAGTruth val (also IndicQA val and IndicXNLI dev), a paired bootstrap interval over groups, and Kendall's tau-b against resource level. Tests: arm sizes and make-up, rank AUROC against scikit-learn, the bootstrap, and both arms end to end with a tiny model.
- **#105 merged** (resource levels, D-055); **#106 merged** (the flaky trainer test); **#107 merged** (a teammate's test that every config `model_id` and revision is in RESOURCES.md; generation configs follow in #111); **#109 merged** (C5, with the review fixes).
- **Resource levels filled (D-055).** `configs/languages.yaml` now has the Joshi et al. (2020) class of each language, read from the authors' `lang2tax.txt`: hi 4, bn 3, ta 3, mr 2, pa 2, te 1, kn 1, ml 1, gu 1. Its hash and the ACL citation are in the config. A network test re-checks the file. Caveats (2020 snapshot, coarse and tied scale) are in D-055.
- **#104 merged:** C4 retrieval conditions (D-054), with the review fixes.
- **C4 retrieval conditions, before any generation (D-054).** `src/indichallu/generation/conditions.py` and `scripts/generate_answers.py --condition` build each condition's evidence from the retriever's ranking of the whole corpus:
  - `gold_only`;
  - `gold_distractors` (gold at a seeded slot among the best-ranked other passages);
  - `distractors_only`;
  - `gold_english` (B5's IndicTrans2, sentence by sentence, same cache).

  Every shown passage keeps its own retrieval score. Records carry a new optional `condition` field. `conditions.jsonl` records the gold passage's corpus rank, the passages shown, the gold slot and whether the answer string was shown. Tests cover each condition through the script with a mock generator and a fake translator. T62 and T72 fix their questions and sizes in their own PRs.
- **T63 aligner trainer, before any training (D-053 addendum).** `src/indichallu/detection/aligner_train.py`, `scripts/train_aligner.py`, `configs/aligner/train.yaml`:
  - `train`: one run per candidate, with the D-053 recipe. The checkpoint is reloaded with the detector's `HFNLIModel` and scored on val and IndicXNLI dev, per language, source and kind.
  - `--time-steps`: a timing run that saves nothing.
  - `reference`: the off-the-shelf aligner, untrained, on the same pairs.
  - `select`: D-053's rule, written to `results/m1/aligner_selection.json`.

  The pair files' hashes are checked before reading. Tests train tiny models on CPU, end to end. All five real candidates were checked on CPU (configs and tokenizers only): they load and run with the pinned transformers, and very few pairs reach 512 tokens (D-053 addendum). The Kaggle commands are in the runner notebook, commented out.
- **#102 merged** with two more CodeRabbit fixes: blank passages never count as shared between splits, and repeated languages are refused.

**Next**
- Rest of T61 (three Kaggle sessions), then rebuild the pairs and upload them as a private Kaggle dataset.
- MuRIL timing run, then the candidate sessions.
- Decide where the selected checkpoint is kept privately before T64.

## 2026-12-15

**Done**
- **T63 aligner data, before any training (D-053).** `src/indichallu/data/synth/aligner_pairs.py` and `scripts/build_aligner_data.py` build premise–hypothesis pairs in the aligner's inference windows from three sources:
  - IndicXNLI, 3,000 pairs per label per language;
  - IndicQA claim–evidence triples (copy / injected / near- or off-topic);
  - translated RAGTruth sentences labelled by their spans.

  Train and val never share a passage or response, and test passages are never read. D-053 also fixes the five candidates (the current mDeBERTa aligner added), one recipe and the selection rule (macro AUROC of P(entail) on the translated-RAGTruth val pairs). IndicXNLI is pinned by SHA-256.
- **Bug found while building:** `inject_numerical` listed every candidate value, and a 13-digit number in a Tamil passage exhausted memory (it also hung Docker). The value is now drawn as an index; the draw is unchanged for every value and seed tested, so the pilots are rebuilt as before.
- **T61 full run, hi and mr (D-047 outcome).** Run `20261215-122636-t61-translate-2a92482c` on Kaggle, commit a460bf6, clean. Summary committed as `results/m1/ragtruth_translation.json`; the translated records (`data/processed/ragtruth/{hi,mr}.jsonl`) stay out of git.
  - hi kept 963 of 1,000 responses and mr 954. Responses with 3+ spans are kept less often (74.5% and 72.7%) than those with one (94.8% and 93.6%): a bias the dataset card must state.
  - Each language took about 2 h, 12–15 times the pilot's time per language. The other seven are estimated at 20–24 GPU-hours.
  - `spans kept` counts per-sentence pieces and `spans selected` counts English spans, so the two are not comparable (noted in D-047).
- **T70 agreement measures, before any annotation (D-052).** `src/indichallu/eval/agreement.py` reports:
  - response level: Cohen's κ (three labels, and hallucinated vs not), observed agreement and confusion counts;
  - span level: Krippendorff's α (nominal) on tokens (primary) and non-space characters, binary and by type and relation, plus character F1, token IoU and exact-span F1 on the same scale as the detector results.

  α reproduces Krippendorff's worked example (0.7434; the paper reports 0.743) and matches the `krippendorff` package on 300 random tables; κ matches scikit-learn. The pilot (T66) can be scored as soon as it is annotated.
- **T56 generators set up (D-051).** Configs for the three generators, pinned to revisions checked on the Hub: Qwen3-4B-Instruct-2507 (float16, the M0 model's own weights, so B4 scores the exact generator), Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct (4-bit NF4).
  - Found before generating: Qwen2.5-7B's `generation_config.json` sets `repetition_penalty: 1.05`, which transformers applies even in greedy mode. The HF backend now states greedy in full (`num_beams=1`, `repetition_penalty=1.0`, `no_repeat_ngram_size=0`), so all three generators share one decoding. Checked on a small model.
  - `generate_answers.py` writes `generations.jsonl` and `summary.json` (speed, tokens, answers cut at the token limit, empty answers) and accepts `--require-clean`. `scripts/free_model_cache.py` frees disk between models.
  - Next: a Kaggle speed pilot (20 Hindi val questions per generator, commands commented in the notebook), then the maintainer picks the per-language cap.
- **T67 annotation tool (D-050).** `src/indichallu/annotate/app.py` (Gradio, local) on top of `annotate/core.py`.
  - The tool shows the question, passages [1]–[k] and the answer, never the detector's output. Spans are marked with the mouse or found by text, and widened to whole words.
  - Browser offsets (UTF-16, with every line break as `\n`) are mapped back to code points in the original answer and checked against the selected text. Each save stores the answer's hash.
  - Saves are append-only JSONL under `data/annotations/` (now gitignored), one file per annotator pseudonym. The tool resumes at the first unsaved item.
  - `labelled_records` turns saves into gold-labelled records for T70.
  - Tests: 58, including one that checks every span in the guidelines' worked examples is a whole-word span by the tool's rule. The guidelines gained §11, a how-to for annotators.
  - A local server run drove find → add → save → resume through the Gradio API. **Not yet checked in a browser:** selecting with the mouse needs a manual try before the pilot.
- **T61 marker pilot on Kaggle (D-047 outcome).** Run `20261215-084112-t61-pilot-f1458e8b` (commit 6e0b4e8, clean, 2 h, all nine languages); summary `results/m1/ragtruth_marker_pilot.json`.
  - Square brackets survive IndicTrans2 in 86.4% of responses pooled (79% ta to 92% gu); curly braces and `<h>` tags in 2–3%. The config now has `style: square`, chosen by D-047's rule, and a test checks the config against the committed pilot summary.
  - Measured speed: 0.40–1.05 s per text by language. The maintainer chose a cap of 500 responses per split (an estimated ~22 GPU-hours for all nine languages).
  - The notebook's next session runs the full translation for hi and mr, and zips the translated records as well.

- **T59 baseline B4, code (D-031).**
  - LM-Polygraph's max token entropy and CCP, re-implemented from its source (MIT, commit `1b24f22`), because the package's ~35 dependencies do not fit the pinned environment.
  - The M0 generator's HF weights (`Qwen/Qwen3-4B-Instruct-2507`, same revision, float16) are teacher-forced on each answer, so the injected val pilot can be scored too.
  - CCP uses the detector's multilingual NLI instead of the English DeBERTa.
  - Thresholds are tuned under the same grouped CV as ours. The notebook's next val command runs every system at once, `run_val_eval.py --lang hi --embedder bge-m3 --detection m1 --protocol m1 --b2 b2_lettuce --b3 b3_judge --b4 b4_uncertainty --b5 b5_translate --guard --require-clean`, because the run rewrites `results/m1/val_hi.json` and a baseline left out of the command would vanish from the tables (CodeRabbit on #89; the B3 command from #87 had the same gap).
  - Checked before any result: Qwen3 tokenises Hindi almost per character (45 characters → 40 tokens, 13 of them byte-level halves of a character). CCP's alternatives are therefore mostly single characters, which D-031 records as a limitation to report.
  - A local smoke test with a randomly initialised tiny Qwen3, the real tokenizer and chat template, and the real NLI model ran end to end (268 NLI pairs for one 45-character claim, 21 s on the laptop CPU).

- **T58 baseline B3, code (D-048).** An open LLM judge: `google/gemma-3-12b-it` (approved 15 Dec; a different family from all three generators), 4-bit NF4 with float32 activations through a new `HFTransformersBackend` (also for the T56 generators) and a `gpu` extra (bitsandbytes, accelerate) that only the notebook installs. The prompt is fixed before any evaluation: the reply starts with `VERDICT:`, so P(YES) at the first token is the AUROC score; copied spans are located in the original answer, and a YES with no located span covers the whole answer. `run_val_eval.py --b3 b3_judge` runs it zero-shot and writes every reply to the run folder. Testing caught that YAML reads bare YES/NO as booleans.

- **T66 annotation guidelines, draft v0.1 (D-049).** `docs/annotation_guidelines.md` covers:
  - the contract (only the shown passages count) and the response labels, including refusals by D-029;
  - span rules: the minimal wrong phrase for a changed detail, the whole clause for an unsupported statement, word boundaries;
  - the four types by meaning (places always LOCATION; errors outside the four types untyped) and conflict/baseless relations;
  - what is not a hallucination (a hedge is checked by rounding the passage's value to the hedged value's precision), when to flag;
  - 17 Hindi and 6 Marathi worked examples plus slide 17 as row S17; H17 covers an answer that asserts the question's presupposition (the M0 spot-check case).

  `tests/test_annotation_guidelines.py` checks every example's spans and labels; review of PR #88 made it reject malformed span cells and unparsable example rows, fix the set of example IDs and count repeated spans. Review also added a rule for which span rule applies (replace/exclude vs add) and a fixed type precedence that matches the verifiers. CodeRabbit found that the numeric verifier and the injected data mark a number without its unit, so gold spans now do the same ("8,000", not "8,000 रुपये"). Still needed before the pilot: a native speaker's check of the examples (the Marathi ones are drafts) and the type definitions against the Multi-Hall-SA paper. The Stage II deck must update slide 18's ENTITY wording.

**Next**
- Kaggle: the T61 marker pilot (already in the notebook), then a first B3 run on Hindi val to measure speed and check the outputs.

## 2026-12-14

**Done**
- **Issue #78 (retrieval figure).** Added `scripts/make_figures.py` to generate `docs/figures/retrieval_by_language.png` from `results/m1/retrieval_val.json`. Language names are loaded from `configs/languages.yaml`. The figure compares BGE-M3 and mE5-Large using grouped per-language Recall@3 bars, dashed macro-average lines and a marker for the chosen embedder. Figure dimensions and DPI are fixed, and PNG metadata contains no timestamps. Added a test using a fake summary (`tests/test_make_figures.py`), which passes. Added the figure reference to the README outside the `retrieval-val` AUTO block. Review fixes: the test loads the script with `importlib` like the other script tests (no `scripts` package or pytest `pythonpath` change), a second test checks that regenerating gives identical bytes, the legend moved below the plot so it no longer hides the Gujarati bars, and the PNG is regenerated in the project's Docker image.

- **T61 translated RAGTruth, code (D-047).** The authors' GitHub release is pinned (MIT, SHA-256). The QA responses are split into English sentences (pySBD, new dependency) and the spans are wrapped in markers. Translations are parsed back strictly: a broken marker drops the response. The output is schema records with untyped spans that keep RAGTruth's conflict/baseless relation (`GoldSpan.type` and `RetrievedPassage.score` became nullable). With an identity translation all good QA responses round-trip exactly, except 23 dropped by design. After review, the run summary keeps the style, cap and translator in each language's entry and reports the hallucinated share before and after selection (31.6% of train, 18.3% of test before any cap). D-047 now records the over-sampling and the mixed-relation drop as known biases. After the CodeRabbit review: a translation cut at the length limit is flagged per output and its response dropped; span edges inside a character cluster count as broken markers; a refusal must open the response (170, not every mention); the pilot leaves out mixed-relation responses and chooses a style only over all nine languages; the run summary is saved after each language. Next: the marker pilot on Kaggle.

- **Issue #77 (M1 retrieval reporting).** Updated `scripts/make_tables.py` to report the number of answerable validation questions and the number of unanswerable questions excluded from retrieval metrics, while preserving the original wording for older summaries without `all_questions`.
- **T54 typed injection in every language (D-046).** Outside Hindi, month swaps use each language's CLDR names (whole words only; two-character names only inside a date), so `run_val_eval.py` now takes all nine languages; a language not yet enabled is labelled provisional. Hindi injection is unchanged: all 2102 injection calls on Hindi answer sentences match the old output. `scripts/injection_coverage.py` counts injectable val answer sentences per language (`results/m1/injection_coverage.json`).
- **`@claude` reviews (D-045).** A workflow runs Claude Code on the maintainer's subscription when a comment mentions `@claude`: review-only (no pushes), write-access commenters only, forks allowed, actions pinned. Acts with the job's read-only `GITHUB_TOKEN`, not the Claude app; needs only the secret `CLAUDE_CODE_OAUTH_TOKEN`.
- **T53 drafted (D-044).** Decomposition rules for all nine languages in `configs/detection/decompose.yaml`: conjunctions and leading demonstratives for mr, gu, pa, ta, te (pending native review, added to `docs/prompt_review.md`), whole sentences for bn, kn, ml, and the Hindi words unchanged. `decompose.py` reads the config. 36 tests in `tests/detection/test_decompose_rules.py`. CodeRabbit found that the three-token guard counted the final `।`/`.` as a token; fixed for all languages (changes 9 of 669 stored Hindi answers' claims, all in the entity pilot; D-044).
- #73 and #74 merged. New small issues #76–#79 for the team.
- #67 (T55 results) merged. Outside contributors opened #72–#74 for issues #69–#71; #72 merged.
- **CodeRabbit review requests (D-043).** A workflow comments `@coderabbitai review` on outside contributors' pull requests, which CodeRabbit does not review automatically below 10 stars. It needs the secret `CODERABBIT_TRIGGER_TOKEN`; tests pin its security properties.
- **M1 validation retrieval (#69, D-040).** The main metrics use answerable questions and count exclusions in `n_excluded`. The `all_questions` block reports the full set from the same retrieval. A regression test checks both rows. The committed M1 results still reflect the earlier calculation.
- **NLI speed-up on CPU (D-042).** `HFNLIModel` loads float32 on a CPU (a GPU keeps the checkpoint dtype) and scores pairs in length order. Detection is several times faster on the laptop CPU with the same verdicts on the cases tried; all measurements are in D-042.
- Three new tests in `tests/detection/test_nli_batching.py` (sort order, dtype choice, rows returned in input order).
- **GPU notebook settings (#70).** The first cell checks all six required settings before later cells use them. Missing names and wrong types raise an error naming the setting. CPU tests execute only the settings cell, with valid, deleted and invalid settings. Notebook outputs remain empty.
- #65 (D-042) merged. Follow-up from its review: the pilot and val runs now record the NLI dtype next to the device (`nli_record` in `detection/detector.py`), so a CPU run (float32) and a GPU run (float16) can be told apart from `meta`/summary alone.
- **Contributor guide (#71).** Added a short root guide covering Docker checks, feature branches, review and research requirements, linked from the README and back to the standing brief.
- #66 merged.
- **T55 done (D-040 outcome).** Kaggle T4, run `20261214-085646-t55-retrieval-23d3a5b5` on main dc0d1e0, all nine languages, answerable val questions. The rule picks `bge-m3` (higher macro Recall@3 than `multilingual-e5-large`; also ahead on the worst language, Punjabi). mE5-large is ahead in Marathi and Kannada. `results/m1/retrieval_val.json` committed; the README has a generated per-language table (`make_tables.render_retrieval`).

**Broke / learned**
- The first Kaggle attempt stopped at the clone: the `REPO_URL` line had been deleted from the settings cell, so `git clone` got the literal `{REPO_URL}`. Restored and re-run; the notebook in the repo was not affected.
- float32 and float16 give slightly different NLI probabilities. A CPU re-run of the M1 validation left the main system's F1, span F1 and thresholds unchanged (its AUROC moved from 0.9492 to 0.9491) and moved the NLI-only and B1 rows a little (D-042); that re-run was not kept, and `results/m1/val_hi.json` was **not** regenerated for this change.

**Next**
- Re-run `scripts/run_val_eval.py` with float32 before quoting CPU-run numbers next to the committed GPU run.
- T56 retrieves with `bge-m3` in every language (D-040).

## 2026-12-13

**Done**
- #57 (T65 evidence-overlap guard) and #58 (number lexicons bn/mr/gu/pa) merged.
- **T65 evaluated (D-038 outcome)** on the Kaggle T4. Run `20261213-082113-m1-val-25a0d69a`, commit af4d3af, `results/m1/val_hi.json`, 30 min.
  - Off-topic set: 164 records in 76 passage groups, none unpaired.
  - Share of off-topic records flagged (5-fold CV): ours + C2 + guard 164 / 164 (1.000); ours + C2 155 / 164 (0.945); ours 155 / 164 (0.945); B1 147 / 164 (0.896).
  - Pilot detection with the guard is identical to ours + C2 in every column (response F1 0.936, span F1 0.650): the guard flagged no faithful answer.
  - Guard threshold by the D-038 rule: 0.50 on all of val, 0.45–0.65 across the CV training folds. Balanced accuracy is 1.0 for every grid value from 0.50 up, because no faithful pilot answer has overlap below 0.95 (the pilot's faithful answers copy passage sentences).
  - Ours, B1, B2 and B5 reproduce the committed numbers exactly.
- `make_tables.py` renders the off-topic table and the guard thresholds into the README M1 block.
- #59 (T65 results) and #60 (Dravidian number lexicons) merged.
- **T54 second part (#60, D-039).** Number lexicons for Tamil, Telugu, Kannada and Malayalam. Their CLDR words are joined from pieces, so the lexicons carry the CLDR spell-out rules, run by the new `text/rbnf.py`. A number phrase is read only if CLDR spells that value exactly so. Round trip: 0–2999 and 2000 seeded values up to 10^9, both rule sets, four languages, no misreads. A 400-word passage with 200 number words takes about 0.3 s in the worst case. Number lexicons now exist for all nine languages.
- **T55 prepared (#62, D-040).** `scripts/run_retrieval_eval.py` compares embedders on val retrieval for all nine languages: per language, pooled, macro and worst-language, with the choice rule (macro Recall@3) fixed before any number. `eval/fairness.summarize_languages` gives macro and worst for metrics computed per language (each language has its own corpus). A laptop smoke run with `me5-small` on Hindi reproduces the committed M1 retrieval numbers exactly (Recall@3 0.706, n = 282). The GPU notebook now downloads all nine IndicQA files and runs it.
- #61 (fold count read from results), #62 (T55 script) and #63 (T52 prompt drafts) merged.
- **T52 drafts (#63, D-041).** Prompt templates for Marathi, Bengali, Gujarati, Punjabi, Tamil, Telugu, Kannada and Malayalam, line for line from the approved Hindi one. Review status per language is in `configs/generation/prompt_review.yaml` (mr, gu, pa, ta, te pending; bn, kn, ml unreviewed). Reviewers' sheet: `docs/prompt_review.md`. Each language has a provisional refusal pattern that matches its template's refusal sentence.
- **T55 fix before the GPU run (branch `fix/t55-answerable`, D-040 amended).** CodeRabbit (reviewing #63's stacked diff) found that the T55 script counted unanswerable questions in the retrieval metrics, against the data plan. They are now excluded and reported separately; the run also saves the resolved embedder and split settings. The same inclusion affects the committed M1 Hindi retrieval row (n = 282, 93 unanswerable); it is fixed when T64 reruns M1.

**Broke / learned**
- On val, the NLI model alone already flags most off-topic answers; the demo's Facebook case is the 5.5% (9 of 164) that slip through, and the guard closes that gap.
- The guard costs nothing on the pilot only because its faithful answers are copied sentences. Its real cost on paraphrased answers is unknown until the natural generations (T56) and the gold set (M2).

**Next**
- T55 GPU run on Kaggle (after the fix is merged); then the results PR with the README table and the chosen embedder.
- T52 review: send `docs/prompt_review.md` and the five templates to their reviewers (target 20–22 Dec).
- Enable the guard (overlap 0.50) in the demo config after T56 shows its cost on natural answers, not before.
- Phase B: T53 decomposition rules.

## 2026-12-12

**Done**
- #55 (B5 results) merged.
- **Plan to 31 Mar 2027 (D-037).** The maintainer decided that the whole project, paper and HF release included, finishes by 31 Mar 2027, and that all nine deck languages are in scope (T51 done). PLAN §3a has the M2–M4 schedule (T66–T81) and fallbacks fixed in advance; Phase B–D dates are revised; CLAUDE.md §7 now points to it.

**Broke / learned**
- **Off-topic evidence is marked SUPPORTED.** In the demo, "Facebook ka CEO kon hai?" retrieves three Hindi passages that never mention Facebook. Checked against those same three passages with the demo pipeline (M1 detector, entail threshold 0.10, laptop CPU, 2026-12-10), every answer was SUPPORTED:
  - "Mark Zuckerburg": entailment 0.569 / 0.492 / 0.805;
  - "Facebook के CEO Mark Zuckerberg हैं।": 0.250 / 0.910 / 0.913;
  - "Facebook के CEO Sundar Pichai हैं।" (false): 0.934 / 0.989 / 0.972;
  - "Google के CEO Sundar Pichai हैं।": 0.926 / 0.994 / 0.979.
- The false claim scores as high as the true ones, so the NLI model is not answering from world knowledge. It gives high entailment when the claim and the passage have nothing in common. The pilots never show this, because there every claim is about its retrieved gold passage. These are four single local checks, not results for the paper.

- **T65 code (branch `feat/t65-evidence-guard`, D-038).** `detection/overlap.py` scores each claim's IDF-weighted word overlap with the retrieved passages (IDF from train passages; words matched across spelling, inflection, Indic digits and scripts). Below `thresholds.overlap` a claim cannot be SUPPORTED; the default 0 leaves every existing result unchanged. `eval/offtopic.py` builds the off-topic set (each pilot answer with another question's passages) and applies D-038's threshold rule, written before any guard number. `run_val_eval.py --guard` adds "ours + C2 + guard" and the off-topic flag rates. A sanity check on the demo's three Facebook passages (no NLI): overlap 0.018 for the three Facebook/Google sentences and 0.0 for "Mark Zuckerburg", with exactly the names, "CEO" and the company missing.
- **T54, first part (branch `feat/t54-number-lexicons-indo-aryan`).** Number lexicons for Bengali, Marathi, Gujarati and Punjabi, generated from CLDR release-49 `rbnf/<lang>.xml` by the existing `build_number_lexicon.py` (no hand-typed words). The bare-"one" rule now uses the lexicon's word for 1 instead of a hard-coded एक, so এক, એક and ਇੱਕ are articles too. Tests compose their sentences from each lexicon. Tamil, Telugu, Kannada and Malayalam use CLDR compound forms (e.g. Tamil இருபத[்த>…|ு]) that the parser does not read yet; that is the next T54 PR.

**Next**
- T65 GPU run: `run_val_eval.py --embedder me5-small --detection m1 --b2 b2_lettuce --b5 b5_translate --guard --require-clean` on Kaggle (B2 and B5 must stay in the command, because the summary file is rewritten).
- Then Phase B (T52–T56) for all nine languages.

## 2026-12-09

**Done**
- #50 (B5 translate-test, D-036), #51 (demo preload and staged results), #53 (translate env without ensurepip) and #54 (demo screenshot 4 regenerated) merged.
- **B5 evaluated (D-036 outcome)** on the Kaggle T4. Run `20261209-114725-m1-val-232a056d`, commit cde234e, `results/m1/val_hi.json`, 25 min.
  - B5 zero-shot: response F1 0.343 (P 1.000, R 0.207), AUROC 0.876, span F1 0.192. It caught 17 of 82 injected changes and raised no false alarm.
  - Ours, B1 and B2 reproduce the committed numbers exactly.
  - The README M1 block now has the B5 row.

**Broke / learned**
- The first B5 GPU run stopped at `scripts/setup_translate_env.sh`: Kaggle's Python has no `ensurepip`, so `python -m venv` failed. Nothing was translated or scored. Fix: create the side environment `--without-pip` and install with the platform's pip, which installs into the environment's prefix (checked in Docker: transformers 4.57.1 lands in the environment, the platform keeps 5.23.0).
- Translate-test is far behind B2 run directly on Hindi (F1 0.343 vs 0.969). B2 uses a different detector (v2 mmBERT against v1 ModernBERT), so the gap is not translation alone.
- The translation cache is not in the GPU zip. That is why the split between translation errors and detector errors is still unmeasured.

**Next**
- Optional: add `data/interim/translations` to the notebook's zip, to measure how many injected values IndicTrans2 changes or drops.
- Phase B (all languages; needs the final language set, T51) or B3 (LLM judge).

## 2026-12-08

**Done**
- **Demo: faster to first result (branch `perf/demo-preload-streaming`).** The models load when the demo starts (`DEMO_PRELOAD=0` skips it), so the first check is not slower than the rest. A check now fills the page in stages (retrieved passages, then the answer, then the verdicts) and shows how long each stage took. Timing labels corrected from the old "~10 min" / "20+ min".
- Measured on one laptop CPU (Windows, no GPU, Docker): preload 4.3 s with warm caches; a detection-only check 19.6 s, all of it the NLI + typed-check stage; six Ollama generations (Qwen3-4B-Instruct-2507, cached in `data/interim/generations/`) took 48-202 s for 4.7k-11k-token prompts. These are single local measurements, not results for the paper.
- **Live clock and "Worked for".** While a slow stage runs (loading, generating, checking) the status line counts its seconds and the whole check's total; the result then says "Worked for N s" with each stage's share. An answer served from the generation cache is marked as such, with what it cost when first generated (the stage time alone would read 0.0 s and mislead).
- **Dark theme fix.** Gradio's dark theme colours `p`, `th`, `td`, `b` and `div` text directly, so the dark text colour set on the white cards was overridden and the result was pale on white. Every text element in `viz.py` now carries its own colour (checked in the browser: computed colour `#111827` in dark theme).
- Tests: new in `tests/test_demo_app.py` (staged yields, live clock, generate path, cached-answer note, errors, empty inputs, preload) and `tests/test_viz.py` (explicit colour on every text element).

**Learned**
- The long generation time is prompt processing: Qwen's tokenizer spends about one token per Devanagari character, so three whole passages are 5k-11k tokens, on CPU.
- Not done: token-by-token streaming of the answer (the Ollama backend uses `stream: false`), and cutting the NLI work (window selection, int8). Both can change results and need a val-set check first.

**Next**
- Measure NLI window pruning and int8 quantisation on val before adopting either.

---

## 2026-12-06

**Done**
- #48 (demo wording follows the typed scope) and #49 (entity-pilot results, D-034 outcome) merged; CodeRabbit installed on the repo and reviewing PRs.
- **T60: baseline B5, translate-test (D-036).** IndicTrans2 1B into English sentence by sentence (cached), the English LettuceDetect zero-shot on its own QA prompt, spans projected back with SimAlign-style mBERT word alignment (whole sentence when nothing aligns, counted). IndicTrans2's remote code and IndicTransToolkit need transformers 4.x, so they run in a side environment (`scripts/setup_translate_env.sh`) called as a subprocess; the GPU notebook's main command now runs B2 and B5. Not measured yet.

**Next**
- Run B5 on the Kaggle T4 (setup command + main command with `--b5`), then report it beside B2.
- Then: Phase B (all languages; needs the final language set, T51) or B3 (LLM judge).

## 2026-12-05

**Done**
- #41–#45 merged: D-033 scope `all`, README M1 section, T49 entity verifier + injector + entity pilot and evaluation option, T57 baseline B2, provenance treats `results/` as run outputs.
- **M1 val results refreshed on the Kaggle T4** (run `20261204-180500-m1-val-63d3187a`, commit df1e9b5, `results/m1/val_hi.json`, typed scope `all`): ours + C2 F1 0.936 (P 0.986, R 0.890), AUROC 0.949, span F1 0.650 (5-fold CV); **B2 zero-shot** F1 0.969 (P 1.000, R 0.939), AUROC 0.987, span F1 0.501. README block, demo examples (picked from this run) and the four screenshots regenerated.

- **Demo wording follows the typed scope.** Since D-033 numbers and dates are checked against all retrieved passages, but the demo's pipeline box and example notes still said "best-matching evidence". `make_demo_examples.py` now names the run's `typed.scope` in each note (recorded as `source.typed_scope`); the pipeline box says "vs the retrieved evidence"; docstrings updated; examples and screenshots regenerated (same records, wording only).
- **Entity pilot evaluated (D-034 outcome)** after #47 (run `20261205-053221-m1-val-4693f585`, commit c23b3ac, `results/m1/val_hi_entity.json`, 272 records): ours + C2 with the entity check F1 0.974 (P 1.000, R 0.949), span F1 0.950 (5-fold CV); B2 zero-shot F1 0.775, span F1 0.677. New README block (`make_tables.py`: `m1-entity-results`). CodeRabbit now reviews PRs (Codex is out of quota).

**Broke / learned**
- B2, a published multilingual detector used zero-shot, is stronger than ours at the response level on this pilot; ours localises the changed value better (span F1, exact-span F1). On single-value edits of copied sentences the response task is easy for a strong general detector; the natural generations and the human gold set are where the comparison matters.
- **First entity-pilot run (run `20261204-181435-m1-val-c1251ef1`) exposed a bug, so its numbers are not reported:** ours + C2 flagged 110 of 136 faithful answers, all from the entity check, because IndicNER's `simple` aggregation returns sub-word fragments (स, शील कोइरा from सुशील कोइराला, मा) that never equal a whole evidence word. Fixed in #47 (names widened to whole words, overlapping pieces merged); the re-run flags no faithful answer.
- The entity pilot favours the entity check: the injected names are IndicNER's own tags, and the faithful answers are copied sentences. A strong result here says the verifier works mechanically, not that it handles natural name errors.

**Next**
- Report page: add the entity results (done) and B5 once measured.
- Phase B (all in-scope languages) or the remaining Phase C baselines; language set to be fixed with Yousuf (T51).

## 2026-12-02

**Done**
- #36 merged (signs and grouped digits on numbers glued to a unit, -1,000kg).
- #37 (T47) Codex follow-ups, each fixed with tests: a bare four-digit number is a year only with an explicit date cue (month name, era, year marker, brackets), after five rounds showed that every Hindi postposition after a number also follows counts; weekdays, year-first and month-first forms are bound into one date; a month-name case suffix must start a new syllable (मार्चिंग is not मार्च); centuries are pinned in both eras. Final val diagnostic: numeric or temporal 44/46 TEMPORAL and 28/36 NUMERICAL, 0/82 faithful; TEMPORAL alone 18/46 (bare years are the numeric check's).
- **T48: typed verifiers fused with NLI (D-030).** `detection/typed/fuse.py` checks each claim's numbers and dates against its best-matching evidence window; a mismatch overrides entailment (SUPPORTED → UNSUPPORTED) and becomes a token-level predicted span typed by the verifier that found it. `configs/detection/m1.yaml` turns it on; m0 is unchanged. 13 tests (`tests/detection/test_fusion.py`), including the slide-17 example with the span on the age. Not measured yet: needs NLI scores (T50, GPU).
- #37, #38 and #39 merged (T47, T48, T50 script + D-032).
- **T50: M1 val results** (run `20261202-122851-m1-val-e13e3e5d`, commit 9bbb5c7, Kaggle T4, `results/m1/val_hi.json`; 164 val pilot records, 5-fold grouped CV per D-032, pooled = Hindi): B1 F1 0.667 (P 0.529, R 0.902, AUROC 0.609), span F1 0.025; ours F1 0.676 (P 0.545, R 0.890, AUROC 0.629), span F1 0.031; ours + C2 F1 0.814 (P 0.692, R 0.988, AUROC 0.775), span F1 0.402. Flagging every answer gives F1 0.667.
- **Demo UI for M1** (`demo/app.py`, `src/indichallu/viz.py`): typed spans underlined and tagged inside their claim, a summary card, an HTML claims table with the number/date checks, evidence cards with the closest sentence per claim; four checked examples picked from the run above by a fixed rule (`scripts/make_demo_examples.py`, including a miss) and screenshots in `docs/figures/demo/` (`scripts/screenshot_demo.sh`).

- README: an **M1 results (val)** section generated by `scripts/make_tables.py` from `results/m1/val_hi.json` and `results/m1/typed_scope_hi.json` (retrieval, detection with CV thresholds, span F1 by type, the scope ablation); `--check` covers it.
- **T49 (part 1): typed ENTITY/LOCATION verifier and injector (D-034).** `detection/typed/entity.py`: IndicNER behind a `NERModel` interface, transliteration-aware name matching (Devanagari transliteration, folding, consonant skeletons), opt-in `entity` typed verifier in the fusion; `inject_entity` / `entity_pool` in `data/synth/inject.py`. Tested with a stand-in NER model; the entity pilot and its Kaggle evaluation are next (IndicNER terms to accept on HF).
- **T49 (part 2): entity pilot and evaluation option (D-034).** `build_pilot` takes an injector; `entity_injector` swaps IndicNER names; `configs/detection/m1_entity.yaml`; `run_val_eval.py --pilot entity` writes `results/m1/val_hi_entity.json`. The GPU notebook runs it as its second command.
- **T57: baseline B2 (D-035).** `detection/baselines/lettuce.py`: LettuceDetect v2 mmBERT, zero-shot with its own argmax rule, spans on answer offsets, response score = max P(unsupported); `run_val_eval.py --b2 b2_lettuce`; the GPU notebook's main command now includes it.
- **Entity names on word boundaries (D-034).** `to_spans` widens IndicNER pieces to whole words and merges them; on the first run's stored records this removes all 110 faithful false alarms and keeps 102 of 124 flagged swaps (estimate). The GPU notebook's entity command now also runs B2.
**Broke / learned**
- On this pilot NLI alone is barely above flagging everything: at its tuned thresholds "ours" marks 61 of 82 faithful answers CONTRADICTED. The typed checks carry ours + C2.
- All 36 faithful answers that ours + C2 flags are typed-check false alarms against the best-matching window: in 26 the most entailing passage is not the gold one, in 10 the value is in another window of the gold passage. The T46/T47 diagnostic, which checks against all evidence, flagged none. So `typed.scope: window` is too strict; the next step compares `passage` and `all` from the stored records (no new NLI run).

- **Typed-check scope (D-033)** (run `20261202-131830-typed-scope-083c5643`, from T50's stored records, no new NLI run): `window` F1 0.814 (P 0.692, R 0.988), AUROC 0.775, span F1 0.402, 36 faithful answers flagged by a typed mismatch; `passage` F1 0.857 (P 0.757, R 0.988), AUROC 0.836, span F1 0.484, 26 faithful answers flagged by a typed mismatch; `all` F1 0.936 (P 0.986, R 0.890), AUROC 0.949, span F1 0.650, 0 faithful answers flagged by a typed mismatch. The rule fixed before the run picks `all`; `m1.yaml` now uses it.

**Next**
- Re-run the M1 val evaluation with `scope: all` (Kaggle or CPU) so `results/m1/val_hi.json`, the demo's thresholds and examples, and the screenshots match the config.
- T49: ENTITY/LOCATION (needs IndicNER access).

## 2026-11-30

**Done**
- #32–#34 merged (M1 protocol, GPU runner notebook, refusal handling); Codex findings on each fixed before merge.
- **T46: typed NUMERICAL verifier (D-030).** `detection/typed/numeric.py` with a Hindi number lexicon built from Unicode CLDR release-49. Val diagnostic (run `20261130-182712-diagnose-typed-3bceefc8`, val-only build): flags 26/36 injected NUMERICAL and 38/46 injected TEMPORAL errors, every flag on the gold span, and 0/82 faithful answers. Two Codex fixes before merge: mixed digit/word amounts compose; the diagnostic no longer lets test questions change the val injections.

- **T47: typed TEMPORAL verifier (D-030).** `detection/typed/temporal.py` reads dates as fields (day, month, year, era, century, weekday) and flags only the fields that disagree with the closest evidence date. Month, weekday and era names for all nine languages and the Hindi ordinals are built from Unicode CLDR release-49; `configs/dates/manual.yaml` adds ई.पू., सन्, सदी. After review, a bare four-digit number is a year only with an explicit date cue (month, era, year marker, brackets). Val diagnostic (run `20261202-083215-diagnose-typed-3bceefc8`): numeric or temporal flags 44/46 TEMPORAL and 28/36 NUMERICAL injections, all on the gold span, 0/82 faithful; TEMPORAL alone 18/46 (bare years are left to the numeric check).

**Broke / learned**
- The M0 injector mislabels some types: 11 of its NUMERICAL injections are date changes (days, eras, centuries) and 3 of its TEMPORAL ones are amounts. Phase B should type injections by context; T48 types a mismatch by the verifier that found it.
- Word cues for bare years do not work in Hindi: every postposition after a number also follows counts (five Codex rounds on #37). Dates need explicit cues; bare numbers go to the numeric check, which loses no detection.
- 12 of the misses are values that occur elsewhere in the three passages: checking against all evidence is too lenient, so T48 compares against the best-matching window.

**Next**
- T48 (fusion with NLI against the best-matching evidence window, token-level spans).

## 2026-11-24

**Done**
- #29 and #30 merged: T36 spot-check and T41 fresh-clone check recorded; README points the pilot to the GPU notebook; the demo uses an in-corpus example and states measured CPU timings.
- **M1 plan written** (PLAN §3): Phase A Hindi depth (evaluation protocol, refusal handling, typed NUMERICAL/TEMPORAL verifiers, ENTITY/LOCATION), Phase B all in-scope languages, Phase C baselines B2–B5, Phase D translated RAGTruth, natural hallucinations and the Indic-tuned aligner. Target 31 Jan 2027.

- **T43: M1 evaluation protocol (D-028).** `configs/eval/{m0,m1}.yaml` + `eval/protocol.py`: development split, threshold objective, whether test may be touched, refusal mode; `check_split` refuses test under m1. `tune_thresholds(objective=...)` gains `macro_response_f1` (mean over languages of response F1); the pilot keeps `span_f1` via the m0 protocol, which `run_pilot_eval.py` now records.
- **T44: GPU runner notebook.** `notebooks/gpu_runner.ipynb` runs any list of repo commands on a free Kaggle/Colab GPU: fresh clone of a branch, pins read from `pyproject.toml` (platform CUDA torch kept), optional `HF_TOKEN` from the platform secrets (never printed), IndicQA for chosen languages, a clean-tree check, and one zip. `scripts/package_results.py` (tested) zips exactly the run folders started in this session plus chosen paths, and reports runs that did not complete.

- **T45: refusal handling (D-029).** `detection/refusal.py` + `configs/refusals.yaml` (Hindi): refusal sentences are not claims; refusal-only answers get `refusal=True` and no NLI calls. `Record.answerable` and `Record.refusal`, gold label `refusal`; `eval/refusals.py` (rate, precision, recall); detection metrics refuse unfiltered refusals. Hindi patterns: 5/5 spot-check refusals detected, 0 false positives on 176 pilot answers and 6,294 corpus sentences.

**Next**
- Q14–Q16 answered (open-weight generators allowed; both embedders approved; protocol approved). Next: T46–T47 (typed NUMERICAL/TEMPORAL verifiers).

## 2026-11-21

**Done**
- #20–#23 merged (index + retrieval, metrics, generation, detection); docs conflicts in DECISIONS/PROGRESS resolved by keeping both sides in number order.
- **GPU path for the pilot (D-026).** `HFNLIModel` uses CUDA when available; `notebooks/m0_pilot_gpu.ipynb` reruns the pilot on a free Kaggle/Colab T4 with the same arguments; `normalize()` no longer re-parses the languages config on every call.
- **M0 pilot results (T35), second Kaggle T4 run, commit ff41974 with the D-027 fix.** `results/m0/pilot.json` committed; the README block is generated from it. Test: ours AUROC 0.735 vs B1 0.673; response P/R/F1 ours 0.900 / 0.102 / 0.184, B1 0.833 / 0.114 / 0.200; span F1 0.039 / 0.032 (flagging everything: F1 0.667). 87 of 88 faithful answers SUPPORTED; 79 of 88 injected errors also SUPPORTED.
- #24–#27 merged (GPU path, alignment fix, bundle 4 pilot results, notebook fix).
- **Bundle 5:**
  - `scripts/run_pipeline.py`: one command for retrieve → generate → detect, with thresholds from the pilot (else config) and a Markdown spot-check sheet (`annotate/spotcheck.py`);
  - `scripts/make_outcome_panel.py` → `results/m0/outcome_panel.{md,json}` (deck slide 18), generated from `pilot.json`;
  - `docs/dataset_card.md` §5 pilot-set block generated by `make_tables.py`;
  - `docs/related_work.md`: every §4.1 work verified, deck reference corrections, slide-13 rewrite;
  - PLAN M0 status table.
- #28 merged, after two Codex fixes (pilot thresholds only for their own config; generated answers shown verbatim in the sheet). Generation needed `num_ctx` 16384 and a configurable request timeout (D-023).
- **T36 spot-check, reviewed by Yousuf.** Run `20261121-112642-pipeline-cf50a16a` (commit 0a693e5): 10 Hindi test questions, Qwen3-4B-Instruct on the laptop CPU (2–17 min per answer). A sanity check, not a reported result:
  - the generator answered the 5 questions whose gold passage was among the 3 it saw, and refused the 5 where it was not; no invented answers to missing evidence;
  - of the 5 answers, Yousuf marked 4 faithful and 1 hallucinated (hi-q000747: "Diwali is known as the biggest festival in Australia at Federation Square"; the passage only says it was warmly embraced there);
  - he marked the 5 correct refusals faithful;
  - the detector marked all 12 claims SUPPORTED, so it **missed the hallucination**: its best entailment was 0.12 (from a non-gold passage), just over the val-tuned threshold 0.10.
- **T41 fresh-clone check passed.** A fresh clone of `main` (8ef6a40) from GitHub: `docker compose build`, the full suite (2,378 passed; the 2 data-dependent skips pass once IndicQA is downloaded), `download_indicqa.py` (sha256 ok) and every `--check` (README, dataset card, outcome panel, corpus stats) succeed. The quickstart's CPU pilot step was not repeated (16+ h on the laptop); the pilot was reproduced on GPU through the notebook. **M0 is complete** apart from the optional HF Space (T42).

**Broke / learned**
- **Spot-check lessons for M1:**
  - the pilot's degenerate threshold objective shows on real output: an entailment of 0.12 counts as SUPPORTED;
  - refusals ("the passages don't contain the answer") are scored as entailed claims (entail ~1.0); the detector needs explicit refusal handling;
  - the hallucination repeats the IndicQA question's own presupposition ("biggest festival"); the M2 annotation guidelines must say how such answers are labelled.
- **The threshold objective is degenerate for this set.** D-024 tunes on character-level span F1, but predicted spans are whole claims (median 96 chars) and gold spans are the changed number (median 4 chars), so flagging a claim costs more false characters than it gains and both detectors' thresholds land at the bottom of the grid. Not changed after seeing test: M1 fixes its objective (and token-level spans from the typed verifiers) before its own evaluation.
- **First complete pilot run (Kaggle T4, commit a8d0594) exposed an alignment flaw (D-027).** Test response F1 ours 0.549 / B1 0.506, span F1 0.034 / 0.022 (below the 0.667 of flagging everything). 30 of 88 faithful test answers, all verbatim in the evidence, had a claim scored as contradicted: the "most decisive window" rule let an unrelated window's contradiction hide the window stating the claim. Fixed to the most entailing window; the pilot is re-run, and these numbers are kept here only as the record of the bug.
- It also confirmed the expected NLI weakness: injected number/date swaps are often still entailed (e.g. a changed year at entail 0.73), the motivation for the typed verifiers (C2).
- The first full CPU pilot run was still in its NLI step after 4+ hours. Profiling: ~12k NLI pairs, and the mDeBERTa forward pass on 4 laptop cores is the bottleneck, not text processing (D-026).

**Next**
- Small demo fixes (honest timing, an example question the corpus actually covers), then M1 planning: typed verifiers (C2), refusal handling, and the tuning objective fixed before any M1 evaluation.

## 2026-11-20

**Done**
- T01 merged (#5).
- **T02: CI.** `.github/workflows/ci.yml` runs on every PR and on pushes to `main`.
  - It builds the same `Dockerfile` used for local development, with the Docker layer cache stored in GitHub Actions.
  - It then runs `ruff check`, `ruff format --check` and `pytest` in the container. Tests marked `slow`/`gpu` are excluded.
  - Actions are pinned by commit SHA.
  - `actionlint` 1.7.12 reports 0 errors.
- README CI badge. T02 merged (#6). Branch protection enabled on `main` (DECISIONS D-006).
- **T03: language registry.** `configs/languages.yaml` covers the 9 deck languages, with Hindi the only one enabled (D-007).
  - Loader and validation in `src/indichallu/languages.py`.
  - `tests/test_languages_config.py` checks the config against the deck and against Python's Unicode database: digits, scripts, blocks and endonyms. It also checks that malformed configs are rejected.
  - 49 tests pass in the container.
- **T04: record schema.** `src/indichallu/data/schema.py` implements the CLAUDE.md §6 record as pydantic models (D-008).
  - Enums: the 4 error types, the 3 verdicts, response label, source, split.
  - Validation of offsets against the original answer and of the evidence contract.
  - Atomic, UTF-8 JSONL read/write.
  - `tests/test_schema.py` uses the slide-17 worked example as its fixture, with offsets computed from the strings, plus 23 rejection cases, each checked to fail for the intended reason.
  - 84 tests pass in the container.
- T04 merged (#8), after fixing the Codex review finding (the claim score matrix is now all-or-nothing).
- **T05: run utilities.** `src/indichallu/runs.py` (D-009).
  - Seeding: `set_seed`. Config handling: `load_config`, `apply_overrides` (only existing keys), `config_hash`.
  - Provenance: `git_info` and `git_diff`, `environment_info` (packages, CUDA, GPUs).
  - `start_run` creates `results/runs/<run_id>/` with `config.yaml`, `meta.json`, and `git.diff` when the tree is dirty. `Run.add_model` requires a revision. The status records `completed` / `failed`.
  - `git` added to the dev image (+ `safe.directory`).
  - 113 tests pass. Git tests use a throwaway repo, so they don't depend on this repo's state.
  - Codex review fixes: 32-bit seed bound checked before the folder exists; strict, explicitly reset deterministic mode.
- T05 merged (#9), after fixing 2 Codex findings (seed range, strict deterministic mode).
- **T06: offset maps.** `src/indichallu/text/offsets.py` (D-010).
  - `OffsetMapBuilder` records copy / replace / delete / insert edits. `OffsetMap.to_source`/`to_target` map spans both ways. `then`/`compose` chain transforms.
  - `tests/text/test_offsets.py` covers:
    - Devanagari, Bengali, Tamil and Telugu digit replacement
    - the slide-17 answer written with Devanagari digits (the claim span maps back to `२१`)
    - expansion, contraction, deletion (ZWNJ), insertion
    - an insertion inside an earlier expansion
    - associativity
    - 200 random edit sequences checked against ground truth
    - 100 random compositions checked against a set-based reference
  - First design (bisection over monotone intervals) was replaced: composition can produce non-monotone intervals. A regression test covers it.
  - Doctests now run in CI (D-011). The first builder docstring example had an off-by-one; it is fixed and now executed.
  - 431 tests pass.
- T06 merged (#10), Codex: no findings.
- **T07: normalisation.** `src/indichallu/text/normalize.py` (D-012).
  - `nfc()`: exact NFC with an offset map, computed in chunks split at safe boundaries.
  - `indicnlp_normalize()`: the library's output, diff-aligned to its input.
  - `normalize()`: NFC → IndicNLP with one composed map. `align()`: a generic diff-based map for black-box transforms.
  - First boundary rule was too conservative: a NFC-changed char like U+095B dragged its neighbour into its chunk. Fixed to decide by the decomposition's first character, as ICU does. A test pins it.
  - Tests cover:
    - NFC equal to `unicodedata` on 300 random Indic strings and 3000 "hard" strings (all decomposable characters, combining marks, Hangul);
    - two-part vowels in Bengali, Tamil, Malayalam, Kannada and Telugu;
    - mark reordering;
    - IndicNLP output identical to the library's, with ZWNJ / `|` / visarga edits mapping back;
    - every configured language round-tripping its endonym and native digits;
    - the slide-17 answer with ZWNJ, `ज़` and `|` noise mapping back to the original.
  - 959 tests pass.
- T07 merged (#11) with an open Codex finding: the diff-based IndicNLP alignment mis-attributed repeated words (`राम:रामः`). **Fixed in a follow-up PR:**
  - `align()` is now a banded, globally optimal LCS-style alignment (substitution cost 2) that walks both strings in step.
  - Tests check that word k of the output maps back inside word k of the input:
    - real IndicNLP on repetitive noisy text: 90 cases, all 9 languages;
    - 200 synthetic edit cases;
    - the exact Codex case;
    - pure substitutions stay exact.
  - Out-of-suite stress:
    - IndicNLP: 0 / 1,350 failures;
    - harsh synthetic edits: 70 / 5,000 misses, all genuinely ambiguous (our alignment never matches fewer characters than the true edits).
  - First attempt with substitution cost 1 failed 8 synthetic cases by tying with a shifted path; cost 2 fixed them.
  - Second Codex finding (on #12): a fixed band missed cumulative drift (33 ZWNJs + 33 `ऩ` mapped output into the deleted ZWNJs). Fixed with provably optimal band doubling, related-character substitution cost 1, and per-substitution chunking. Regression tests: drift up to 200 chars; band doubling equals unbanded cost on 60 random cases.
  - Third Codex finding (on #12): band doubling could allocate a dense grid of hundreds of MB on pathological drift. Fixed: two rolling cost rows plus 1-byte backpointers, and a 2M-cell work budget with a coarse-but-safe fallback (exact up to 300-char drift; at most 2.7 s and < 3 MB at 20k chars). Tests: a spy asserts no pass exceeds the budget; the forced fallback is safe; moderate drift stays exact.
  - 1,321 tests pass.
- Follow-up #12 merged; Codex: no findings on the final commit.
- **T08: Indic digits.** `src/indichallu/text/numerals.py` (D-013).
  - `to_ascii_digits()` converts each native decimal digit to ASCII with an exact 1:1 offset map. It covers the 8 configured digit blocks, or every `Nd` digit with `scope="all"`.
  - `has_native_digits()`.
  - `normalize(..., ascii_digits=True)` chains it after NFC → IndicNLP.
  - Tests cover:
    - Devanagari / Bengali / Tamil / Telugu years mapping back digit by digit;
    - all 9 languages;
    - the table checked against `unicodedata.digit`;
    - non-decimal Tamil numerals left alone;
    - `scope="all"`;
    - 100 random strings;
    - the slide-17 answer with `२१`, ZWNJ and `|` through the full pipeline back to the original;
    - the full pipeline in every language.
  - 1,451 tests pass.
- T08 merged (#13), after fixing a Codex finding (scope validation in `has_native_digits`).
- **T09: sentences and tokens.** `src/indichallu/text/sentseg.py` (D-014).
  - **Found that IndicNLP's `sentence_split` silently drops text** (6 of 19 chars kept on one input). Replaced its boundary logic with our own, keeping its delimiter choice and abbreviation list. Cut positions are mapped back, so sentences partition the original exactly.
  - `tokens()`: a Unicode-category tokenizer with absolute offsets. Indic words stay whole; Indian-grouped numbers are one token.
  - Tests:
    - 11 rule cases;
    - a regression on the exact input IndicNLP loses text on;
    - 200 random "never lose text" cases;
    - 150 random cases of agreement with IndicNLP where it is lossless;
    - an edge-ZWNJ case;
    - all 9 languages;
    - 8 token cases, a window, and 150 random partition cases.
- **Invisible characters:** 7 files had literal ZWNJ/ZWJ/NBSP. They are replaced with escapes, and `tests/test_source_hygiene.py` now guards against it (D-015). A planted ZWNJ is caught.
- 2,026 tests pass. The text layer (T06–T09) is complete.
- T09 merged (#14), Codex: no findings.
- **T10: IndicQA download.**
  - `configs/data/indicqa.yaml` pins the full revision plus size and SHA-256 for all 9 languages.
  - `src/indichallu/data/download.py`: a verified, atomic `fetch()`.
  - `scripts/download_indicqa.py` (D-016).
  - Real Hindi download: 2,673,518 bytes, SHA-256 matches the pin; a re-run reuses the file. Format is SQuAD-style JSON `{version, data}`.
  - Tests:
    - a local HTTP server covers download, reuse, corrupt-file replacement, wrong hash/size (nothing left behind) and HTTP 404;
    - config checks;
    - an opt-in `network` test against the real file.
  - Caught my own misreading of the HF tree listing (sizes and hashes shifted by one file) before pinning anything.
  - 2,040 tests pass.
- T10 merged (#15), Codex: no findings.
- **T11: IndicQA loader.** `src/indichallu/data/loaders/indicqa.py` (D-017).
  - Passages are deduplicated with content-hash IDs. QA pairs link to their gold passage, with an unanswerable flag.
  - **Found that 894 of 1,052 Hindi answer offsets in the source data are wrong.** Investigated: always shifted forward 0–60 chars, and no unit explains it. Offsets are realigned with a recorded status: 158 exact, 675 unique, 218 nearest, 1 ambiguous, 0 not found. Every kept offset is verified.
  - Tests:
    - a fixture covering exact / shifted / padded / unanswerable / repeated answers and duplicate contexts;
    - realignment rules;
    - malformed input;
    - a real-file test (skipped where the data isn't downloaded, e.g. CI).
  - 2,054 tests pass.
- T11 merged (#16), Codex: no findings.
- **T12: train/val/test split.** `src/indichallu/data/split.py` + `configs/data/splits.yaml` (D-018).
  - 60/20/20, seed 13, grouped by article; deterministic through hash ranking.
  - **The leakage check caught 3 Hindi questions repeated across articles** and landing in different splits. Groups sharing a question are now merged.
  - Also fixed: plain largest-remainder rounding gave an empty test split for 3 groups.
  - Hindi: passages 156/52/53, questions 950/282/315, no leakage.
  - Tests:
    - exact counts, with no empty split for any n from 0 to 499;
    - order independence; a pinned assignment;
    - multi-paragraph articles stay together;
    - shared questions stay together for 20 seeds;
    - planted leaks are caught;
    - config validation;
    - real-file test (skipped in CI).
  - 2,075 tests pass.
- T12 merged (#17), Codex: no findings.
- **T13: corpus statistics + dataset card** (D-019).
  - `src/indichallu/data/stats.py`, `scripts/corpus_stats.py`. `compute` writes the committed `results/corpus_stats/indicqa.json`; `render` fills the AUTO block in the new `docs/dataset_card.md`.
  - `render --check` runs in CI through pytest, so the card can't drift from the JSON.
  - Downloaded and computed **all 9 languages** (about 22 MB; every file matched its pinned hash; the loader worked on all of them).
  - Findings:
    - offsets are wrong in every language (only 11–27% correct as given);
    - "not found" answers in ml/ta/kn/mr are genuinely different text;
    - passage length varies a lot by language.
  - 2,085 tests pass.
- **Week 1 data tasks (T10–T13) done.**
- T13 merged (#18), after fixing a Codex finding: cached data files are now re-verified before computing stats (`verified_local_path`).
- **T14: embedder wrapper.** `src/indichallu/retrieval/embed.py` + `configs/retrieval/embedders.yaml` (D-020).
  - bge-m3, mE5-large and mE5-small at full pinned revisions, with prefixes checked against the model cards.
  - NFC input, float32, normalised output, shape and finiteness checks, an atomic disk cache keyed by config and texts.
  - 16 unit tests with a fake encoder (prefixes, NFC, normalisation, empty input, bad encoder output, cache hits and misses for every config change, key collisions, corrupt cache).
  - Real `multilingual-e5-small` slow test passes locally: a Hindi query ranks its passage first.
  - 2,107 tests pass.
- T14 merged (#19), after fixing a Codex finding: cached embeddings now get the same checks as fresh ones.
- **T15: index + retrieval.** `src/indichallu/retrieval/index.py`, `retrieve.py` (D-021).
  - Exact FAISS inner-product index with deterministic tie-breaking (exact rescoring when a tie reaches FAISS's cut-off).
  - Atomic save/load with embedder metadata and a passages fingerprint.
  - `Retriever` returns schema `RetrievedPassage`s with scores, ranks and `is_gold`, and refuses a mismatched embedder.
  - Tests:
    - brute-force agreement for k = 1/5/50/80;
    - ties at the cut-off, with the fallback path confirmed;
    - validation; save/load round trip, mismatch and damage;
    - fingerprint;
    - gold flags and ranks;
    - results validate inside a `Record`.
  - 2,127 tests pass.
- **M0 sprint (user: finish M0 today; remaining tasks bundled into ~5 PRs).** `qwen3:4b` pulled in Ollama (4.0B, Q4_K_M, 2.5 GB).
- **Bundle 1, metrics (T16–T18, T20):** `src/indichallu/eval/{retrieval,detection,spans,fairness}.py` (D-022).
  - Recall@k / nDCG@k / MRR; P/R/F1 / balanced accuracy / AUROC with `None` when undefined; character span-F1, token IoU, exact-span match, all per type; per-language / pooled / macro / worst.
  - 33 tests: hand-computed values, 20 random comparisons with scikit-learn, the slide-17 worked example as a perfect detection, partial overlap, wrong type, CONTRADICTED, two-language fairness.
- **Bundle 2, generation (T21–T23)**, PR #22: Ollama/OpenAI-compatible/mock backends, Hindi prompt (pending review), resumable cache, `scripts/generate_answers.py`. **Ollama doesn't detect the GPU**, so CPU only (~5 min per 3-passage Hindi prompt). A seeded 60-question sample is generating in the background.
- **Bundle 3, detection (T24–T27, T33–T34):**
  - rule-based Hindi decomposer;
  - windowed mDeBERTa alignment against every passage;
  - three-verdict aggregation;
  - B1 (sentence-level);
  - val-only threshold tuning.
  - **The slide-17 worked example passes with the real NLI model** (claim 1 SUPPORTED 0.79; claim 2 UNSUPPORTED, NUMERICAL).
- **Generator fix (PR #22):** the Ollama tag `qwen3:4b` is **Qwen3-4B-Thinking-2507**. It wrote English reasoning instead of Hindi answers despite `think: false` and `/no_think`, and its recorded HF source was wrong. Switched to `qwen3:4b-instruct-2507-q4_K_M` (Qwen3-4B-Instruct-2507, Apache-2.0), which answers in Hindi. The unusable sample run was stopped.
- **Bundle 4, pilot + evaluation (T19, T28–T30, T34–T35, T37–T39):**
  - typed NUMERICAL/TEMPORAL injection that keeps the digit script;
  - the pilot builder (faithful gold sentence vs injected, gold-in-top-3 only, val/test);
  - `scripts/run_pilot_eval.py`: retrieval metrics on all test questions, our detector vs B1, val-tuned thresholds, test metrics → `results/m0/pilot.json`;
  - `scripts/make_tables.py` (README block, `--check` in CI);
  - README with architecture, quickstart and the generated results block;
  - Gradio demo (`demo/app.py`) with tested rendering (`indichallu.viz`).
- Retrieval in M0 uses mE5-small as a labelled stand-in, since bge-m3 and mE5-large were not approved.
- Pending human checks: Hindi prompt review (T22) and the spot-check of generated answers (T36), both sent to the maintainer.
  - A smoke run against the real repo recorded the commit, dirty flag, diff, model revision and package versions.

**Next**
- T16: `eval/retrieval.py` (Recall@k, nDCG@k, MRR), T17: `eval/detection.py` (P/R/F1/BA/AUROC), T18: `eval/spans.py` (span F1, token IoU, exact match).

## 2026-11-19

**Done**
- Repo set up and published. Governance merged: CODEOWNERS and the "never commit to main" rule (#1). CodeRabbit config (#2).
- Planning docs merged (#4): `PLAN.md` (traceability matrix + M0 tasks), `RESOURCES.md` (all HF resources checked), `DECISIONS.md` (D-001 to D-004).
- **T01 — Docker dev environment.**
  - `Dockerfile` (base `python:3.11-slim` pinned by digest, Python 3.11.18) and `docker-compose.yml` (`dev` service, source bind-mounted, HF cache volume, Ollama on the host via `host.docker.internal`).
  - `pyproject.toml` with exact pins for direct dependencies. Full frozen set in `requirements-lock.txt` (89 packages, CPU torch 2.15.0), generated by `scripts/lock_deps.sh`.
  - Empty `src/indichallu/` package. `tests/test_environment.py` checks the Python version, the package import and the core dependency imports.
  - Verified in the container: `pytest` 3 passed; `ruff check` and `ruff format --check` clean. Image size 2.84 GB.

**Broke / learned**
- numpy 2.5.x requires Python ≥ 3.12, so it's pinned to 2.4.6, the newest release that supports 3.11.
- Main's history was rewritten to remove commit trailers. That auto-closed PR #3, which was replaced by #4.

**Next**
- T02: GitHub Actions CI (CPU pytest + ruff), branch protection on `main`.
- T03: `configs/languages.yaml`.
- T00: request IndicNER access; `ollama pull qwen3:4b`.
