# Decisions

Short ADR-style records of every non-obvious choice. Newest last. Each entry: context → decision → consequences.

---

## D-001 · Development environment: Docker (2026-11-19)

- **Context:** The dev laptop has no Python install. Docker Desktop is available. CI runs on Linux.
- **Decision:** All development and tests run in a Docker container built on `python:3.11-slim` with CPU PyTorch. No local Python install.
- **Consequences:** Local and CI environments match. GPU work doesn't run in this container: generation goes through Ollama on the host, and heavy runs go on Colab/Kaggle.

## D-002 · Compute: laptop + free cloud T4 (2026-11-19)

- **Context:** The laptop GPU is an NVIDIA GeForce GTX 1650 Ti with 4 GB VRAM (`nvidia-smi`, driver 566.36). The Stage I deck (slide 20) commits to a GPU with at least 16 GB.
- **Decision:** Use the laptop for development, the Ollama generator and the demo. Use a free Colab/Kaggle T4 (16 GB, maintainer's account) for embedding the corpus, large-scale NLI scoring, 7–10B generators and fine-tuning.
- **Consequences:** Slide 20's [INSERT GPU MODEL] is filled from run metadata. Runs on the T4 must checkpoint to survive session limits.

## D-003 · M0 generator: `qwen3:4b` via Ollama (2026-11-19)

- **Context:** M0 needs one Hindi-capable generator that fits a 4 GB GPU and has an open-source licence. Candidates checked on HF and the Ollama registry on 2026-11-19:
  - `qwen2.5vl:3b`: Qwen Research Licence (non-commercial), and a vision encoder we don't use.
  - `qwen3:4b`: Apache-2.0, 2.50 GB, card states 100+ languages.
  - `qwen2.5:1.5b`: Apache-2.0, 0.99 GB.
  - `qwen2.5:7b` / `qwen2.5vl:7b`: Apache-2.0, but 4.68 / 5.97 GB, which doesn't fit in 4 GB.
- **Decision:** `qwen3:4b` (HF source `Qwen/Qwen3-4B`, revision `1cfa9a720891`), served by Ollama and called through the OpenAI-compatible backend. Thinking mode is off. Decoding settings are fixed in `configs/generation/m0.yaml`. `qwen2.5:1.5b` is the fallback.
- **Consequences:** Run metadata records the Ollama manifest digest as well as the HF revision. White-box baseline B4 (logit-based uncertainty) needs an HF Transformers model on the T4, not Ollama. Hindi output quality is still to be measured in T23 and T36.

## D-004 · Free and open-source only (2026-11-19)

- **Context:** The maintainer's rule is that everything must be free and open source, with no paid API budget.
- **Decision:** No paid APIs. Prefer models and datasets under OSI-approved or open-data licences (Apache-2.0, MIT, CC-BY, CC0). LLM-as-judge (B3) and auto-labelling use open models run locally or on the free T4.
- **Consequences:** Open-weight models under non-OSI licences (Llama 3.x incl. Nanda, Gemma 3) and datasets without clear licences need an explicit decision (PLAN.md Q12, Q14).

## D-005 · Dependency pinning (2026-11-19)

- **Context:** CLAUDE.md requires pinned dependencies and reproducible runs. The dev container installs the CPU build of PyTorch; Colab/Kaggle use the CUDA build.
- **Decision:**
  - Direct dependencies are pinned exactly (`==`) in `pyproject.toml`.
  - The full transitive set is frozen in `requirements-lock.txt` by `scripts/lock_deps.sh`, which resolves inside the same digest-pinned base image as the `Dockerfile`.
  - `torch==2.15.0` comes from the PyTorch CPU index in Docker. GPU notebooks install the same version's CUDA build.
  - `numpy` is pinned to 2.4.6, because 2.5.x requires Python ≥ 3.12.
- **Consequences:** Changing any pin means re-running the lock script and rebuilding the image. GPU-only packages (`bitsandbytes`, `accelerate`) will go into a separate optional extra when M1 needs them.

## D-006 · Branch protection on `main` (2026-11-20)

- **Context:** CLAUDE.md §2 says never commit to `main` directly. CODEOWNERS only *requests* review. The maintainer is the only code owner, and GitHub doesn't let authors approve their own PRs.
- **Decision:** `main` requires
  - a pull request,
  - a passing `test` CI check (branch doesn't have to be up to date),
  - resolved review conversations.

  Force-pushes and deleting `main` are blocked. Required approvals are **0** and code-owner review is **not** required, so the maintainer can merge their own PRs. Admins are not forced to follow these rules (`enforce_admins: false`), as an emergency escape hatch.
- **Consequences:** Every change goes through a PR with green CI. If teammates start opening PRs, raise required approvals to 1 so the maintainer reviews them. History rewrites on `main`, like the one on 2026-11-19, now need protection lifted temporarily.

## D-007 · Language registry; M0 enables Hindi only (2026-11-20)

- **Context:** Deck slide 5 puts nine languages in scope (hi, bn, ta, te, mr, kn, ml, gu, pa), with the final set fixed by corpus availability. M0 is a Hindi vertical slice. Objective 05 needs a resource level per language.
- **Decision:**
  - `configs/languages.yaml` lists all nine languages, validated by `indichallu.languages`. Unknown keys are rejected, and IndicTrans2 tags and digit ranges are checked for consistency.
  - Only `hi` has `enabled: true` for M0.
  - Each language records its ISO 639-3 code, ISO 15924 script, Unicode block and digit-zero code point, family, IndicTrans2 tag, and IndicQA file. Every Unicode field is checked against Python's `unicodedata` in the tests, not taken on trust.
  - `resource_level` is left `null`. It will be filled in M1 from a verified, cited source (planned: the Joshi et al. 2020 taxonomy), never estimated.
- **Consequences:** Turning a language on later is a one-line config change. Analysis code must handle `resource_level` being null until M1.

## D-008 · Record schema conventions (2026-11-20)

- **Context:** Every stage reads and writes the JSONL record from CLAUDE.md §6. The span metrics and the "points back at a retrieved passage" contract only hold if the schema enforces them.
- **Decision** (`src/indichallu/data/schema.py`):
  - **Offsets** are Python `str` indices (Unicode code points) into the **original, un-normalised** answer, half-open `[start, end)`. A claim's `text` must equal `answer[start:end]`. Paraphrased claims (e.g. from LLM decomposition in M1) will need a separate field, not a looser check.
  - **Contract:** SUPPORTED and CONTRADICTED claims must name a `best_passage_id`. UNSUPPORTED claims may name one or none. Every passage ID mentioned anywhere must be in `retrieved`.
  - **Retrieval carried forward:** `retrieved` is required, non-empty, with unique IDs and ranks exactly 1..n.
  - **Score matrix:** `claims[].passage_scores` holds the claim's NLI scores against each retrieved passage (deck slide 17 step 02 / CLAUDE.md §3 row 8). This field is an addition to the §6 example. It is **all-or-nothing**: either empty (baselines with no NLI step, e.g. B2–B4) or exactly one row for every retrieved passage, so a partial matrix can't pass as valid. (From the Codex review on PR #8.)
  - **Error types:** `claims[].type` (predicted) and `labels.spans[].type` (gold) use the four-type taxonomy. A SUPPORTED claim cannot carry an error type.
  - **Response label** is `faithful` | `hallucinated`. It must agree with the spans (hallucinated ⇔ ≥1 span). Gold spans may not overlap.
  - `natural` records must name their generator. `injected`/`translated` records may omit it.
  - **Validation:** NLI probabilities must sum to 1 (±1e-3). Unknown fields are rejected everywhere, except backend-specific decoding extras.
  - **JSONL:** UTF-8 without `\u` escapes, one compact line per record, atomic writes, line numbers in parse errors.
- **Consequences:** Invalid records fail at write/read time instead of producing silently wrong metrics. Schema changes need a decision entry and a test update.

## D-009 · Run folders, provenance and seeding (2026-11-20)

- **Context:** CLAUDE.md §2 requires config-driven, seeded runs. Each run must write `results/runs/<run_id>/` with the resolved config, git commit and model revisions. Every reported number has to be traceable back to a run.
- **Decision** (`src/indichallu/runs.py`):
  - `run_id = <UTC yyyymmdd-HHMMSS>-<name>-<8-char config hash>`. Existing folders are never overwritten.
  - **`config.yaml`** holds the fully resolved config. Overrides are `dotted.key=value`, parsed as YAML. Only existing keys can be overridden, so typos fail.
  - **`meta.json`** records:
    - git commit, branch and dirty flag
    - models, each with a **mandatory** revision
    - seed and determinism flag
    - Python, platform, and versions of the tracked packages
    - CUDA version and GPU names
    - the command line
    - start/end time, and a status of `running` / `completed` / `failed` (with the error)
  - **`git.diff`** is saved when the tree is dirty. `require_clean=True` refuses to start from a dirty tree; use it for every number that gets reported.
  - **Seeding:** the config must contain `seed`, an int in [0, 2³²−1] (NumPy's limit). It is validated before the run folder is created. `set_seed` seeds Python, NumPy and PyTorch (CPU + CUDA). `deterministic=True` uses PyTorch's **strict** deterministic mode, which raises on a nondeterministic operation instead of warning. The mode is set explicitly, on or off, on every call, so the recorded `deterministic` flag always matches PyTorch's actual state. (From the Codex review on PR #9.)
  - **git in the image:** `git` is installed in the dev image, and `/workspace` is marked a git `safe.directory` (the bind-mounted repo has a different owner). Without this, provenance can't be recorded in Docker or CI.
- **Consequences:** Every experiment script goes through `start_run`. Reported results must come from runs with `dirty: false`.

## D-010 · Offset-map semantics (2026-11-20)

- **Context:** CLAUDE.md §2 says spans are computed on original offsets, and every text transformation needs a map back to the original. Normalisation can expand (U+0958 → क + nukta), contract, delete (ZWNJ) and replace (Indic → ASCII digits).
- **Decision** (`src/indichallu/text/offsets.py`):
  - A transformation is recorded left to right as **copy** (exact 1:1) or **replace n source chars with any string**. Deletion and insertion are special cases of replace.
  - Each target char stores the source interval it came from. Characters from one replacement share the **whole** chunk, because a chunk can't be split meaningfully.
  - A span maps to the **hull** of its characters' intervals:
    - spans inside copied text map exactly;
    - touching part of a replaced chunk expands to the whole chunk;
    - a fully deleted source span maps to the empty target span where it was;
    - an inserted char at the exact edge of a source span is not attributed to it (only insertions strictly inside are).
  - Maps compose (`m1.then(m2)`, `compose([...])`), so normalisation steps chain into one map back to the original.
  - Lookups are linear scans, not bisection. Composed intervals need not be monotone: an insertion can land inside an earlier expansion. Texts are short, so this costs nothing that matters.
- **Consequences:** Every text transform in `text/` returns `(output, OffsetMap)`. Spans found on normalised text are mapped with `to_source` before they are stored in a record.

## D-011 · Doctests run in CI (2026-11-20)

- **Context:** The first `OffsetMapBuilder` docstring example had an off-by-one offset. That is exactly the error class this project must avoid in documentation too.
- **Decision:** pytest runs with `--doctest-modules` over `src/` as well as `tests/`, so every `>>>` example is executed in CI.
- **Consequences:** Docstring examples must be correct and runnable. Illustrative snippets that shouldn't run use a `::` literal block instead of `>>>`.

## D-012 · Normalisation pipeline: NFC, then IndicNLP (2026-11-20)

- **Context:** Deck block diagram box 1 ("Normalisation & Script Handling"); CLAUDE.md §3 row 2: NFC + IndicNLP normaliser, all with offset maps. Python's `unicodedata` and IndicNLP return no offsets. IndicNLP (v0.92) does more than script fixes:
  - decomposes nukta letters;
  - deletes ZWJ/ZWNJ, word joiner, soft hyphen and BOM;
  - turns NBSP / zero-width space into a space;
  - `|` → danda;
  - `:` after an Indic letter → visarga.

  Its punctuation step is a no-op in this version. For an unknown language code it silently falls back to a generic normaliser.
- **Decision** (`src/indichallu/text/normalize.py`):
  - **Order: NFC, then IndicNLP.** `normalize()` composes both offset maps back to the original. The output is a *matching form*, not guaranteed NFC: IndicNLP decomposes U+0929/0931/0934, which NFC keeps composed. Claims and passages must go through the same pipeline.
  - **Exact NFC map:** normalise in chunks split before characters whose canonical decomposition starts with a starter that can't compose backwards (ICU's `hasCompBoundaryBefore`).
    - "Composing starters" (e.g. Bengali U+09BE, Tamil U+0BBE, Malayalam U+0D3E, Kannada U+0CD5, Hangul V/T) are derived from the Unicode data at first use (0.16 s), not hand-listed.
    - Every call checks the result equals `unicodedata.normalize("NFC", ...)`.
    - Stress-tested on 100k random strings from all decomposable characters, combining marks and Hangul: 0 mismatches.
  - **IndicNLP map:** IndicNLP is treated as a black box and its output aligned to its input. This is preferred over re-implementing its rules, which would drift from the library.
    - **Alignment method (revised 2026-11-20, Codex review on PR #11):** the first version used `difflib.SequenceMatcher`. Its longest-common-substring matching mis-attributed repeated text. For `राम:रामः` → `रामःरामः`, the first output word mapped to the *second* source word.
    - `align()` now uses a globally optimal alignment that walks both strings in step. Costs:
      - insert/delete 1;
      - substituting a **related** char costs 1: same NFKD base letter (ऩ→न), same digit value (२→2), or whitespace→whitespace;
      - any other substitution costs 2, i.e. LCS-like. With a flat cost of 1, unrelated nearby edits could tie with a path shifted by one char that swallowed a separator.
    - **Band doubling (Codex review on PR #12):** the alignment starts with a ±32-char band around the diagonal and doubles it until the result is *provably* globally optimal. A path that leaves the band costs ≥ `|m−n| + 2·band + 2`, because only insert/delete change the diagonal and each costs 1. A fixed band missed cumulative drift: deletions then expansions that cancel out in length, e.g. 33 ZWNJs + 33 `ऩ`.
    - **Chunking:** each substitution starts its own chunk, and the inserts/deletes right after it join it (`ऩ` → `न`+nukta is 1→2; `ে`+`া` → `ো` is 2→1). Inserts/deletes with no substitution before them are their own chunk (deleted ZWNJs). The earlier rule of "every differing region is one chunk" turned a region with no matching chars into a single chunk.
    - **Bounded work (Codex review on PR #12, second round):** a pass keeps only two rows of costs plus one byte of backpointer per band cell. Before each pass the cell count (rows × band width) is checked against `MAX_ALIGN_CELLS` = 2,000,000. Beyond that, the differing middle becomes **one coarse chunk**. That is still safe, because every span maps to a region containing its true source; it is just less precise.
      - Measured on n ZWNJs + n `ऩ`: exact up to n = 300, then coarse but safe; at most 2.7 s and < 3 MB peak even for 20,000 chars.
      - The dense full-grid version would have needed hundreds of MB.
    - The common prefix and suffix are copied directly, and identical text is a fast path. Runs of pure 1:1 substitutions stay exact per char.
    - **Verification:**
      - real IndicNLP output on repetitive noisy text, including 40-ZWNJ runs: 1,350 texts across all 9 languages, 0 cases where output word k maps outside source word k;
      - band doubling matches an unbanded alignment's cost on 60 random long-drift cases;
      - 0.02 s for 2,000 chars;
      - in a harsher synthetic stress run (25% of chars edited, with edits reusing neighbouring letters), the remaining 70/5,000 word-provenance misses are all genuine ambiguity: in every one our alignment matches at least as many characters as the true edit history (62 more, 8 equal, 0 fewer).
  - Only the 9 configured languages are accepted, so IndicNLP's silent generic fallback can't happen. IndicNLP options are passed through; their names are checked, and library defaults are used unless set.
- **Consequences:** Digit normalisation (T08) is a separate step that composes onto this map. `:` → visarga can alter text like `समय: 10`. This is IndicNLP's documented behaviour and is accepted for matching. Spans are always reported on the original.

## D-013 · Indic digits → ASCII (2026-11-20)

- **Context:** CLAUDE.md §3 row 2 requires Indic digit normalisation with offset maps. Passages and answers mix native and ASCII digits (`२१` vs `21`), which must compare equal for matching and for the NUMERICAL checks.
- **Decision** (`src/indichallu/text/numerals.py`):
  - `to_ascii_digits()` replaces each native decimal digit with its ASCII digit, one code point for one. The offset map is exact per character.
  - **Default scope `"indic"`:** the decimal digits of the configured languages, i.e. 8 digit blocks, since hi and mr share Devanagari. The table is built from `configs/languages.yaml`, not hand-listed. `scope="all"` converts any Unicode decimal digit (`Nd`), e.g. Arabic-Indic or full-width.
  - **Non-decimal numerals are not converted** (Tamil `௰` 10, `௱` 100, `௲` 1000; Bengali currency numerators). They are not positional digits, so a 1:1 swap would change the value. Parsing them is the typed NUMERICAL verifier's job (C2, M1).
  - `normalize(..., ascii_digits=True)` chains this after NFC → IndicNLP with one composed map. It is **off by default** so the pipeline's output stays in the source script; matching and detection configs turn it on.
- **Consequences:** Digit grouping and number parsing (Indian `1,00,000`, decimals, mixed scripts) are out of scope here and belong to the typed verifier.

## D-014 · Sentence segmentation and tokens (2026-11-20)

- **Context:** Claim decomposition (T24) and Token IoU (D82) need sentences and tokens with offsets into the original text (CLAUDE.md §3 rows 2, 7, 14).
  - IndicNLP's `sentence_split` returns strings without offsets.
  - Its period-merging pass **silently drops text**: on one input it kept 6 of 19 non-space characters. Even `'क. ख. डॉ. ग आया.'` is merged with a stray leading space.
  - It also never splits on `।`, `?` or `!` right after a digit (`आयु 21। अब` stays one sentence), and splits `क?!` into `क?` and `!`.
- **Decision** (`src/indichallu/text/sentseg.py`):
  - **Sentences:** we keep IndicNLP's *delimiter choice* (for hi/bn/pa text containing a danda only `? ! । ॥` end sentences, otherwise `.` too) and its *abbreviation list* (`is_acronym_abbvr`), but use our own boundary logic. Boundaries are found on the normalised text (so `|` typed for a danda works). The **cut positions** are mapped back and the original is split there, so sentences **partition the original**: no text is ever lost. A piece made only of characters normalisation deletes (e.g. an edge ZWNJ) is merged into a neighbour.
  - **Rules:**
    - `.` does not end a sentence after a digit (`21.`, `3.5`), after a listed abbreviation (`डॉ`, `श्री`, …) or after a single *bare* letter (initials `क.`, `A.`). Letters with vowel signs are excluded on purpose: `है.` and `में.` do end sentences.
    - Other delimiters after digits do split.
    - Runs of delimiters and closing quotes/brackets stay with their sentence.
    - IndicNLP's "a one-word sentence glues its neighbours" heuristic is not reproduced, because it is where the text loss happens.
  - **Tokens:** our own tokenizer on the original text, by Unicode category.
    - A word is a run of letters, marks, digits and ZWJ/ZWNJ. Python's `\w` would split at vowel signs and viramas.
    - A number keeps `,`/`.` between digits (`1,00,000.50`, `२,५००.७५`).
    - Every other non-space char is its own token.
    - `tokens(text, start, end)` returns absolute offsets for a window (e.g. a claim span).
- **Consequences:**
  - Where IndicNLP is lossless (danda text, no digits or repeated delimiters), our sentences equal its output; a test checks this.
  - Elsewhere they differ by the rules above, which are documented and tested.
  - Initials whose letter carries a vowel sign (`पी.`) do split.

## D-015 · No literal invisible characters in source (2026-11-20)

- **Context:** ZWNJ/ZWJ/NBSP had ended up written literally in 7 source and test files instead of as escapes. Behaviour was unaffected, but they are invisible in an editor and in review, and easy to break by accident.
- **Decision:** Such characters are written as escapes (`"\u200c"`) or `chr(0x200C)`. `tests/test_source_hygiene.py` fails on any Unicode format character (`Cf`), NBSP or narrow NBSP in `src/`, `tests/`, `configs/`, `docs/`, `scripts/`, the README or CLAUDE.md. I checked it fails when a ZWNJ is planted.
- **Consequences:** The data itself (`data/`, `results/`) is not scanned; its invisible characters are content.

## D-016 · Pinned, checksum-verified data downloads (2026-11-20)

- **Context:** CLAUDE.md §2 says every run must be reproducible and data is git-ignored, with download scripts committed. IndicQA's loading script is refused by recent `datasets` versions, so its per-language JSON files are fetched directly (§4.4).
- **Decision:**
  - **`configs/data/<dataset>.yaml`** records the repo, the **full 40-char revision**, the licence, and for each file its **size and SHA-256** (the Git LFS object id). For IndicQA these were read from the Hugging Face API on 2026-11-20, for all 9 configured languages.
  - **`indichallu.data.download.fetch()`**:
    - streams to a temp file while hashing, and moves the file into place only if size and hash match;
    - on any mismatch or HTTP error, raises and leaves nothing behind;
    - reuses a valid existing file without network access, and replaces a corrupt one.
  - Downloads go to `data/raw/<name>/<revision[:12]>/`, versioned on disk and git-ignored.
  - The User-Agent is generic, with no personal details.
  - **`scripts/download_indicqa.py`** downloads the *enabled* languages by default (`--lang`, `--all` otherwise).
  - **Tests** use a local HTTP server, so CI needs no network. A `network`-marked test (excluded by default; `pytest -m network`) checks the real Hindi file against its pin.
- **Consequences:** A changed upstream file fails loudly instead of silently changing results. New datasets get their own pinned config. **Code that reads cached data goes through `verified_local_path()`**, which re-checks size and SHA-256, so a file changed or corrupted after download is never analysed as the pinned revision (Codex review on PR #18). `corpus_stats.py compute` records the hash of the bytes it actually read.
- **Lesson:** my first, text-sliced reading of the HF tree listing paired each path with the *next* file's size and hash. The pins come from properly parsed JSON. The config test also rejects duplicate hashes, which catches copy-paste mistakes.

## D-017 · IndicQA loading and answer-offset realignment (2026-11-20)

- **Context:** The M0 corpus is IndicQA Hindi. I inspected the pinned file (2,673,518 bytes):
  - **Shape:** SQuAD-style, 261 articles, each with one paragraph. 261 unique contexts (1,156–8,857 chars, median 1,997).
  - **Questions:** 1,547, each with exactly one answer. Category `NO` (495) means unanswerable, marked by `text == ""` and `answer_start == null`. `SHORT` (1,052) means answerable.
  - 54 questions are not in NFC.
  - **The given `answer_start` is wrong for 894 of 1,052 answers.** Every answer text does occur in its context, always at or *after* the given offset (shift 0–60 chars, median 6, p95 28). No single unit explains the shift: bytes match 12, UTF-16 units 90, and counts of newlines, spaces, marks, viramas or ZWJ/ZWNJ at most 90 of 779.
- **Decision** (`src/indichallu/data/loaders/indicqa.py`):
  - **Passages** are deduplicated by content. The ID is `<lang>-p` + 10 hex chars of the context's SHA-256, independent of file order. The first title wins.
  - **QA pairs** get the ID `<lang>-q` + the original id (6 digits; stable at the pinned revision). Each links to its gold passage and keeps the original `answer_start`.
  - **Answer offsets are realigned and verified:**
    - `exact` (the given offset is right);
    - `unique` (the answer text occurs once in the context);
    - `nearest` (the nearest occurrence at most `MAX_SHIFT = 80` chars after the given offset, and at least `MIN_MARGIN = 10` chars closer than the next);
    - otherwise `ambiguous` / `not_found`, with **no offset**. The question is kept, but nothing relies on its answer span.
  - Answer text is whitespace-trimmed and the offset adjusted. Raw text is kept as-is: normalisation happens in the pipeline.
  - **Hindi result:** 158 exact, 675 unique, 218 nearest, **1 ambiguous**, 0 not found. Every kept offset slices out exactly its answer text.
- **Consequences:**
  - Anything using answer spans (e.g. building the pilot set, T30) must use `answer_start`/`answer_end` and skip `None`.
  - Retrieval evaluation is unaffected: the gold *passage* is the paragraph itself.
  - These counts belong in the dataset card (T13).
  - Other languages may behave differently; the loader reports counts per status, so check them before enabling a language.

## D-018 · Train/val/test split (2026-11-20)

- **Context:** CLAUDE.md §4.4: split by passage/question, so the same passage is never in both train and test. Thresholds are tuned on val only (§3 row 9).
- **Decision** (`src/indichallu/data/split.py`, `configs/data/splits.yaml`):
  - **Ratios** 60/20/20, **seed 13**, both in config.
  - **Group by article title.** A passage with no title is its own group. IndicQA Hindi has one paragraph per article, but other languages may not.
  - **Groups sharing an identical question text are merged first.** The leakage check found 3 Hindi questions repeated word for word across articles (e.g. "भारत को स्वतंत्रता किस वर्ष मिली थी?"), which the plain split put in different splits.
  - **Deterministic without `random`:** groups are ranked by `sha256("<seed>:<key>")` and cut into exact counts (largest remainder). This is independent of input order, Python version and platform. A test pins a concrete assignment.
  - Every split with a non-zero ratio gets ≥ 1 group when possible. Plain largest-remainder gives 2/1/0 for 3 groups.
  - **`check_no_leakage()`** fails if any passage is unassigned, or if an article, identical passage text or identical question text spans two splits.
- **Hindi result:** 258 groups (from 261 articles). Passages train/val/test 156/52/53; questions 950/282/315; unanswerable 303/93/99 (31–33% in each split). No leakage.
- **Consequences:** Changing the seed, ratios or grouping changes every split and every reported number, so it needs a new decision entry. Thresholds may only be tuned on `val` (enforced later in T34).

## D-019 · Corpus statistics and the auto-generated dataset card (2026-11-20)

- **Context:** CLAUDE.md §3 row 1 asks for an auto-generated per-language corpus stats table in `docs/dataset_card.md`. §2 says every number in the README, paper or deck is generated by a script from `results/`, never typed.
- **Decision:**
  - **Two steps.**
    - `scripts/corpus_stats.py compute` needs the data. It loads each downloaded language, applies the configured split, and writes `results/corpus_stats/indicqa.json`. This small file is **committed**, and records the dataset revision, each file's SHA-256, the split config and the package version.
    - `render` writes only the block between `<!-- BEGIN AUTO: corpus-stats -->` / `<!-- END AUTO -->` in the card. The prose around it is kept, and contains no numbers.
  - **Drift check:** `render --check` (also run by a pytest test, so in CI without any data) fails if the card's tables differ from what the committed JSON renders to.
  - **Contents per language:** passages, questions, answerable/unanswerable, median passage chars/tokens/sentences, median question tokens, answer-offset outcomes (D-017), and split sizes (D-018). All 9 configured languages are computed (about 22 MB downloaded in total, all CC-BY-4.0).
- **Findings from the first run, all 9 languages:**
  - Answer offsets are wrong in every language: the source offset is correct for only 11–27% of answers.
  - Realignment recovers 72–88%.
  - "Not found" answers range from 0 (hi, bn) to 43 (ml). Checked by hand: almost all are genuinely different text, not normalisation differences.
  - Passage length varies a lot (Kannada and Gujarati median under 900 chars, Hindi about 2,000).
- **Consequences:** After changing the loader, splits or tokenizer, rerun `compute` and `render` and commit both files. CI catches a stale card but not stale JSON (no data in CI), so the JSON is regenerated as part of any PR that changes those modules.

## D-020 · Embedder wrapper (2026-11-20)

- **Context:** Deck block diagram "Multilingual Embedder"; CLAUDE.md §3 row 3. M0 compares bge-m3 (primary) with multilingual-e5-large. The real runs happen on the T4 (T19); CI must stay CPU-only with no model downloads.
- **Decision** (`src/indichallu/retrieval/embed.py`, `configs/retrieval/embedders.yaml`):
  - **Config per embedder:** model id, **full pinned revision**, dimension, query/passage prefixes **taken from each model card**, normalisation, max sequence length.
    - mE5 needs `"query: "` / `"passage: "`; bge-m3 needs none.
    - bge-m3 is capped at 2,048 tokens (supports 8,192); mE5's model maximum is 512, so **long passages are truncated for mE5**. This is a known limitation of the comparison.
  - **`Embedder`** adds the prefix, NFC-normalises the text (models see the source script, not the IndicNLP matching form), calls a pluggable encoder, and checks the shape, finiteness and dtype (float32). It L2-normalises in one place for every encoder, so inner product = cosine.
  - **Disk cache:** keyed by SHA-256 over the config, the kind (query/passage) and the exact length-prefixed inputs. Any config or text change re-embeds. Writes are atomic. **A cached array must pass the same checks as fresh output** (readable, shape, float32, finite, unit length when normalising); otherwise it counts as a miss and is recomputed, never raised or returned (Codex review on PR #19).
  - **Tests:** a deterministic fake encoder in CI; a `slow` test with the real `multilingual-e5-small` (pinned, MIT), run locally: a Hindi query ranks its relevant passage first.
- **Consequences:** Passage chunking for mE5's 512-token limit is not done in M0. If mE5's numbers suffer from truncation, that is reported, not hidden.

## D-021 · Passage index and top-k retrieval (2026-11-20)

- **Context:** Deck block diagram "Vector Index" and "Top-k Passages"; CLAUDE.md §3 rows 3–4: retrieval scores are logged and carried into every record. The corpus is a few hundred passages per language.
- **Decision** (`src/indichallu/retrieval/index.py`, `retrieve.py`):
  - **Exact FAISS `IndexFlatIP`** over L2-normalised embeddings, so inner product = cosine. No approximate search is needed at this size.
  - **Deterministic results:** hits are sorted by (score desc, corpus position). To keep FAISS's unspecified choice among tied candidates at its cut-off out of the result, it is asked for extra candidates (`max(2k, k+10)`). If a tie still reaches that cut-off, the query is rescored exactly from the stored vectors. A test with 38 identical passages confirms both paths.
  - **Saved index** (saves are serialised by an exclusive OS-level lock on `.save.lock` (`flock` / `msvcrt.locking`), which the OS releases when a writer dies, so there are no stale locks to break; lock-free loads retry if a save removes the version they were about to read; Codex reviews on PR #20): a directory of versioned subdirectories `v-*/` (`index.faiss`, git-ignored; `ids.json`; `meta.json`) plus a `CURRENT` file naming the active one. Saving writes a complete new version, then switches `CURRENT` with **one atomic file replace**, so a crash leaves the previous index loadable and readers never see a missing or half-written index. The previous version is kept for in-flight readers. The metadata records the embedder name, model id, revision and a passages fingerprint (SHA-256 over length-prefixed id/text pairs). `load()` checks the pointer, file integrity, size/dim consistency and any `expect`-ed metadata. (Codex review on PR #20: the first version deleted the old index before installing the new one.)
  - **`Retriever`** embeds questions, searches, and returns the schema's own `RetrievedPassage` objects (passage id, text, score, rank 1..k, is_gold). `gold_rank()` gives the gold passage's rank or None. It accepts only a consistent triple (Codex review on PR #20):
    - the embedder must **normalise** (inner product = cosine only for unit vectors);
    - the index records the **full embedder config** (model, revision, prefixes, max length, normalisation: everything that changes the vectors), and it must match exactly;
    - the passage texts must reproduce the stored **passages fingerprint**, so the same ids with changed text are rejected and evidence attribution can't point at text the vectors weren't built from. A **read-only snapshot** of those texts is kept, so later edits to the caller's mapping change nothing.
- **Consequences:** Retrieval metrics (T16) and the analysis of retrieval vs. generation failures read `is_gold` and `rank` straight from records. An index can't silently be paired with the wrong embedder.

## D-022 · Evaluation metrics (2026-11-20)

- **Context:** Deck slide 21; CLAUDE.md §3 rows 13–16. Every metric is reported per language and pooled, and the positive class (hallucinated) is the minority.
- **Decision** (`src/indichallu/eval/`):
  - **Retrieval** (`retrieval.py`): Recall@k, nDCG@k (binary relevance, log2 discount) and MRR, with relevance = `is_gold`. IndicQA has exactly one gold passage per question. Queries with no relevant passage are excluded and counted. **A retrieved list shorter than k raises**, unless the corpus itself is smaller, because it would silently deflate Recall@k.
  - **Detection** (`detection.py`): precision, recall and F1 of the *hallucinated* class, balanced accuracy, and AUROC on a continuous score. F1 = 2TP/(2TP+FP+FN), checked against scikit-learn.
    - Response level: gold `labels.response`; predicted label = any non-SUPPORTED claim; score = max claim score (`1 − entail`, else 1/0 from the verdict).
    - **Undefined metrics are `None`, never a made-up 0 or 1**: AUROC with one class, precision with no predictions, and so on.
  - **Spans** (`spans.py`, on original offsets): predicted spans are non-SUPPORTED claims (CONTRADICTED counts).
    - span-level F1 over hallucinated **characters**;
    - **token IoU** over hallucinated tokens from `text.sentseg.tokens`; a token counts if any of its characters does;
    - **exact-span** P/R/F1;
    - all micro-averaged;
    - **per type:** gold spans of a type vs claims predicted with that type, plus `ALL`.
  - **Fairness** (`fairness.py`): `by_language(records, metric_fn)` gives per-language, pooled, macro (mean over languages where defined, with `macro_n`) and worst-language for every rate metric. Counts are not averaged. It works with one language (M0).
- **Consequences:** Results tables are generated from these functions only, never computed ad hoc. Claim-level detection beyond spans (e.g. per-claim AUROC) can be added in M1 without changing these definitions.

## D-023 · Generation: backends, Hindi prompt, cache (2026-11-20)

- **Context:** Deck slide 15 / CLAUDE.md §3 rows 5–6: the prompt is query + retrieved context in the source language; one LLM under fixed decoding; outputs cached and never recomputed.
- **Decision** (`src/indichallu/generation/`, `configs/generation/m0.yaml`):
  - **Generator** `qwen3:4b-instruct-2507-q4_K_M` via Ollama, pinned by its **Ollama digest** (`0edcdef3…`) plus the HF source `Qwen/Qwen3-4B-Instruct-2507@cdbee75f…` (Apache-2.0, ungated).
  - **Correction (found while testing):** the Ollama tag `qwen3:4b` first chosen in D-003 is **Qwen3-4B-Thinking-2507**: its model layer is identical to `qwen3:4b-thinking-2507-q4_K_M`, and Ollama reports `finetune: Thinking`. It always writes (English) reasoning as its answer, even with `think: false` or a `/no_think` system message, so the answers were unusable. The `hf_source` first recorded (`Qwen/Qwen3-4B`) was also wrong. Switched to the non-thinking Instruct-2507 build of the same size and licence, which answers directly in Hindi.
  - **Fixed decoding:** temperature 0, top_p 1, seed 0, max 256 new tokens, `num_ctx` 16384 (raised from 8192 on 2026-11-21: Ollama rejected a real 3-passage Hindi prompt of 10,736 characters as 9,913 tokens; Qwen's tokenizer spends about one token per Devanagari character, so the earlier ~4k estimate was wrong. `num_ctx` only bounds the context, so answers to prompts that fit are unchanged. On the laptop CPU, Ollama measured 17.5 prompt tokens/s and 1.7 generated tokens/s, so one answer takes 10+ minutes; the per-request timeout is a config value, `request_timeout_s: 1800`, outside the cache identity), **thinking off** (`think: false`, plus a defensive strip of any `<think>` block).
  - **Context:** the top 3 retrieved passages. A record's `retrieved` holds **exactly these prompt passages** (scores, ranks, is_gold kept), so detection and annotation never credit evidence the model was not shown; the full top-k ranking goes to `retrieval.jsonl` in the same run for retrieval metrics (Codex review on #22).
  - **Backends:** native Ollama `/api/chat` (it supports `think: false`; sends UTF-8 JSON), OpenAI-compatible (for vLLM on the T4), and a mock. The 4-bit HF backend (and logits for B4) comes in M1.
  - **Hindi prompt** (`generation/prompts/hi.txt`): answer only from the passages, in Hindi, in one or two sentences; otherwise reply with the exact sentence "दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।". Passages are numbered `[1]..[k]` in rank order. Placeholders are filled in **one regex pass over the template**: chained `str.replace` would rewrite a `{question}` occurring inside passage text (caught by a test). **Reviewed and approved by the maintainer, a native Hindi speaker, on 2026-11-20 (T22).**
  - **Cache:** append-only JSONL keyed by SHA-256 over (backend, model, digest/revision, decoding, prompt), fsync'd per entry. A torn last line is ignored. Runs resume where they stopped. Each Ollama entry records the digest the backend **verified** before generating it; an entry without a matching verified digest is regenerated, never replayed (Codex review on #23).
- **Hardware finding:** Ollama does **not** detect the laptop's GTX 1650 Ti ("inference compute … cpu", total VRAM 0 B), so `qwen3:4b` runs 100% on the CPU at about 6.5 tokens/s; a 3-passage Hindi prompt takes several minutes. M0 therefore generates a **seeded 60-question test sample** on the CPU (user's choice). The full set runs on the T4 in M1.

## D-024 · M0 detector: decompose → align → aggregate, and baseline B1 (2026-11-20)

- **Context:** Deck slides 16–17; CLAUDE.md §3 rows 7–9 and 19; baseline B1 (§4.2). The detector only asks whether the *retrieved* evidence supports a claim.
- **Decision** (`src/indichallu/detection/`, `configs/detection/m0.yaml`):
  - **Decompose** (rule-based, Hindi):
    - sentences of the original answer, split at coordinating conjunctions (और, तथा, एवं, लेकिन, परंतु/परन्तु, किंतु/किन्तु, जबकि) and `;`, only where **both sides keep ≥ 3 tokens** ("राम और श्याम" stays whole);
    - trimmed of whitespace and final punctuation, and of a leading demonstrative (यह/वह/ये/वे) when more than 3 tokens remain.

    Claims are spans of the original answer. Other languages fall back to sentences until they get rules. An LLM-based decomposer is an M1 option.
  - **Align:** each claim against **every** retrieved passage with `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7@b5113eb3…` (MIT). The label order is read from the model config.
    - Passages longer than 512 tokens would be truncated, so each passage is scored in **windows of up to 3 consecutive sentences, starting every 2 sentences** (stride 2; the last window always reaches the final sentence, and every pair of adjacent sentences shares a window). The passage gets its **most entailing** window (D-027 replaced the original "most decisive window" rule). Stride 2 roughly halves NLI calls versus stride 1.
    - **Token budget:** a window that still exceeds 512 tokens together with the claim (very long sentences) is split into token chunks that fit `512 − claim tokens − special tokens`, overlapping by up to 32 tokens (at most a quarter of the budget, so any positive budget is honoured); the most entailing chunk wins (D-027). No evidence is silently truncated; only a claim that alone fills 512 tokens would be, with a warning (Codex review on #23).
    - Identical (window, claim) pairs are scored once per run (in-memory cache).
    - Premise and hypothesis both go through NFC → IndicNLP → ASCII digits.
    - The full claim × passage matrix is stored on every claim.
  - **Aggregate:** SUPPORTED if max entailment ≥ τₑ (evidence = that passage); else CONTRADICTED if max contradiction ≥ τ꜀; else UNSUPPORTED (closest passage kept for reference). The starting τₑ = τ꜀ = 0.5 come from config.
  - **Predicted error type** (M0 heuristic, until the typed verifiers in M1):
    - a year (1000–2099), a Hindi month or an era word → TEMPORAL;
    - other digits → NUMERICAL;
    - otherwise none (ENTITY/LOCATION need NER).
  - **Baseline B1:** the same NLI model and thresholds with **sentence-level claims** (no decomposition), isolating what decomposition adds.
  - **Threshold tuning (T34):** grid 0.05–0.95 for both thresholds, **refusing any non-val record**. Objective: span-level character F1, ties broken by response-level F1. Verdicts are re-decided from the stored matrix with no new NLI calls.
- **Slide-17 regression (T27):**
  - The CI version uses a deterministic lexical stand-in.
  - **With the real mDeBERTa model the worked example passes:** claim 1 SUPPORTED (entail 0.79); claim 2 UNSUPPORTED (neutral 0.9996), type NUMERICAL, offsets on the age clause.
- **Consequences:** M0 uses no IndicNER, so per-type results cover NUMERICAL and TEMPORAL only. The tuned thresholds and test results are recorded from the pilot run (T34/T35).

## D-025 · M0 pilot set and evaluation protocol (2026-11-20)

- **Context:** M0 needs a labelled Hindi set to compare our detector with baseline B1 (CLAUDE.md §7 M0: "small typed-injection set for Hindi (auto-labelled) → pilot evaluation of B1 vs ours"). Natural generations are too slow on this laptop (D-023), and a human gold set is M2 work.
- **Decision** (`src/indichallu/data/synth/`, `scripts/run_pilot_eval.py`):
  - **Faithful answer:** the gold-passage sentence containing the verified answer span (D-017), verbatim. **Hallucinated answer:** the same sentence with one injected error and its exact span and type:
    - TEMPORAL: a year shifted by 1–30, or a Hindi month swapped;
    - NUMERICAL: a non-year integer changed, written in the same digit script.

    Numbers with separators are not injected. Each question gives one faithful and one hallucinated record (balanced), with the injected type alternating where both apply.
  - **Evidence:** the question's retrieved top 3 (the generator's context size). Questions whose gold passage isn't in it are skipped and counted, because the labels must be true *relative to the retrieved evidence*.
  - Only val and test questions are used, with the passage-level split (D-018). Our detector's and B1's thresholds are each **tuned on val only** (D-024), then applied once to test.
  - **Retrieval metrics** are on *all* Hindi test questions (not just the pilot ones), top 10 over the whole 261-passage corpus.
  - **Embedder:** `intfloat/multilingual-e5-small` as a **labelled stand-in**, since bge-m3 and mE5-large downloads were not approved (D-020; RESOURCES).
  - **Output:** a run folder plus `results/m0/pilot.json` (committed), the only source of the README's M0 table (`scripts/make_tables.py --check` is tested in CI).
- **Known bias (stated with every number):** faithful answers are verbatim passage sentences (easy to entail); errors are single-token edits; only NUMERICAL/TEMPORAL (ENTITY/LOCATION need IndicNER, M1). These numbers show that the pipeline works end to end and how decomposition compares with sentence-level NLI on controlled errors. **They are not a measure of real-world hallucination detection;** that needs the human gold set (M2).

## D-026 · NLI on a GPU when available; free Kaggle/Colab notebook for the pilot (2026-11-21)

- **Context:** The first full pilot run (`run_pilot_eval.py`, commit aa624d6) was still in its NLI step after more than 4 hours on the laptop CPU (Intel i5-10300H, 4 cores; the GTX 1650 Ti is not visible inside Docker, see D-023). Profiling showed:
  - the workload is about 20 NLI pairs per pilot record, roughly 12k pairs for ours + B1;
  - text processing is cheap (about 0.3 s per record once a passage's windows are cached), except that `normalize()` re-parsed `configs/languages.yaml` twice per call;
  - the mDeBERTa forward pass dominates: 1.7 pairs/s at 29 tokens and 0.1 pairs/s at 389 tokens, measured while the pilot run shared the CPU (so pessimistic, but the order of magnitude stands).
- **Decision:**
  - `HFNLIModel` runs on CUDA when a GPU is available (`device: null`/`auto`); `configs/detection/*.yaml` can force `nli.device: cpu`. Probabilities are computed in float32 and copied back to the CPU.
  - `notebooks/m0_pilot_gpu.ipynb` runs the **same command and arguments** as the local run on a free Kaggle or Colab T4 (CLAUDE.md §2 compute budget): fresh clone of a branch, repo-pinned dependencies (the platform's CUDA torch is kept), IndicQA download with verified hashes, `--require-clean`, and one zip of `results/m0/pilot.json` + the run folder to copy into the repo.
  - The languages config is parsed once per process for the language check.
- **Consequences:**
  - Results are comparable across devices up to floating-point rounding; thresholds are tuned on a 0.05 grid, so rounding cannot move them except at an exact tie. The device and GPU are recorded in each run's `meta.json` (`environment.gpus`, `environment.cuda`).
  - The notebook may run on a newer Python than the Docker image's 3.11 (`--ignore-requires-python`); the run records the Python and package versions it used.
  - M1 (aligner fine-tuning, baselines B2–B5) needs the GPU anyway; this is the first step.
  - T44 generalises the notebook: `notebooks/gpu_runner.ipynb` runs any list of repo commands and returns one zip built by `scripts/package_results.py`; the M0 notebook stays as the pilot's exact recipe.

## D-027 · A passage's score is its most entailing window, not its most decisive one (2026-11-21)

- **Context:** The first complete pilot run (Kaggle T4, commit a8d0594, run `20261121-094608-m0-pilot-03dcc971`) gave test response F1 0.549 (ours) / 0.506 (B1), below the 0.667 of flagging every answer on this half-hallucinated set. Inspecting its **test** outputs: 30 of 88 faithful answers had a claim with entailment < 0.05, and **all 30 answers occur word for word in the retrieved evidence**, gold passage at rank 1 (e.g. the ISRO launch sentence: CONTRADICTED, contradiction 0.987). The cause was the D-024 window rule: a passage took the window with the highest max(entail, contradict), so a confident contradiction from a window about other dates beat the window that states the claim. That breaks the contract in CLAUDE.md §1 and D-024's own "SUPPORTED if max entailment ≥ τₑ".
- **Decision:** For the windows of a passage and for the token chunks of a long window, keep the probability row of the **most entailing** piece (first one on ties). SUPPORTED therefore uses the true maximum entailment over all evidence; CONTRADICTED now means the passage's best-matching window contradicts the claim. Aggregation across passages is unchanged.
- **Disclosure:** The flaw was found by reading test-set outputs. The fix follows from the contract, not from test performance: no threshold, grid or parameter was changed, thresholds are still tuned on val only, and the first run's numbers stay in PROGRESS.md (2026-11-21) as the record of the bug.
- **Consequences:** The pilot is re-run on the GPU notebook; only the re-run's numbers go into the README. Contradiction evidence from windows that do not best match the claim is no longer used; the typed verifiers (C2) are the planned way to catch number and date swaps that NLI entails anyway.

## D-028 · M1 evaluation protocol (2026-11-24, before any M1 number exists)

- **Context:** The M0 pilot tuned thresholds on character-level span F1 (D-024). With claim-length predictions against number-length gold spans that objective drove both detectors' thresholds to the bottom of the grid (PROGRESS 2026-11-21), and the T36 spot-check showed the consequence on real output: an entailment of 0.12 counted as SUPPORTED. The M0 test records were also inspected while diagnosing D-027. Approved by Yousuf (PLAN Q16) before any M1 evaluation.
- **Decision** (`configs/eval/m1.yaml`, `src/indichallu/eval/protocol.py`):
  - **Development on val only.** Test stays untouched until the final M3 run; M1 scripts load the protocol and `check_split` refuses test.
  - **Threshold objective: macro-F1 over languages of response-level F1** (`macro_response_f1` in `detection/tune.py`); ties go to pooled response F1, then span F1, then the higher entailment threshold. Same grid as D-024.
  - **Span metrics** (character F1, token IoU, exact match, per type) are reported for every system but never optimised. **AUROC** is reported next to every F1.
  - **Predicted spans:** a typed verifier's mismatch gives a token-level span; otherwise the span is the whole claim (T48, D-030).
  - **Every table:** per language and pooled, macro and worst-language, plus the flag-everything reference.
  - **Refusals are their own class** (`refusals: separate`): a refusal is correct if the gold passage was not shown, incorrect otherwise; refusals are excluded from claim-level metrics and reported separately (implemented in T45).
- **Consequences:** The M0 pilot keeps its own protocol (`configs/eval/m0.yaml`, span F1, test allowed) so `results/m0/pilot.json` stays reproducible; `run_pilot_eval.py` records the protocol it followed. Changing the M1 protocol after M1 results exist needs a new decision entry that says what was seen first.

## D-029 · Refusals are detected and scored as their own class (2026-11-24)

- **Context:** In the T36 spot-check, 5 of 10 Qwen3-4B answers were refusals ("दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।" and variants), and the detector scored each as a claim the passages entail (~1.0). D-028 makes refusals their own class.
- **Decision:**
  - **Detection** (`detection/refusal.py`, `configs/refusals.yaml`): per-language patterns match refusal *sentences* of the original answer. Hindi needs an explicit reference to the passages shown (दिए गए / इन / उपरोक्त … अनुच्छेद…) plus a negated answer/information/mention, or a "therefore no answer" sentence; "अनुच्छेद" alone also means a constitution's article and is not enough. Languages without patterns never detect refusals (patterns are added with each language's prompt, T52).
  - **Detector** (`refusals: separate`, from the protocol): refusal sentences are not claims. An answer made only of them is a refusal (`Record.refusal = True`, no claims, no NLI calls); in a partly refusing answer they are dropped and the rest is scored (`refusal = False`). The M0 mode (`claims`) is unchanged (`refusal = None`).
  - **Correct refusal** = the answer was not available to the generator: the gold passage was not shown, **or** the question has no answer in it (`Record.answerable = False`, from IndicQA). This refines D-028's wording, which named only the first case. `answerable = None` (unknown) counts as available.
  - **Metrics** (`eval/refusals.py`): refusal rate, precision (refusals that were right) and recall (unavailable answers that were refused). `response_level_metrics` raises if a refusal is passed in; callers filter with `answered()`. Gold labels gain `refusal` (no spans).
- **Evidence for the Hindi patterns:** all 5 refusals in the T36 run detected and its 5 answers not; 0 of the 176 M0 pilot test answers and 0 of the 6,294 sentences of the Hindi IndicQA corpus match.
- **Consequences:** `run_pipeline.py` takes `--protocol` (default `m1`) and reports refusals; the spot-check sheet says REFUSAL (correct / incorrect). The demo still uses the M0 mode until it is updated.

## D-030 · Typed verifiers: numeric (T46), temporal (T47), fusion with NLI (T48) (2026-11-30)

- **Context:** The M0 pilot showed off-the-shelf NLI entails most answers whose number or date was changed (PROGRESS 2026-11-21). Contribution C2: verifiers that compare *values*.
- **Decision, numeric part** (`detection/typed/numeric.py`):
  - Values, not strings: Indic digits in any script (via `to_ascii_digits`, offsets 1:1), Western and Indian grouping, decimals, digits followed by scale words (3 लाख, 1.5 करोड़), and Hindi number words in the Indian system (दो लाख पचास हज़ार तीन सौ बारह). Every mention keeps its original offsets, so a mismatch is a token-level span (D-028).
  - **Number words come from Unicode CLDR**, not from memory: release-49 `common/rbnf/hi.xml` (`%spellout-cardinal`: words for 0–99, scales सौ … खरब), turned into `configs/numbers/hi.yaml` by `scripts/build_number_lexicon.py`, which records the URL, SHA-256 and licence (Unicode-DFS-2016). Other languages read digits only until their lexicon is built the same way.
  - **Spelling variants** are compared after a fold applied to lexicon and text alike: nukta removed, chandrabindu → anusvara, nasal consonant + virama → anusvara (so CLDR's पाँच / हज़ार / पन्द्रह match पांच / हजार / पंद्रह).
  - A bare **एक** is not a number (usually the article "a"); एक लाख is. Adjacent unit words (दो तीन) are separate numbers, not 23.
  - `check_numbers(claim, evidence)` reports claim numbers whose value appears in none of the evidence texts.
- **Val diagnostic** (`scripts/diagnose_typed.py`, run `20261130-182712-diagnose-typed-3bceefc8`, commit 920d7b5, val only per D-028, the pilot set built from val questions alone so test cannot change it): the verifier alone flags 26/36 injected NUMERICAL and 38/46 injected TEMPORAL errors, every flag on the gold span, and 0/82 faithful answers. The misses: 6 TEMPORAL errors are month-name swaps (T47); 12 changed values happen to occur elsewhere in the three passages (small numbers, other years). Mixed digit/word amounts compose (3 लाख 50 हज़ार = 350000); signs, CLDR decimal words (तीन दशमलव पाँच = 3.5) and explicit zero coefficients are kept.
- **Consequences for T48:** matching a value anywhere in all evidence is too lenient; the fusion should compare against the evidence window that best matches the claim. Ordinals (पहला, 20वीं as an ordinal), approximate amounts (लगभग), fractions (डेढ़, ढाई) and units (km vs m) are not handled yet.
- **Decision, temporal part** (`detection/typed/temporal.py`, T47):
  - Dates are read as **fields**, each with original offsets: day, month, year, era (bce/ce, only when written), century and weekday. Formats: "10 मई, 1857", "24 जनवरी सन 1950", month-first "अगस्त 15, 1947" / "আগস্ট ১৫, ১৯৪৭", year-first "১৯৪৭ আগস্ট" / "1947 ഒക്ടോബർ 26", day-first "15/08/1947" (the Indian convention) and ISO "1947-08-15". Hindi number words count (उन्नीस सौ सैंतालीस ईस्वी = 1947 CE). A century is an ordinal before सदी/शताब्दी, in digits (17वीं, १७ वीं) or words (अठारहवीं, पहली).
  - **Names come from Unicode CLDR release-49**: `common/main/<lang>.xml` for all nine languages (wide month and weekday names, era names and abbreviations; abbreviated and narrow forms are skipped as ambiguous, e.g. अग॰, बुध, गुरु) and the Hindi ordinals from `common/rbnf/hi.xml` (`%spellout-ordinal-*`, `%digits-ordinal-*`). `scripts/build_date_lexicon.py` writes `configs/dates/<lang>.yaml` with each source's URL, SHA-256 and the SPDX licence read from the file itself (`common/main`: Unicode-3.0; `common/rbnf`: Unicode-DFS-2016).
  - **Hand-maintained forms** that CLDR lacks, each seen in the Hindi IndicQA passages, are in `configs/dates/manual.yaml`: eras ई.पू., ई. पूर्व, ई.; year markers सन्/सन; century words सदी/शताब्दी. Era forms match with optional ".", "॰", "-" and spaces between their parts (so ई.पू. also matches ई॰पू॰).
  - **Matching:** month and weekday names after `fold()`, which now also drops ZWNJ/ZWJ (Malayalam CLDR writes the October name with a ZWNJ; running text often has none). Hindi month names match whole words only (else जून would match जूनियर); in the other languages a name of four or more characters may carry a case suffix (Marathi जानेवारीत), which must start a new syllable: not with a vowel sign, virama, nukta or anusvara, so मार्चिंग (marching) is not मार्च + suffix (Codex on #37). Ordinal suffixes ignore nasalisation (CLDR has वी and वीँ; the corpus has बीसवी and अठारहवीं).
  - `check_dates(claim, evidence)`: a claim date is supported when one evidence date agrees on every field the claim states. A year supports the century that contains it, not the reverse; an unwritten evidence era counts as CE, and a claim without an era is compatible with either. Otherwise the mismatch span covers only the fields that disagree with the closest evidence date (most agreeing fields, ties keep the first), so a swapped month flags the month. A weekday separated from a dated day only by spaces, brackets, a comma or a dash is a field of that date ("सोमवार, 10 मई 2020", "10 मई 2020 मंगलवार"), so the two must agree with the same evidence date: evidence with सोमवार elsewhere and "10 मई 2020 मंगलवार था" does not support the claim (Codex on #37). The weekday is never computed from the calendar; like every field, it must be in the evidence.
  - **A number is a year only with an explicit date cue** (Codex on #37, after five review rounds): next to a month name, after a year marker (सन्), before an era (300 ई.पू.), or a plain four-digit number 1000–2099 alone in brackets, the Wikipedia convention ((1857), (1067-1070)). A bare "1857 में" is *not* a year for this verifier. The first designs accepted postpositions after the number as cues (में, तक, को, का, से, और, with exceptions for comparatives, genitives and coordination), but every one of them also follows counts (1500 में खरीदा, 1500 तक पहुंची, 1500 को गिरफ्तार किया, 1500 की आबादी, 1500 से अधिक लोग), so each rule made a changed count a TEMPORAL mismatch. Bare numbers are left to the numeric verifier, which compares their value either way: detection is unchanged, only the error type of a bare year becomes NUMERICAL.
  - **One date, one mention:** a year directly before a month name joins it (১৯৪৭ আগস্ট); 1–31 right after a month name is the day (unless an era follows), and a year after it joins the same date; a weekday next to a dated day joins it. So fields stated together must be supported together.
  - **Centuries in both eras:** with no year 0, BCE centuries also run in blocks of 100 counted back (the 3rd century BCE is 300–201 BCE), so one formula serves both eras; the era is compared separately (a Codex suggestion to the contrary was checked and answered with tests).
- **Val diagnostic, numeric + temporal** (run `20261202-083215-diagnose-typed-3bceefc8`, commit 0a88560, same val-only build): numeric or temporal flags 44/46 injected TEMPORAL and 28/36 injected NUMERICAL errors, every flag on the gold span, and none of the 82 faithful answers. TEMPORAL alone flags 18/46: bare years such as "1953 में" are now the numeric verifier's (it flags 38/46 TEMPORAL injections on its own), as the explicit-cue rule intends. The output lists every miss by record id.
- **What the misses show:**
  - The M0 injector's TEMPORAL label is both too narrow and too broad. TEMPORAL flags 11 NUMERICAL-labelled injections, which on inspection are changed days of the month, years with an era (६७५ ई.) and centuries (12 वीं शताब्दी); and some TEMPORAL-labelled injections are four-digit amounts or counts (२००८ करोड़ रु.). The injector calls any plain four-digit number 1000–2099 a year, which the explicit-cue rule above deliberately does not. The M1 synthetic data (Phase B) should type an injection by its context, and T48 types a mismatch by the verifier that found it.
  - The 2 TEMPORAL injections that neither verifier flags: a year that also occurs elsewhere in the evidence (T48's best-matching window) and a range, "(1067-1067)" vs "(1067-1070)" (ranges are not compared as a pair yet).
- **Not handled yet:** abbreviated month names (जन॰; none in the Hindi corpus), an era written before the year (கி.மு. 300), decades (1990 का दशक), ranges as pairs, Indian calendars (विक्रम संवत, शक; none in the Hindi corpus), year-marker and century words outside Hindi, and a per-language list of case suffixes after month names (all to add with native speakers in Phase B).
- **Decision, fusion with NLI** (T48, 2026-12-02; `detection/typed/fuse.py`, `configs/detection/m1.yaml`):
  - **Evidence for the typed checks** = the claim's best-matching window: the most entailing window of the most entailing passage, i.e. the text NLI would cite as the claim's support (`Aligner.score_with_windows` returns its original text; ties go to the first, as everywhere else). When that window is too long for the NLI model and is split into token chunks, the evidence is the most entailing chunk as the model saw it (normalised text), so a value in a part NLI never scored cannot rescue the claim (`HFNLIModel.predict_with_pieces`; Codex on #38). `typed.scope` can widen it to that whole passage or to all retrieved passages, for an ablation; the default is `window` because checking against all evidence let 12 changed values through in the T46 diagnostic.
  - **Rule:** a typed mismatch overrides NLI entailment, SUPPORTED → UNSUPPORTED. It does not change CONTRADICTED (NLI already rejects the claim). Typed matches change nothing: a claim with a matching number can still be wrong elsewhere.
  - **Spans and types:** a claim with typed mismatches predicts those token-level spans (`Claim.typed_spans`, answer offsets, inside the claim) instead of the whole claim, each typed by the verifier that found it (TEMPORAL for a date field, NUMERICAL for a number); the claim's `type` is that of its first mismatch. A number inside a date mention of the claim is left to the temporal verifier (else "20वीं सदी" against "1947 में" would be a numeric mismatch although the year supports the century). Claims without a typed mismatch keep the whole-claim span and `guess_type`.
  - **Scores:** a typed mismatch is a hard decision, so the claim's hallucination score for AUROC is 1.0. Typed results do not depend on the NLI thresholds: they are computed once in `detect` and carried through `redecide`, so threshold tuning on val keeps them.
  - **Configs:** `m1.yaml` = `m0.yaml` + `typed: {verifiers: [numeric, temporal], scope: window}` (changed to `scope: all` by D-033); NLI and starting thresholds are identical, so "ours" vs "ours + C2" differ only in the fusion. `m0.yaml` is unchanged and M0 results stay reproducible.
  - **Measured** (T50, run `20261202-122851-m1-val-e13e3e5d`, val, 5-fold CV per D-032): response F1 0.676 → 0.814, AUROC 0.629 → 0.775, span F1 0.031 → 0.402 (ours → ours + C2). All of ours + C2's false alarms on faithful answers are typed mismatches against the window (see PROGRESS 2026-12-02), so the scope is the next thing to test.

## D-031 · Baseline B4: the generator's token uncertainty, max token entropy and CCP (2026-12-15, T59, before any B4 number)

- **Context.** CLAUDE.md §4.2 asks for an uncertainty baseline: LM-Polygraph's token entropy and Claim-Conditioned Probability (CCP; Fadeeva et al. 2024, arXiv 2403.04696) from the generator's own logits. M0 generated with Ollama (D-003, D-023), which does not expose the distribution at every token; this entry was reserved when that became clear.
- **Implementation, not the package.** `lm-polygraph` 0.7.0 (PyPI, MIT) needs about 35 dependencies (spacy, fschat, flask, openai, hydra, comet, ...), several of which would clash with the pinned environment. The two estimators B4 uses are short. `detection/baselines/uncertainty.py` re-implements them from the source at commit `1b24f22d0cd4`: `MaxTokenEntropyClaim`, `ClaimConditionedProbabilityClaim` with `nli_context="fact_pref"`, `_combine_nli` and `n_alternatives = 10`. The tests check CCP against a hand computation.
- **Generator.** The M0 generator's original weights, `Qwen/Qwen3-4B-Instruct-2507` at the revision M0 pins (Apache-2.0, not gated, 8.04 GB), loaded with HF transformers in float16 without quantisation (`configs/generation/m0_hf.yaml`). Ollama's Q4_K_M build of the same weights wrote the M0 answers, so B4's distribution is close to, but not identical with, the one that generated them. B4 stops on non-finite logits, so a float16 overflow cannot pass silently. The T56 generators can be scored the same way later with their own configs.
- **Teacher forcing.** One forward pass over the chat prompt (the record's language template, its passages as in `generate_answers.py`) plus the answer gives the distribution at every answer token. This is the only way to score the val pilot, whose answers are passage sentences with injected errors that no model wrote. For a generator's own greedy answers it equals the generation's distribution. The answer is tokenised on its own with offsets, so every token maps to answer characters.
- **Scores per claim.** Claims are our decomposition's claims, so B4 differs from *ours* only in how a claim is scored.
  - *Max token entropy*: the largest next-token entropy over the claim's tokens, divided by the log of the number of logits (its maximum) so it lies in [0, 1] (AUROC unchanged). Padding rows of the output layer are never offered as alternatives.
  - *CCP*: for each claim token, its top 9 alternatives replace it after the claim prefix. NLI in both directions classifies each one (combined as in LM-Polygraph). The token's CCP is P(entailing, the original included) / P(entailing + contradicting), and the claim's uncertainty is 1 − Π CCP. The NLI model is the detection config's multilingual one (mDeBERTa XNLI), not LM-Polygraph's English `deberta-large-mnli`.
- **No stop-word list.** LM-Polygraph gives English stop-words a CCP of 1. There is no Indic list and the project avoids one (D-038). Instead a token is skipped (CCP 1) when its text has no letter or digit, or when it is part of a character split into byte-level tokens (it decodes to U+FFFD). Such alternatives are left out of both sums. An alternative that is the same word with different spacing counts as entailing without NLI.
- **Measured before any result: Qwen3 tokenises Indic text almost per character.** A 45-character Hindi answer became 40 tokens: 13 were byte-level halves of characters, "8,000" was five tokens, and vowel signs are not letters to `str.isalnum`. CCP's alternatives are therefore mostly single characters, and its comparisons are meaningful mainly at digits and consonants. Every run records the share of claim tokens skipped (CCP 1 by default), and B4's numbers are reported with it. This is a limitation of token-level CCP on a byte-level tokenizer for Indic scripts, and the paper reports it with B4's numbers. A word-level variant (multi-token alternatives) would need beam search per word and is not attempted.
- **Decision rule.** One threshold per score, tuned on val under the protocol's objective, with the same grouped k-fold CV as ours and B1 (D-032). The grid is 19 quantiles of the claim scores, because entropy and CCP live on different scales; a tie goes to the higher threshold. Flagged claims become UNSUPPORTED, untyped predictions with no evidence attribution (as for B2); the response score is the highest claim score.
- **Cost.** One forward pass per record plus about 2 × 9 NLI pairs per comparable claim token (one 45-character claim: 268 unique pairs). The Hindi val pilot (164 records) is expected to take tens of minutes on the T4; the run records the counts and the peak GPU memory.
- **Consequences.** `run_val_eval.py --b4 b4_uncertainty` adds the systems `b4_max_token_entropy` and `b4_ccp` and writes `b4_scores.jsonl` (claim scores) and `b4_tokens.jsonl` (every token's entropy and alternatives) to the run folder. B4's numbers come from the first GPU run; none exists yet.

## D-032 · M1 val numbers: in-sample and grouped cross-validation (2026-12-02, before any M1 number exists)

- **Context:** D-028 tunes thresholds on val and keeps test untouched until M3, so every M1 number is a val number. Thresholds tuned and reported on the same records are optimistic, and D-028 does not say how to report around that. (D-031 was reserved for T59 and is written above.)
- **Decision** (`scripts/run_val_eval.py`, T50): every system is reported twice.
  - `in_sample`: thresholds tuned on all of val under the protocol objective and applied to all of val, for reference.
  - `cross_validated`: 5 folds, a record's fold = SHA-256 of its gold passage id mod 5 (stable across machines; records that share a passage stay together, so tuning never sees a held-out passage). Each fold is decided with thresholds tuned on the other four; metrics are computed over the pooled held-out decisions. **This is the number quoted** in the README, the report and the paper. Per-fold thresholds are recorded.
  - Systems: **ours + C2** (`m1.yaml`, T48); **ours** = the same NLI scores with the typed results removed and re-decided, which equals running `m0.yaml` because the two share every NLI setting (one NLI pass instead of two); **B1** = sentence claims, same NLI, no typed verifiers.
  - Response metrics and refusals follow D-028/D-029 (refusals scored separately, detection metrics on answered records); the flag-everything reference is reported per language and pooled.
- **Consequences:** M1 tables say "val (5-fold CV), synthetic". Test numbers come only from the final M3 run. The pilot set is built from val questions alone, as in the T46 diagnostic.

## D-033 · Typed-check scope chosen on val by a fixed rule (2026-12-02, before the ablation's numbers exist)

- **Context:** T50 (run `20261202-122851-m1-val-e13e3e5d`) showed that every false alarm of ours + C2 on a faithful answer is a typed mismatch against the best-matching window (`typed.scope: window`, D-030): 26 where the most entailing passage is not the gold one, 10 where the value sits in another window of the gold passage. Those numbers were seen before this decision; the ablation's were not.
- **Decision:** `scripts/ablate_typed_scope.py` re-runs only the typed verifiers on the T50 run's stored claims and NLI scores, with the evidence widened to the most entailing passage (`passage`) or to every retrieved passage (`all`); `window` keeps the stored results. Every scope is evaluated as in D-032 (in-sample and 5-fold grouped CV, protocol objective). **Rule:** the scope with the best cross-validated pooled response F1 becomes `m1.yaml`'s `typed.scope`; ties go to the narrower scope. Span F1, AUROC and the faithful answers flagged by a typed mismatch are reported for every scope but do not decide.
- **Consequences:** val only (D-028); test stays untouched. If the chosen scope is not `window`, `configs/detection/m1.yaml` changes and the demo's thresholds and examples are regenerated from a new run.
- **Outcome** (run `20261202-131830-typed-scope-083c5643`, commit a23e69f, from T50's stored records, val, 5-fold CV): `window` F1 0.814 (P 0.692, R 0.988), AUROC 0.775, span F1 0.402, 36 faithful answers flagged by a typed mismatch; `passage` F1 0.857 (P 0.757, R 0.988), AUROC 0.836, span F1 0.484, 26 faithful answers flagged by a typed mismatch; `all` F1 0.936 (P 0.986, R 0.890), AUROC 0.949, span F1 0.650, 0 faithful answers flagged by a typed mismatch. The rule picks **`all`**: `configs/detection/m1.yaml` now sets `typed.scope: all`. Checking values against every retrieved passage removes all typed false alarms on faithful answers and loses the injections whose changed value also occurs somewhere in the evidence (recall 0.988 → 0.890; the 12 such values T46 found). The scope was chosen on the same val records it is reported on, among three options, so the `all` numbers carry that selection on top of the CV of the thresholds.

## D-034 · Typed ENTITY / LOCATION verifier and injector (2026-12-02, T49, before any entity number)

- **Context:** C2 covers numbers and dates (D-030); the error taxonomy also has ENTITY and LOCATION (CLAUDE.md §3 row 11), and the M0 injector could not make them (T29 needed IndicNER).
- **Decision** (`detection/typed/entity.py`, `data/synth/inject.py`):
  - **Names in the claim come from a NER model**: `ai4bharat/IndicNER` (MIT, gated "auto", pinned in RESOURCES) behind a small `NERModel` interface (`HFNERModel`: token-classification pipeline, `simple` aggregation, character offsets). Labels map to the taxonomy: LOC → LOCATION, PER/ORG → ENTITY.
  - **The evidence is searched, not tagged**: a claim name is supported when some run of evidence tokens of about its length names the same thing, so a name the NER model misses in a long passage still counts.
  - **Transliteration-aware matching**: every Indic script is transliterated to Devanagari (IndicNLP), spelling variants are folded as for numbers and months, and names compare on their consonant skeleton (vowel signs, virama, anusvara, visarga dropped) with a 0.85 similarity floor, so मुंबई/मुम्बई, कलकत्ता/कोलकाता and Bengali কলকাতা/कोलकाता match. Names with a skeleton under 4 characters must be spelt the same with their vowels (राम is not रोम). Latin names compare case-insensitively; no romanisation yet.
  - **Fusion:** `entity` is a third typed verifier in `check_claim`, opt-in (`typed.verifiers`), with a `ner` section in the detection config; one NER call covers all claims of an answer. A name inside a date mention is the temporal verifier's. Mismatches become spans typed by the NER label.
  - **Injection:** `inject_entity` swaps a name for another name of the same label from a pool built over other passages (`entity_pool`, one per skeleton), excluding variants of the original and any name the evidence contains, so the answer is unsupported by construction.
- **Entity pilot and evaluation** (T49 part 2, fixed before any entity number): `build_pilot` takes an injector; `entity_injector` tags every candidate answer sentence of the split with IndicNER in one call, builds the replacement pool from those sentences' names (same split only), and swaps one name per sentence. Questions whose sentence has no name with a valid replacement are skipped. `configs/detection/m1_entity.yaml` = `m1.yaml` + the `entity` verifier + the pinned IndicNER revision; `scripts/run_val_eval.py --detection m1_entity --pilot entity` evaluates ours + C2 (all three typed verifiers), ours and B1 on it exactly as T50 (D-032), writing `results/m1/val_hi_entity.json`.
- **Names on word boundaries** (2026-12-05, after the first entity-pilot run, before any entity number is reported): IndicNER's `simple` aggregation returns sub-word pieces when a word's tokens get different tags (स and शील कोइरा for सुशील कोइराला). The first run (`20261204-181435-m1-val-c1251ef1`) flagged 110 of 136 faithful answers through the entity check because a piece never equals a whole evidence word. `to_spans` now widens every piece to the whole words it touches and merges pieces that overlap, or share a label with only whitespace between them (the longest piece's label wins). Re-checking that run's stored entity mismatches as whole words: 0 of the 110 faithful answers and 102 of the 124 flagged swaps remain mismatches (an estimate; the entity evaluation is re-run, now with B2 as well).
- **Outcome** (run `20261205-053221-m1-val-4693f585`, commit c23b3ac, val, 272 records, 136 swaps): ours + C2 with the entity check, 5-fold CV: response F1 0.974 (P 1.000, R 0.949), AUROC 0.989, span F1 0.950 (ENTITY 0.942, LOCATION 0.890), exact-span F1 0.906; 129 of 136 swaps caught and 0 faithful answers flagged (the word-boundary estimate above was 102 of 124 flagged swaps and 0 false alarms). Ours without typed checks: F1 0.678. **B2 zero-shot:** F1 0.775 (P 1.000, R 0.632), AUROC 0.992, span F1 0.677. On name swaps ours is ahead of B2 on both response and span metrics, unlike the number/date pilot. **Optimistic by construction:** the swapped-in names come from IndicNER's own tags on other val answers, so the tagger that checks a claim also chose its error, and faithful answers are copied gold sentences whose names are always in the evidence. Natural generations and the human gold set (M2) decide how much of this holds.
- **Consequences:** `m1.yaml`, the T50 pilot and its default injector are unchanged (a test checks the default pilot is identical). The entity evaluation runs on the Kaggle GPU (the notebook's second command); IndicNER needs the HF terms accepted once.

## D-035 · Baseline B2: LettuceDetect v2 zero-shot (2026-12-02, T57, before any B2 number)

- **Context:** CLAUDE.md §4.2 requires B2, the LettuceDetect v2 mmBERT token classifier, zero-shot. It is the closest published RAG span detector; it was trained on English, code and multilingual PsiloQA prose (Hindi among 14 languages), not on IndicQA.
- **Decision** (`detection/baselines/lettuce.py`, `configs/detection/b2_lettuce.yaml`):
  - Model `KRLabsOrg/lettucedect-v2-mmbert-base` at revision `e4b10592` (Apache-2.0, not gated), plain transformers, no extra package. Input as on the model card: the retrieved passages (joined) and the question form the first segment, separated by the tokenizer's separator; the answer is the second; only the first segment is truncated (`only_first`, 4096 tokens), so the answer is always scored whole.
  - **Zero-shot with its own decision rule**: a token is unsupported when P(unsupported) > 0.5 (argmax); consecutive unsupported tokens form a span, on original answer offsets. No threshold is tuned on our val records, so B2 is reported as `zero_shot`, not cross-validated; tuning a published detector's threshold on our data would be a different baseline.
  - Response score for AUROC: the highest P(unsupported) over the answer's tokens (a new optional `Record.response_score`; our systems keep deriving it from their claims). B2 emits binary spans, so its per-type span F1 is not defined beyond ALL.
  - `scripts/run_val_eval.py --b2 b2_lettuce` runs it on the same pilot records as ours and B1; the README table shows it with the label "zero-shot".
- **Consequences:** B2 is an out-of-domain reference, not a tuned competitor. If it beats ours on some metric, that is reported as found. Fine-tuning a LettuceDetect-style model on our synthetic data is a separate experiment (C3/T63).
- **Outcome** (run `20261204-180500-m1-val-63d3187a`, commit df1e9b5, val, 164 records): B2 zero-shot response F1 0.969 (P 1.000, R 0.939), AUROC 0.987, span F1 0.501; ours + C2 (5-fold CV) F1 0.936, AUROC 0.949, span F1 0.650. B2 is stronger at the response level, ours at locating the changed value. Reported as found; no setting of ours was changed after seeing B2.

## D-036 · Baseline B5: translate-test with IndicTrans2 (2026-12-06, T60, before any B5 number)

- **Context:** CLAUDE.md §4.2 requires B5: translate the input to English with IndicTrans2, run an English detector, and project its spans back onto the original answer. With B2 (a multilingual detector run directly on Hindi) it answers C6: is an Indic-native detector needed at all?
- **Translation** (`translation.py`, `scripts/it2_translate.py`):
  - `ai4bharat/indictrans2-indic-en-1B` at revision `ac3daf0e` (MIT, gated "auto"), beam search with 5 beams, at most 256 tokens, through `IndicTransToolkit` 1.1.1 (MIT) for its pre- and post-processing, as on the model card.
  - **A separate environment.** IndicTrans2's remote model code and IndicTransToolkit import modules that transformers 5 removed (checked 2026-12-06: `transformers.onnx` and `transformers.tokenization_utils.PreTrainedTokenizerBase`). They run in a small virtual environment with transformers 4.57.1 (`envs/indictrans2.txt`, `scripts/setup_translate_env.sh`), and the main code calls it as a subprocess on JSONL files. The main environment stays on transformers 5. On 4.57.1 the remote code needs two adjustments, both checked on a randomly initialised model built from the GitHub copy of the code: `GenerationMixin` is added when the class lacks `generate`, and `use_cache=False` (the cached path crashes). Neither changes the output of beam search.
  - The environment is created `--without-pip` and filled by the platform's own pip, reachable through `--system-site-packages` (2026-12-09: Kaggle's Python has no `ensurepip`, so a normal `venv` failed on the first GPU run before any model loaded). The setup checks that transformers is imported from the environment, not the platform.
  - `trust_remote_code=True` is used only at the pinned revision.
  - Text is translated **sentence by sentence** (our `sentseg`): passages, the question and each answer sentence. A sentence longer than the 256-token limit is not truncated: it is split at whitespace into pieces that fit, and their translations are joined (the count is stored with each translation). Every translation is cached in `data/interim/translations/` by the hash of model, revision, decoding settings (beams, length limit), languages and text, so it is never recomputed. The run seed is passed to the translation subprocess.
- **English detector:** `KRLabsOrg/lettucedect-base-modernbert-en-v1` at revision `bbd77832` (MIT, not gated), the English LettuceDetect trained on RAGTruth. Its input is LettuceDetect's own QA prompt (the library's `qa_prompt_en.txt`, the format the model was trained on), followed by the translated answer. Like B2 it runs **zero-shot with its own argmax rule** (P(unsupported) > 0.5) and the maximum P(unsupported) as the response score. Nothing is tuned on our val records.
- **Span projection** (`text/wordalign.py`):
  - Each English answer sentence is aligned to its Hindi source sentence word by word, SimAlign-style: mBERT (`google-bert/bert-base-multilingual-cased`, rev `3f076fdb`, Apache-2.0) layer-8 word vectors (subwords averaged) and mutual argmax of cosine similarity (Jalili Sabet et al., Findings of EMNLP 2020, arXiv 2004.08728; verify before citing).
  - The Hindi words aligned to a flagged English word form the predicted spans; neighbouring flagged words merge into one span.
  - When a sentence has flagged English words but none of them aligns, the whole Hindi sentence is the span. How often this happens is reported with the result.
- **Consequences:**
  - B5 is reported as `zero_shot` beside B2.
  - Its errors mix translation, alignment and detector errors. That mix is the point of a translate-test baseline, and the alignment fallback count shows how much of it comes from projection.
  - The notebook runs B5 in the same command as ours, B1 and B2 (`--b2 b2_lettuce --b5 b5_translate`), on the same pilot. Their numbers should match the committed run, and any difference is reported. `--b5` alone does not run B2.
- **Outcome** (run `20261209-114725-m1-val-232a056d`, commit cde234e, Kaggle T4, val, 164 records, 25 min including the IndicTrans2 download):
  - **B5 zero-shot:** response F1 0.343 (P 1.000, R 0.207), balanced accuracy 0.604, AUROC 0.876. Span F1 0.192, token IoU 0.125, exact-span F1 0.162.
  - It flagged 17 of the 82 hallucinated answers (7 of 36 NUMERICAL, 10 of 46 TEMPORAL) and no faithful answer.
  - Projection: 77 English words flagged in 17 sentences, 53 of them aligned to Hindi words, and no whole-sentence fallback.
  - Ours, B1 and B2 match the committed run `20261204-180500-m1-val-63d3187a` exactly. Only the run id and commit changed.
  - **Reading:** B5 never raises a false alarm but misses most injected changes at the detector's own 0.5 rule. Its AUROC (0.876) says its scores do rank hallucinated answers higher, but most stay under 0.5.
  - Against B2 (F1 0.969, span F1 0.501), the multilingual detector run directly on Hindi is far ahead. **This is not a clean measure of translation alone:** B5's English detector is LettuceDetect v1 (ModernBERT-base), B2 is v2 (mmBERT-base), and the training data differs.
  - Translation also damages some values. In the five stored examples IndicTrans2 rendered a year as "201\ 1", once on a faithful answer and once on its injected copy, and the injected date ("32 September") was not flagged.
  - Only those five translated examples reached the run folder, because the translation cache stays on Kaggle (`data/interim/translations/`). So how many misses come from translation and how many from the detector is not measured yet.
  - Reported as found; no B5 setting was changed after the run.

## D-037 · Finish by 31 Mar 2027 with all nine deck languages (2026-12-12, T51)

- **Context:** CLAUDE.md §7 placed M4 (paper, release) in Apr–May 2027, and T51 (the final language set) was waiting on Q6. On 2026-12-12 the maintainer decided both.
- **Decision:**
  - **Everything finishes by Wed 31 Mar 2027:** experiments, the human gold set, all baselines, the Stage II numbers, the paper draft and the HF dataset, model and demo release. The schedule is `docs/PLAN.md` §3a.
  - **All nine deck languages are in scope:** Hindi, Bengali, Tamil, Telugu, Marathi, Kannada, Malayalam, Gujarati, Punjabi.
  - **Review levels** (from Q6): Hindi and Marathi are native to the team (prompt review, decomposition rules, gold-set annotation). Gujarati, Punjabi, Tamil and Telugu are reviewed by native-speaker friends of the maintainer (prompts, decomposition rules). Bengali, Kannada and Malayalam have no reviewer: their prompts are marked unreviewed and their claims are whole sentences. Every table that includes them says so.
  - **Gold set:** Hindi and Marathi only. The other seven languages are evaluated on synthetic data.
  - A language's `enabled` flag in `configs/languages.yaml` is switched on in the PR that gives it a prompt, decomposition rules and a number/month lexicon, so no generation or detection run uses a half-supported language. Retrieval-only evaluation (the embedder choice, T55) needs only the corpus and covers all nine languages before they are enabled.
- **Consequences:**
  - M2 and M3 overlap the end of M1. Annotation guidelines and the tool are built in January, so annotation starts on 1 Feb. Paper sections that do not depend on the final numbers are written in February.
  - The test split is still used once (T71), after all tuning.
  - Fallbacks are fixed in advance (PLAN §3a): when the Kaggle GPU quota is short, the number of questions per language shrinks, never the number of languages; when annotation falls behind, the Marathi gold set shrinks before the Hindi one, with at least 20% double-annotated.

## D-038 · Evidence-overlap guard and its evaluation (2026-12-12, T65, before any guard number)

- **Context:** In the demo, "Facebook के CEO Sundar Pichai हैं।" (false) and three other Facebook/Google answers were SUPPORTED, with entailment up to 0.99, by three passages that never mention Facebook (PROGRESS 2026-12-12). The NLI model entails claims that have nothing in common with the passage. The pilots cannot show this, because there every claim is about its retrieved gold passage. It breaks CLAUDE.md §1, so a check that does not depend on the NLI model is added.
- **Guard** (`detection/overlap.py`):
  - A claim's **evidence overlap** is the IDF-weighted share of its words found in any retrieved passage (`all` scope, like D-033).
  - IDF is `log((n+1)/(df+1))` over the language's **train** passages, so no val or test text shapes it. Function words get weight near 0 without a stop-word list, for any language. A word the corpus never saw gets the most weight.
  - Words match as the entity verifier's names do (D-034): Indic digits as ASCII, Indic scripts to Devanagari, spelling folded, Latin lower-cased. Words with a consonant skeleton of 4+ characters also match on an equal skeleton, on a prefix (inflection, agglutinated suffixes) or at 0.85 similarity. Shorter words must be spelt the same.
  - A claim whose overlap is below `thresholds.overlap` cannot be SUPPORTED; it becomes UNSUPPORTED, with the whole claim as its span. CONTRADICTED is left as it is. `overlap: 0` turns the guard off, and is the default, so every existing config and result is unchanged.
- **Evaluation** (`eval/offtopic.py`, `scripts/run_val_eval.py --guard`):
  - **Off-topic set:** every val pilot answer is checked against the retrieved passages of another pilot question, sharing none of its own (seeded pairing; a question's faithful and injected answers get the same passages). None of its claims should be SUPPORTED, so the right outcome for every off-topic record is "flagged".
  - **Threshold rule, fixed now:** on the grid 0.05–0.95 (step 0.05), the value with the best balanced accuracy at separating off-topic records (some claim below the threshold) from the pilot's faithful answers with their own evidence (no claim below it); ties go to the lowest value. The rule reads only overlap scores, never NLI scores or labels of injected answers. Under 5-fold CV (D-032) the rule is applied **inside each training fold**: off-topic pairs are rebuilt among that fold's pilot records only and re-scored for overlap (no NLI needed), so neither a held-out record nor a held-out passage shapes the threshold it is decided with (CodeRabbit on #57 and #58). A fold whose training records give no disjoint pair or no faithful answer cannot calibrate the guard, so the guard is off (0) in that fold and the fold says so. The in-sample row applies the rule to all of val and the off-topic set built from it.
  - **Reported:** the system "ours + C2 + guard" on the pilot (5-fold CV, as the others), and for ours, ours + C2, B1 and ours + C2 + guard, the share of off-topic records flagged, per language and pooled: cross-validated (each off-topic record decided with the thresholds of the fold its pilot record was held out in) and in-sample.
- **Known limits, stated with every number:**
  - The faithful pilot answers are copied passage sentences, so their overlap is near 1 and the separation is easier than it will be for natural, paraphrased answers. The threshold is re-checked on natural generations (T56) and the gold set (M2).
  - Latin-script words only match Latin text (no romanisation yet): an answer writing "ISRO" against a passage writing "इसरो" loses that word.
  - The off-topic passages come from other val questions, and a few may share a topic with the answer. That would make a flag look wrong when it is right; it never makes the guard look better than it is.
- **Outcome (2026-12-13, run `20261213-082113-m1-val-25a0d69a`):**
  - The rule chose overlap 0.50 on all of val, and 0.45–0.65 in the CV training folds.
  - Off-topic records flagged (CV): ours + C2 + guard 164 / 164; ours + C2 155 / 164; B1 147 / 164.
  - On the pilot, ours + C2 + guard equals ours + C2 in every metric; no faithful answer was guarded.
  - The guard stays off (`overlap: 0`) in the detection and demo configs until its cost on natural, paraphrased answers is measured (T56, then the M2 gold set). It is then switched on with the value the same rule picks on those answers, not with 0.50.

## D-039 · Number words in Tamil, Telugu, Kannada and Malayalam: run CLDR's spell-out rules (2026-12-13, T54)

- **Context:** The numeric verifier reads number words from a table of single words plus scale words (D-030), which fits Hindi, Bengali, Marathi, Gujarati and Punjabi. In the four Dravidian languages, CLDR builds number words by joining pieces: Malayalam 25 is ഇരുപത്തിയഞ്ച്, Kannada ಇಪ್ಪತ್ತೈದು, Tamil 2000 இரண்டாயிரம். No table of single words holds them, and typing one by hand would break D-030's "generated, never typed" rule.
- **Decision:**
  - `scripts/build_number_lexicon.py --rbnf` stores the CLDR release-49 spell-out rules verbatim in `configs/numbers/<lang>.yaml`, with the file's SHA-256. From the rules it also derives the single words for 0–99, the scale words, and the decimal and negative words.
  - `text/rbnf.py` is a small interpreter for the subset of the RBNF syntax these files use. It spells a value out, and it reads the longest number phrase at a position back into a value, accepting a value only if spelling it out again gives exactly the phrase.
  - The numeric verifier tries the rules (`%spellout-cardinal`, then `%spellout-numbering`) on up to 24 words wherever a number word could start. Digits with a scale word ("5 லட்சம்"), decimals, signs and the bare-"one" article rule work as for the other languages.
  - Malayalam atomic chillu letters are folded to consonant + virama, the older encoding of the same letters, in `fold` (number, month and weekday words).
- **Checked:** round trip on every value 0–2999 and 2000 seeded values up to 10^9, in both rule sets, for all four languages: no value is misread. Hindi and the other table-based lexicons are unchanged.
- **Limits:** only spellings CLDR produces are read. CLDR writes Tamil 25 as இருபத்து ஐந்து; the everyday glued form இருபத்தைந்து is not read, A number CLDR does not spell is either not read at all (இருபத்தைந்து: not checked, so a NUMERICAL error there is missed) or read in part: Telugu "రెండు వేలు" (CLDR: రెండు వేల) is read as 2, which can flag a correct claim against evidence that says 2,000. How often either happens is measured on the natural generations (T56) and the gold set (M2). Native speakers reviewing T52's prompts will be asked for common variants; any additions will come from a cited source, never typed from memory.

## D-040 · Embedder choice for all nine languages (2026-12-13, T55, before any number)

- **Context:** M0 and M1 ran with `intfloat/multilingual-e5-small`, a stand-in for the laptop (T19 deviation). D-020 named `BAAI/bge-m3` as primary and `intfloat/multilingual-e5-large` as the comparison, and Q15 approved both downloads for the GPU. The choice is now made for all nine languages at once, before Phase B's generations (T56) depend on it.
- **Run:** `scripts/run_retrieval_eval.py --embedders bge-m3 me5-large` on the Kaggle T4. For each embedder and language it embeds the whole IndicQA corpus (pinned revision and hashes) and retrieves the top 10 passages for each **val** question (split D-018). It reports Recall@1/3/5/10, nDCG@k and MRR per language, pooled, macro-averaged and worst-language. Retrieval only: no generator or detector is involved.
- **Rule, fixed now:** the embedder with the highest **macro Recall@3** over the nine languages, since 3 is the number of passages the generator and the detector see (`--context-passages 3`). Ties go to the higher worst-language Recall@3, then the higher macro MRR, then bge-m3 (D-020's primary). Macro rather than pooled, so that no language counts more because IndicQA has more questions in it (CLAUDE.md §3 row 16).
- **Amended 2026-12-13, before the GPU run (CodeRabbit on #63):** the metrics, and so the choice, use **answerable** val questions only, as the data plan requires ("unanswerable items are kept, flagged, and excluded from retrieval metrics"). Unanswerable questions are still retrieved; each language reports them as `n_excluded`. The same metrics over all val questions are reported separately (`all_questions`). Each run also saves the resolved embedder and split settings. On the laptop with `me5-small`, Hindi has 189 answerable and 93 unanswerable val questions, and Recall@3 is 0.836 answerable-only against 0.706 for all questions.
- **Found with it:** the M1 retrieval row in the README (`run_val_eval.py`, n = 282) also includes the 93 unanswerable Hindi val questions. That number is left as committed and labelled until the M1 runs are redone for all languages (T64).
- **M1 script fix (#69, 2026-12-14):** `run_val_eval.py` now uses answerable questions for its main retrieval metrics, counts excluded questions in `n_excluded`, and reports all questions separately under `all_questions`. The committed M1 retrieval row predates the fix and will be refreshed by T64.
- **Known limits:** mE5-large truncates passages at 512 tokens, while bge-m3 reads up to 2048 (configured); long passages favour bge-m3, and that is part of what is compared. IndicQA questions were written from their passage, so recall here is higher than it would be for questions asked without seeing the passage.
- **Outcome (2026-12-14):** run `20261214-085646-t55-retrieval-23d3a5b5`, commit dc0d1e0 (clean), Kaggle T4, 12 min; `results/m1/retrieval_val.json`, table in the README ("Embedder choice"). The rule picks **`bge-m3`** on its first criterion, macro Recall@3 (0.855 against 0.843 for `multilingual-e5-large`); the tie-breaks were not needed. bge-m3 is also ahead on the worst language (Punjabi for both: 0.804 against 0.788) and on macro MRR. It is not ahead everywhere: mE5-large has the higher Recall@3 in Marathi and Kannada, which the macro rule weighs against bge-m3's leads in the other seven languages. From T56 on, every language retrieves with bge-m3 (`configs/retrieval/embedders.yaml`, name `bge-m3`); M0/M1's `multilingual-e5-small` rows stay as committed until T64 redoes them.

## D-041 · Prompt templates for the other eight languages (2026-12-13, T52)

- **Context:** CLAUDE.md §3 row 5 needs one prompt template per language, in the source language, reviewed by a native speaker. Only Hindi existed (D-023). D-037 fixed the review plan: Marathi by the team; Gujarati, Punjabi, Tamil and Telugu by the maintainer's native-speaker contacts around 20–22 Dec; Bengali, Kannada and Malayalam have no reviewer and are reported as unreviewed.
- **Decision:**
  - `generation/prompts/{mr,bn,gu,pa,ta,te,kn,ml}.txt` are drafted from the approved Hindi template, line for line. Each says to read the passages, answer only from them, in the language, in one or two sentences, or write one fixed refusal sentence. The layout is the same, so prompts differ across languages only in language.
  - `configs/generation/prompt_review.yaml` records each template's status (`approved`, `pending` or `unreviewed`) and reviewer. `docs/prompt_review.md` is the reviewers' sheet: the English version, five questions, and how changes come back.
  - `configs/refusals.yaml` gets one pattern per language: a reference to the passages, then answer/information followed directly by a negation (at most one word between). A negative factual answer that only cites the passages, such as "according to the passages' information, Surat is not Gujarat's capital", therefore stays an answer (CodeRabbit on #63). Tests check that each pattern matches its template's refusal sentence and not the instruction line, and that Gujarati and Marathi negative answers are not refusals.
  - Tests also check the Hindi layout line by line, that every letter is in the language's own script, and that the prompt is built in every language.
- **Not changed:** the Hindi template, so the M0/M1 generation cache keys stay the same.
- **Known limits:**
  - The eight drafts were written without a native speaker. Until review they may read stiffly or choose a less natural word for "passage".
  - The refusal patterns are checked only against the template's sentence; the refusals models actually write are checked on T56's generations, and patterns are added then.
  - A reviewed template changes the prompt, and so the cache key, of every generation in that language. Review therefore finishes before T56 generates in that language; the PLAN dates already order it so.

## D-042 · NLI model: float32 on CPU and length-sorted batches (2026-12-14; measured 10–14 Dec)

- **Context.** The NLI checkpoint is float16. On the team's laptop CPU with our PyTorch build, float16 ran slowly: detection of one answer took tens of seconds, and the pilot's ~12k pairs ran for many hours. Some x86 CPUs do accelerate float16; this was not measured on one.
- **Decision.** `HFNLIModel` loads float32 when the device is a CPU and keeps the checkpoint dtype on a GPU (float16; `transformers==5.23.0` loads `dtype="auto"` by default, so the dtype there is unchanged). Pairs are scored in order of length (similar lengths share a batch, less padding) and returned in the input order.
- **GPU.** The length sorting also runs on a GPU and changes which pairs share a batch, so GPU scores may differ from before in the last digits. The validation re-run below was on a CPU; the GPU path was **not** re-checked (to do: one run on Kaggle).
- **Measured (laptop CPU, detection only, score cache cleared before each call; small samples on one machine, not stored under `results/`).** All the speed figures of this change are here:
  - One record of 56 claim–passage pairs (a probe, other demos running at the same time): 74 s (float16) against 6.5 s (float32, sorted batches). Sorting alone: 74 s to 44 s. Not a single verdict flipped at the 0.5 entail threshold.
  - Four demo examples, 12 calls: median 75.6 s (float16, unsorted) against 6.4 s (float32, sorted).
  - One generated answer (one claim, 3 timed runs each, same answer and retrieval): median 32.6 s against 4.0 s, verdict SUPPORTED in both. Generation (90.9 s) is unchanged by this decision.
  - Three generated one-claim answers: detection 81.2 s in total before, 9.0 s after; all three verdicts SUPPORTED in both.
- **Effect on the validation results.** A full re-run of `scripts/run_val_eval.py` on a CPU left the main system ("ours + typed checks") at the same F1 0.936, span F1 0.650 and thresholds (entail 0.1, contradict 0.05); its AUROC moved from 0.9492 to 0.9491. It moved the weaker rows slightly: for "ours, NLI only" the cross-validated F1 went from 0.676 to 0.687 and the tuned entail threshold from 0.9 to 0.7; B1 F1 from 0.667 to 0.664. float32 and float16 give slightly different probabilities. **That re-run was not kept**: its summary overwrote `results/m1/val_hi.json` and was then restored, and no run folder was saved, so there is no run ID to cite. Do not quote these figures as stored results.
- **Recorded per run** (follow-up, 2026-12-14). `run_pilot_eval.py` and `run_val_eval.py` store the NLI model's `dtype` next to its `device` (`nli_record`), so the dtype behind every stored number is in the run's summary. Runs before this change record only the device.
- **Not done.** `results/m1/val_hi.json` and the numbers in the report were **not** regenerated, so they still describe the committed (float16) run. Regenerate them, and the README table, before quoting numbers from a float32 run.

## D-043 · Request CodeRabbit reviews for outside contributors' pull requests (2026-12-14)

- **Context.** Outside contributors started opening pull requests on 14 Dec (#72–#74). CodeRabbit's free open-source plan does not review them automatically while the repository has fewer than 10 stars; it posts a "Trigger review" notice and waits. Pull requests from the maintainer and collaborators were reviewed without a request.
- **Decision.** `.github/workflows/coderabbit-request.yml` comments `@coderabbitai review` when a non-draft pull request from someone who is not an owner, member or collaborator is opened, reopened or marked ready. CodeRabbit ignores that comment when the built-in `GITHUB_TOKEN` posts it (reported by another project that tested both), so the comment is posted with a maintainer's fine-grained token in the secret `CODERABBIT_TRIGGER_TOKEN` (this repository only; Pull requests: read and write). Without the secret the job only logs a notice.
- **Security.** The workflow runs on `pull_request_target`, which gives fork pull requests access to the secret. It is safe only because the job never checks out or runs anything from the pull request and puts no author-controlled text (title, body, branch) into a command. `tests/test_coderabbit_workflow.py` fails if either changes.
- **Limits.** The comment appears under the maintainer's name and uses CodeRabbit's hourly review allowance. The token expires and must be renewed. Collaborators' pull requests are left to CodeRabbit's own automatic review.

## D-044 · Claim decomposition rules for every language (2026-12-14, T53)

- **Context.** CLAUDE.md §3 row 7 needs claims with offsets into the original answer for every language. Only Hindi had rules (D-024), written into `decompose.py`; the other languages fell back to one claim per sentence. D-037 fixed the plan: rules for the six languages with a native reviewer, whole sentences for bn, kn and ml.
- **Decision.** The rules move to `configs/detection/decompose.yaml`, one block per language, with the same review statuses as the prompts:
  - **`split`** (hi approved; mr, gu, pa, ta, te pending review): sentences are cut at the listed standalone conjunctions and at `;` when both sides keep at least three tokens (unchanged from D-024). A leading "this/that" word is dropped when enough of the claim remains.
  - **`sentence`** (bn, kn, ml, unreviewed): one claim per sentence.
  - Every word is one NFC word in its language's script (tested).
- **Word choice.** Only words that rarely mean anything else. Each block's comment says what was left out and why: Marathi पण and Gujarati પણ ("also"), Gujarati જ્યારે ("when"), Telugu అయితే ("if") and కాని ("not being"), Punjabi ਤੇ ("on"). "Or" words are not split points anywhere: "A or B" is one claim. Tamil and Telugu join most clauses with suffixes, which are not split; only standalone words are.
- **Hindi words are unchanged** (exactly D-024's, tested).
- **Fix to the three-token guard (CodeRabbit on #80).** The guard counted a sentence-final `।` or `.` as a token, so a two-word clause such as "… रेशम और ऊन हैं।" was split off as its own claim ("ऊन हैं"). Punctuation no longer counts, in every language. Over the 669 distinct Hindi answers stored locally, this changes the claims of 9, all from the entity-pilot runs (`20261204-181435-m1-val-c1251ef1`, and `20261205-053221-m1-val-4693f585`, which is `results/m1/val_hi_entity.json`). None change in the M0 pilot, the T36 pipeline run or the M1 val runs stored locally; the records of the 2026-12-13 run (`results/m1/val_hi.json`) are not stored locally, so they were not checked. The committed numbers are left as they are and are refreshed when T64 re-runs M1.
- **Review.** The reviewers check these words in the same sitting as the prompt (`docs/prompt_review.md`, new last section). A change after T56 has generated in a language changes its claims, so that language's detection runs are redone.
- **Not done.** No language is enabled here (T51: enabled only with prompt, rules and lexicon reviewed). The rules are checked on hand-written examples only; T56's real generations will show where they cut wrongly.

## D-045 · "@claude" reviews on pull requests, review-only (2026-12-14)

- **Context.** CodeRabbit's free plan has an hourly limit and does not know the project's rules beyond `.coderabbit.yaml`; Codex reviews hit their usage limit the same day. The maintainer has a Claude subscription and wanted a second reviewer that reads `CLAUDE.md`, at no extra cost.
- **Decision.** `.github/workflows/claude.yml` runs Anthropic's `claude-code-action` (pinned to v1.0.298, commit `bbf0250`) when a comment or review mentions `@claude`. It authenticates with the maintainer's subscription token (`claude setup-token`, secret `CLAUDE_CODE_OAUTH_TOKEN`), so it uses the subscription's limits, not a paid API key. It acts on GitHub with the job's own `GITHUB_TOKEN`, not the Claude GitHub app: the app's installation token can write code, workflows and more, while `GITHUB_TOKEN` is limited to the job's permissions. Comments therefore appear as `github-actions[bot]`, and the app is not needed.
- **Review only.** Claude comments but cannot push: the token can only read contents, and `git push` and the action's commit tool are denied as well. Fixes are made in normal commits.
- **Who can trigger it.** Only commenters with write access, by the action's defaults; bots and other users are refused, and the workflow leaves those defaults alone.
- **Forks.** Pull requests from forks are allowed (`allow_fork_prs`) so outside contributions can be reviewed. The workflow checks out the default branch explicitly, because review events would otherwise check out the pull request (Claude reads `CLAUDE.md` from `main`). On fork pull requests GitHub runs review and inline-comment events without secrets and with a read-only token, so the workflow skips those events there; `@claude` goes in a conversation comment (`issue_comment`), which runs in this repository with its secrets. The action refuses commands that would run the contributor's code (`restrict_untrusted_prs`, default on). Text in those pull requests still reaches Claude, which is why the job cannot push.
- `tests/test_claude_workflow.py` fails if the triggers, permissions, pins, push ban or trigger restrictions change.
- **Limits.** Heavy use counts against the same subscription limits as interactive Claude Code. It does not run on its own; someone has to ask.
- **Model (2026-12-22, maintainer).** Reviews run on `claude-sonnet-5-6` at medium effort, set in `claude_args`. Before this the action chose its default (`claude-sonnet-5-5` in the run of 21 Dec). Claude Code added Sonnet 5.6 in 2.1.354 and the pinned v1.0.298 installs 2.1.345 (Codex on #162), so the pin moves to commit `42fe31c` of the action's `main` (installs 2.1.355; no release tag yet). Move it to the release tag once there is one.

## D-046 · Typed injection in every language (2026-12-14, T54)

- **Context.** The pilot's TEMPORAL injector knew Hindi month names only, so `run_val_eval.py` accepted `--lang hi` only (Codex on #39). Phase B needs pilot sets for all nine languages. Month lexicons for all nine exist (D-039), and IndicNER covers all nine (model card languages: as, bn, gu, hi, kn, ml, mr, or, pa, ta, te; revision `b56cb5e9bdf3`, as pinned).
- **Decision.**
  - **Hindi is unchanged.** It keeps the M0 month table and matching, so the M0 and M1 Hindi pilots rebuild byte for byte. Checked on every Hindi answer sentence: 2102 injection calls give identical output before and after.
  - **Other languages use their CLDR month names** (`configs/dates/<lang>.yaml`), found where the TEMPORAL verifier finds them (`extract_dates`), so an injected month is always one the verifier can read. The replacement is the first CLDR name of another month, chosen with the seeded RNG. The lexicon keeps CLDR's wide (full) names only, format context first, so the first name is the full month name as written in a date, never an abbreviation (`scripts/build_date_lexicon.py`). The two rules below apply to these languages only; Hindi keeps the M0 matching, which also swaps a lone मई and is not limited to whole words.
  - **Whole words only.** A month with a case suffix in the same word (Marathi जानेवारीत, Tamil ஆகஸ்ட்டில், where the suffix doubles the name's last consonant) is left alone: swapping only the name would make a word the language does not have.
  - **Short names only inside a date.** A name of two characters after folding, "May" in most of these languages (मे, মে, મે, ਮਈ, மே), is swapped only when a day or a year is next to it, so a short word that merely looks like a month is never labelled TEMPORAL: Gujarati મે is also a common spelling of મેં ("I"). Three-character names (जून, জুন) are swapped anywhere; a first cut at four characters also blocked those.
  - Years and numbers were already script-aware (any digit script, the digits kept in their script) and are unchanged. Entity swaps (T49, D-034) were already language-independent.
  - `run_val_eval.py --lang` accepts every language in `configs/languages.yaml`. For a language not yet enabled (T51: prompt and decomposition rules still under native review), the summary's label ends "not yet enabled (T51): provisional". Its numbers are not quoted until the language is enabled and T64 re-runs it.
- **Coverage.** `scripts/injection_coverage.py` counts, for each language's val questions, the answer sentences that typed injection can change, before retrieval (CPU, no model). It writes `results/m1/injection_coverage.json`. Every language has a typed pilot of usable size. Kannada is where the whole-word rule costs the most months: 23 of the 34 the verifier reads stay swappable, because Kannada writes most months with a case suffix. Its pilot therefore has fewer month swaps; read its per-type TEMPORAL results (T64) with that in mind, not as a detector weakness.
- **Tests.** `tests/synth/test_inject_languages.py`: twelve months per language, swaps re-read by the verifier as a different month in all eight languages, suffixed and lone short names left alone, native digits kept, and a Marathi pilot built from the dataset's language.

## D-047 · Translated RAGTruth: source, markers, labels and splits (2026-12-14, T61, before any translation)

- **Context.** T61 translates RAGTruth into the nine languages as synthetic training data for the aligner (T63, C3), as CLAUDE.md §4.4 asks: hallucinated spans wrapped in markers, and items dropped where the markers break. Turk-LettuceDetect and Thoresen & Smart use the same recipe with other translators.
- **Source.** The authors' GitHub release, `ParticleMedia/RAGTruth` at commit `c103204b9ce2` (MIT, checked in the repo's `LICENSE`). It is used rather than `wandb/RAGTruth-processed`, because it keeps `source_id`, `task_type` and the span metadata. Files are pinned by size and SHA-256 (`configs/data/ragtruth.yaml`).
- **Task: QA only.** MS MARCO questions with three passages are the closest to our setting (5934 responses, 989 questions).
  - Summaries are left out: their 700-word news articles would multiply the translation cost.
  - Data-to-text is left out: its structured JSON does not translate.
  - RAGTruth's `incorrect_refusal` and `truncated` responses are dropped (167).
- **Labels.**
  - "Conflict" spans get `relation: conflict`; "Baseless info" spans get `relation: baseless`.
  - Spans marked `implicit_true` (true in the world but not in the passages) are kept. The contract is faithfulness to the evidence.
  - Overlapping spans are merged (39 responses); a merged span is a conflict if any part was.
  - The spans have no taxonomy type, so `GoldSpan.type` became nullable. Untyped spans count only in the all-spans metrics.
  - A response with no span whose **first sentence** contains RAGTruth's refusal ("Unable to answer…") is labelled `refusal` (170 responses). Of the 465 span-free responses containing the phrase, the other 295 answer first and then say they cannot answer some part, or quote the sentence in a negation ("the answer is not 'Unable to answer…'", response 12137); they stay `faithful`.
- **Passages.** Every passage is the context the response was written from: `is_gold` true, rank = passage order, and **no retrieval score**. `RetrievedPassage.score` became nullable rather than given an invented value. No retrieval metric may be computed on these records (`source: translated`): `is_gold` is true by construction, not by retrieval.
- **Splits.** RAGTruth's split is per source; no source is in both. RAGTruth train becomes our **train** (for T63). RAGTruth test becomes our **val**. Our test split stays the human gold set.
- **Sentences.** IndicTrans2 translates sentence by sentence, so responses, passages and questions are split with pySBD (MIT, pinned). IndicNLP's English splitter breaks at "Jan." and "p.m." and rewrites "U.S.". Offsets are found by searching forward, not with pySBD's `char_span`, which misplaces repeated sentences.
- **Markers.**
  - Each part of a span inside a sentence is wrapped in a marker pair.
  - A translated sentence must contain exactly the expected number of pairs, in order, each around some text. Spaces inside a marker are tolerated ("{ X }", "< h >"). Otherwise the **whole response is dropped**; nothing is guessed or realigned.
  - A span edge must also fall between extended grapheme clusters (Unicode 15.1 rules via `regex` `\X`, which keep Devanagari and Bengali conjuncts whole), and removing the markers must leave NFC text. A marker between a consonant and its vowel sign, or inside a conjunct, drops the response the same way.
  - **Cut translations.** IndicTrans2 can stop at `max_length` (256 tokens) before its end. In a batch that reaches the cap, a row with no end-of-sequence token before its last position is cut, whether its last token is a word or an EOS forced at the cap. A row that ends exactly at the cap is flagged as well, which is conservative. Each output records this (`capped`, cached with the translation); a response any of whose texts (answer sentences, question, passages) came back cut is dropped and counted, never stored as complete text. The translation cache key carries a version (`cache_version: 2` for T61), so an entry cached before this check, with a missing or wrong flag, is never reused; translate-test (B5) entries keep their unversioned keys.
  - Pieces are never merged across sentences, since translation reorders words.
  - Markers carry no identity, so a response with a conflict and a baseless piece in the same sentence is dropped. On the real data, with an identity "translation", this drops 23 of the 1706 hallucinated QA responses; every other response comes back with the same text and span characters (up to whitespace between sentences).
  - **Known bias:** those dropped responses are exactly the ones mixing both relations in one sentence, so the kept data under-represents mixed hallucinations (about 1.3% of the hallucinated responses before any translation loss). The dataset card must list this.
- **Marker choice, fixed before the pilot.** Three candidate styles, in this tie-break order: `{…}`, `[…]` and `<h>…</h>`. IndicTransToolkit 1.1.1's preprocessing was read first: it maps «» and curly quotes to `"`, so those were never candidates, and it uses `<IDn>` / `[IDn]` placeholders of its own. The pilot translates the same 100 hallucinated train responses with each style into every language. Responses with a sentence mixing both relations are left out of the sample, since they are dropped whatever the markers. A pilot over fewer than all nine languages reports its measurements but chooses no style. **Rule:** the style with the highest survival share pooled over the nine languages is used; a tie goes to the style listed first. A response that already contains a style's markers is not translated with that style: 20 QA responses contain square brackets, none contain curly braces or `<h>` tags.
- **Volume.** Everything would be about 58k sentences per language, about 520k in total. The pilot measures translation speed. A per-language cap (`max_responses`) is fixed from that measurement, in the pull request that reports the pilot, before the full run. The same responses are selected for every language, so languages stay comparable (C5). With a cap, hallucinated responses fill up to half of it.
  - **Prevalence.** Of the kept RAGTruth QA responses, 1546 of 4892 in train (31.6%) and 160 of 875 in test (18.3%) are hallucinated, so a cap over-samples hallucinated responses. This is wanted for training the aligner, but the translated val split then gives **no estimate of natural prevalence**, and thresholds or calibration tuned on it are tuned at the selected prevalence. The run summary reports, per language and per split, the hallucinated share before and after selection; the dataset card must state it.

- **Pilot outcome (2026-12-15).** Run `20261215-084112-t61-pilot-f1458e8b`, commit 6e0b4e8 (clean), Kaggle T4, all nine languages, 2 h in total; summary `results/m1/ragtruth_marker_pilot.json`.
  - **Survival pooled over the nine languages:** square 0.864, tag 0.032, curly 0.021. By the rule above, the style is **square** (`[…]`). Per language, square ranges from 0.79 (ta) to 0.92 (gu). The other two styles lose their markers in almost every response, in every language.
  - **Speed:** 1,306 texts per language took between 526 s (mr) and 1,377 s (pa), that is 0.40–1.05 s per text. One text into all nine languages costs about 5.4 s.
  - **Cap: `max_responses: 500` per split, chosen by the maintainer on 2026-12-15** from the options this measurement gave: 250, 500, 1000 or none, at an estimated 13, 22, 34 or 76 GPU-hours for all nine languages. With 500, each language has 1,000 responses: 500 train with 250 hallucinated, and 500 val that keep all 160 hallucinated RAGTruth test responses. That is 14,336 unique texts per language (questions, passages and marked responses).
  - **The cap is applied before translation,** so every language starts from the same 1,000 responses (needed for C5's cross-lingual comparison). The kept sets still differ per language, because a response whose markers break is dropped. Each run summary therefore reports, per language, how many responses with 0, 1, 2 and 3+ spans were selected and kept (`by_spans`). If multi-span responses are dropped more often, the dataset card must say so.
  - **The hours are an estimate.** The pilot translated response sentences only, and MS MARCO passages may be longer. So the first session runs hi and mr, and their measured time plans the sessions for the other seven languages. The notebook now also zips `data/processed/ragtruth`, the translated records, which a session would otherwise leave on Kaggle.

- **First full run: hi and mr (2026-12-15).** Run `20261215-122636-t61-translate-2a92482c`, commit a460bf6 (clean), Kaggle T4; summary `results/m1/ragtruth_translation.json`.
  - **Kept:** hi 963 of 1,000 responses (34 dropped for broken markers, 3 for a sentence mixing both relations); mr 954 (43 and 3). Hallucinated responses kept: hi 225 of 250 in train and 148 of 160 in val; mr 220 and 144. No response was dropped for a cut translation.
  - **Multi-span responses are dropped more often,** which is what the `by_spans` check was added to show. Kept share by number of spans: hi 100% (0 spans), 94.8% (1), 89.8% (2), 74.5% (3+); mr 100%, 93.6%, 84.1%, 72.7%. The kept data therefore under-represents responses with many hallucinated spans; the dataset card must say so, next to the mixed-relation bias above.
  - **`spans kept` and `spans selected` count different units.** `spans selected` counts RAGTruth's English spans. `spans kept` counts the spans of the kept records, where a span crossing a sentence boundary becomes one span per sentence (pieces are never merged across sentences). So hi's 881 kept against 647 selected is not an increase; the two numbers must not be compared.
  - **Available counts.** The run's "available" counts (train 1,540 hallucinated of 4,872) are 20 responses fewer than the prevalence figures above (1,546 of 4,892). The 20 train responses that already contain square brackets (6 of them hallucinated) are skipped before selection and before counting, as fixed before the pilot. RAGTruth test is unaffected (160 of 875 in both).
  - **Time:** 1.97 h (hi) and 2.12 h (mr) for 14,336 texts each, 0.50 and 0.53 s per text: 11.9 and 14.5 times the pilot's time for the same language. Scaling the other seven languages' pilot times (5,938 s together) by that range gives **about 20–24 GPU-hours** for bn, ta, te, kn, ml, gu and pa, so at least two sessions under Kaggle's 12-hour limit.

- **Session 1 of 3: pa and gu (2026-12-22).** Run `20261222-125159-t61-translate-4b912590`, commit 3b96ec9 (clean), Kaggle T4; same summary file, hi and mr entries unchanged.
  - **Kept:** pa 924 of 1,000 responses (71 dropped for broken markers, 3 cut at the length limit, 2 for a sentence mixing both relations); gu 962 (34, 1 and 3). Hallucinated responses kept: pa 208 of 250 in train and 126 of 160 in val; gu 223 and 150.
  - **Punjabi loses the most multi-span responses so far.** Kept share by number of spans: pa 100% (0 spans), 89.5% (1), 73.9% (2), 54.5% (3+); gu 99.8%, 95.9%, 86.4%, 74.5%. So the Punjabi data under-represents responses with many hallucinated spans more than the others do, and its val split has fewer hallucinated responses (126 against 144 to 150). The rule is not changed for it: nothing is realigned by guessing.
  - **Time:** 2.97 h (pa) and 1.85 h (gu), 7.8 and 8.0 times the pilot's time for the same language, less than the 11.9 to 14.5 seen for hi and mr. By that whole range, session 2 (bn, ta, ml) takes about 5 to 10 GPU-hours and session 3 (te, kn) about 3 to 5. All five together could pass the 12-hour limit, so they stay two sessions.
- **Session 2 of 3: bn, ta and ml (2026-12-23).** Run `20261222-222609-t61-translate-885e371b`, commit 03fe8f7 (clean), Kaggle T4; the entries of hi, mr, pa and gu are unchanged.
  - **Kept:** bn 957 of 1,000 responses (40 dropped for broken markers, 3 for a sentence mixing both relations); ta 923 (74 and 3); ml 925 (70 and 3, and 2 cut at the length limit). Hallucinated responses kept: bn 224 of 250 in train and 143 of 160 in val; ta 205 and 128; ml 204 and 131.
  - **Tamil and Malayalam lose multi-span responses as Punjabi does.** Kept share by number of spans: bn 100% (0 spans), 93.6% (1), 88.6% (2), 70.9% (3+); ta 100%, 89.5%, 73.9%, 52.7%; ml 100%, 88.8%, 77.3%, 54.5%. The same caution as for Punjabi applies, and the rule stays.
  - **Time:** 1.96 h (bn), 2.06 h (ta) and 2.60 h (ml), 6.6 GPU-hours together.

## D-048 · Baseline B3: Gemma 3 12B as judge, prompt and decision rule (2026-12-15, T58, before any evaluation)

- **Context.** CLAUDE.md §4.2 asks for an LLM-as-judge baseline (B3); T62 reuses the same judge to auto-label natural hallucinations. Everything must be free and open (no paid API), so the judge is an open-weight model on the Kaggle T4.
- **Judge.** `google/gemma-3-12b-it` at `96b6f1eccf38` (Gemma Terms of Use, gated "manual"; ~24.4 GB of safetensors, approved by the maintainer on 2026-12-15). Chosen over `Qwen/Qwen2.5-14B-Instruct` (Apache-2.0, ~29.5 GB) because it is a **different model family from all three generators** (Qwen3-4B for M0, Qwen2.5-7B and Llama-3.1-8B for T56), so it never grades its own outputs. Reusing a generator was rejected for the same reason.
- **Loading.** 4-bit NF4 weights with bitsandbytes (the new `gpu` extra: `bitsandbytes==0.51.0`, MIT; `accelerate==1.16.0`, Apache-2.0; installed by the notebook, not in the CPU image). Activations in **float32**: float16 overflow is reported for Gemma, and the T4 has no bfloat16. The first Kaggle run checks the speed and that no output is degenerate. The run records the peak GPU memory and the judge's stop token ids (Gemma's `<end_of_turn>` must be among them); B2 and B5 release their models before the judge loads.
- **Prompt, fixed now** (`configs/detection/b3_judge_prompt.txt`, named by the judge config's `prompt_template`). The judge sees the same retrieved passages as every other system: `run_val_eval.py` refuses a judge config whose `context_passages` differs from its own. An English instruction; the passages, question and answer stay in their own language. It states the contract: judge only against the passages, not world knowledge; a refusal is supported. The model must reply `VERDICT: YES|NO`, then `SPANS:` with each unsupported part copied from the answer. One user turn through the model's chat template.
- **Decoding.** Greedy, at most 256 new tokens. The reply is made to start with `VERDICT:` (assistant prefix), so the first generated token is the verdict.
- **Decision and score.** The verdict decides the response; nothing is tuned on val (zero-shot, like B2 and B5). The response score for AUROC is P(YES) / (P(YES) + P(NO)) at the first generated token (each word with or without a leading space, the larger; a variant whose first token is whitespace only is skipped, since both words could share it). Replies where P(YES) + P(NO) < 0.5 are counted (`low_mass`): there the score says little. If no verdict can be read, the larger of the two probabilities decides (counted as `no_verdict`).
- **Spans.** Each span line is located in the **original** answer: an exact match first, then the same words with any whitespace between them, never overlapping an earlier span. Lines that match nowhere are counted (`unlocated_lines`). A YES with no located span becomes one UNSUPPORTED claim over the whole answer (counted as `whole_answer`): the response-level call stands, and the span metrics charge the judge for not localising. Spans after a NO are ignored. Spans are untyped, so B3 appears only in the all-spans rows.
- **Caching.** Every judge reply is cached (`Generator`, keyed by model, revision, quantization, compute dtype, decoding and prompt) and also written to the run folder (`b3_replies.jsonl`), so it is never recomputed.

## D-049 · Gold annotation rules: spans, types, relations, refusals (2026-12-15, T66, before any annotation)

- **Context.** The gold set (C1; PLAN T66–T70) needs rules fixed before anyone labels, so that agreement measures the rules being applied and not their being invented. These rules are drafted in `docs/annotation_guidelines.md` v0.1 and are revised once after the 20-answer pilot.
- **Evidence.** Only the passages shown to the generator; not world knowledge and not the question (the contract, CLAUDE.md §1). An answer that asserts what the question only assumes ("why is it the biggest scheme?" → "it is the biggest scheme") makes a claim that needs a passage. This settles the presupposition case from the M0 spot-check (PROGRESS 2026-11-21).
- **Span extent.** A changed detail gets the smallest phrase that is wrong; a number keeps its scale word (लाख, करोड़) but not its unit (रुपये, वर्ष), unless only the unit is wrong; a date keeps only the wrong field. The numeric verifier (D-030) and the injected data (T28) mark numbers the same way, so exact-span match and token IoU compare like with like. A first draft kept the unit; review found that the verifier stops before it. A statement with no support at all gets the whole clause, as in the deck's slide-17 example. A phrase that replaces or excludes what a passage says is a changed detail ("only online" for the panchayat office: conflict, minimal span); a phrase that only adds to it is a new statement ("online as well": baseless, whole clause). Spans follow word boundaries, never overlap, and leave out edge connectives and final punctuation; a wrong value that appears twice is marked twice.
- **Types.** The four Multi-Hall-SA categories, defined by what the span gets wrong: NUMERICAL (how many/much, ages, ordinals that are not dates), TEMPORAL (when and how long, including bare years by meaning), LOCATION (where), ENTITY (who, which named thing).
  - **Places are always LOCATION**, also when the wrong part is a place inside an organisation's name. This narrows the deck's ENTITY wording ("person, place or organisation") and matches the IndicNER mapping (LOC → LOCATION; D-034).
  - **Errors outside the four types stay untyped** (`GoldSpan.type = null`, as for translated RAGTruth, D-047). They count in the all-spans metrics only. This avoids forcing a wrong action or quantifier into a type.
  - A whole-statement span is typed only if the statement exists to state one value of that type (slide 17's age limit is NUMERICAL).
  - **Ties** go to the first of TEMPORAL, NUMERICAL, LOCATION, ENTITY, the precedence the typed verifiers use (a number inside a date is a date field). A wrong order word ("first", "after") is TEMPORAL when the order is in time.
- **Relation.** `conflict` when a passage says something different, `baseless` when no passage addresses it; if unsure, `baseless`. These correspond to the detector's CONTRADICTED and UNSUPPORTED verdicts, so the gold set can also score that distinction.
- **Refusals** (D-029). An answer that only refuses is labelled `refusal`, with no spans, whether or not the answer was available: correctness is computed from the passages shown. A partial refusal is labelled by its facts, and its refusal sentence is never a span.
- **Not hallucinations.** Paraphrase, other digit scripts, transliterated names, reasonable inference, a hedged approximation, and filler with no checkable content. A hedge covers a value only if rounding the passage's value (half up) to the hedged value's precision (its last non-zero digit) gives the hedged value; a hedged zero covers only zero: "about 6,000" for 6,240 is fine, "about 6,500" for 6,000 is a conflict. The rule is mechanical so that it cannot add disagreement of its own.
- **Checked examples.** `tests/test_annotation_guidelines.py` checks every worked example, slide 17 included: the span cell is a dash or nothing but span entries, each span text is listed as often as it occurs in the answer, every occurrence sits on word boundaries, the label agrees with the spans, and types and relations are valid. Every row that looks like an example must parse, and the set of example IDs is fixed in the test, so no example can drop out quietly. Before the pilot, a native speaker checks the examples (the Marathi ones are drafts), and the type definitions are checked against the Multi-Hall-SA paper.
- **Consequence for the decks.** Stage I slide 18 defines ENTITY as "a person, place or organisation". The Stage II deck must say that places are LOCATION and that errors outside the four types are untyped.

## D-050 · Annotation tool: offsets, whole-word spans, blind items, storage (2026-12-15, T67, before any annotation)

- **Context.** The gold set (T69) is labelled with a local Gradio tool, `src/indichallu/annotate/app.py`. Its logic is in `annotate/core.py`, tested without a browser. The choices below decide what the gold offsets mean, so they are fixed before anyone annotates.
- **Offsets.** Stored offsets are Python string indices (code points) into the original answer, as everywhere else (D-008).
  - A browser reports a selection in UTF-16 units, on the textarea's copy of the text, where every line break is `\n`. `from_browser` maps the selection back to the original answer and refuses it unless the selected text matches.
  - Every save stores the SHA-256 of the answer, so offsets can never be applied to a changed answer. If an item keeps its id but its answer text changed, the tool does not restore the old save. The item counts as unsaved and is marked "label it again", and the old save stays in the file.
- **Whole words, enforced** (guidelines §4). A selection is widened to whole words, then spaces, punctuation, quotes and the danda are trimmed from its edges. Combining marks (vowel signs, virama, nukta), ZWJ/ZWNJ, and `,` or `.` between two digits count as part of a word, so a span never cuts an akshara or a number ("8,000", "1.5").
  - Mouse selections over Indic text are imprecise, and widening only ever adds the rest of a word that was partly selected. The annotator sees the snapped span before adding it.
  - A test checks that snapping leaves every span in the guidelines' worked examples unchanged.
- **Explicit choices.** Each span needs a type, or "none (other)", and a relation. Neither has a default, so a skipped choice cannot be mistaken for a decision. Overlapping spans are refused. A save must satisfy the schema's label rules: `hallucinated` needs at least one span, and `faithful` or `refusal` has none. A flagged item (§8) needs a note and may be saved without labels.
- **Blind.** An item shows the question, the passages in rank order as [1]–[k], and the answer. The tool never shows claims, scores, the gold-passage flag, the generator or existing labels. Nor does it show the record id: items are numbered by their position in the file, because an id made by an earlier step could hint at how the answer was produced (for example a C4 condition).
- **Storage.** One append-only JSONL per annotator and item file, `data/annotations/<items>.<annotator>.jsonl` (gitignored; private until the release). Each save is written and flushed to disk; the last save per item counts, and the earlier ones stay for adjudication.
  - A crash mid-save can leave the last line cut off, possibly inside a character. On the next start that line's bytes are moved to `<file>.torn` and the earlier saves load, so one interrupted save cannot lock an annotator out. A bad line anywhere else still stops the tool.
  - Marked spans are never dropped. A flag-only save with spans still marked is refused until the spans are removed or a label is chosen.
  - The annotator is a pseudonym (`a1`); the tool refuses anything that could be a path.
  - On start, and on a page reload, the tool resumes at the first unsaved item.
  - `labelled_records` turns saves into schema records with gold labels and no predictions, for agreement and the gold set (T70).
- **Checked in a real server, not yet in a browser.** A local run drove find, add, save and resume through the API. Selecting with the mouse needs a check in a real browser before the pilot.
- **Checked in a browser (16 Dec, issue #97, Chrome 158 on Windows, Gradio 6.32.0).** Ordinary Hindi selection, an emoji before the span, a `\r\n` line break, partial-word widening, restart and resume, and restored spans all pass. One bug found and fixed (#116): the answer box was not interactive, so a mouse selection reached the tool empty. The box is now interactive and made read-only in the page, so a selection works and the text cannot be edited (Backspace, Delete and paste included). Typed edits are also undone on the server as a fallback.

## D-051 · T56 generators, one fixed greedy decoding, and a speed pilot before the cap (2026-12-15, T56, before any generation)

- **Context.** T56 generates natural answers for the val and test questions with three open generators. These answers feed the gold set (T68), the natural-hallucination data (T62) and every later evaluation. The maintainer approved the two downloads over 10 GB on 2026-12-14.
- **The three generators**, all through HF transformers on the Kaggle T4, each pinned to the revision checked on the Hub on 2026-12-15:
  - `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f17c0` (Apache-2.0, not gated, 8.04 GB), float16 and unquantised (`configs/generation/m0_hf.yaml`).
    - This is the M0 model, but not M0's Ollama Q4_K_M build. On Kaggle the model runs in transformers, and then B4 (D-031) teacher-forces the exact weights that wrote the answers.
    - The M0 laptop answers are not reused: their cache identity differs.
  - `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c70` (Apache-2.0, not gated, 15.23 GB), 4-bit NF4 with float16 activations (`qwen25_7b.yaml`).
  - `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a1` (Llama 3.1 Community Licence, gated "manual"; the `HF_TOKEN` account has access; 16.06 GB), 4-bit NF4 with float16 activations (`llama31_8b.yaml`).
- **One fixed decoding** for all three: greedy, at most 256 new tokens, the top-3 retrieved passages, and each language's reviewed prompt as a single user message in the model's own chat template.
  - **Greedy is stated in full.** The backend passes `num_beams=1`, `repetition_penalty=1.0` and `no_repeat_ngram_size=0`.
  - The reason: Qwen2.5-7B's `generation_config.json` at the pinned revision sets `repetition_penalty: 1.05`, and transformers applies a model's defaults even with `do_sample=False`. A check with a small random model on transformers 5.23.0 confirmed that such a default changes greedy output, and that the explicit values remove it.
  - Llama's file is gated and was not read; the explicit values cover it either way. Its sampling settings (temperature, top-p, top-k) are unused when sampling is off.
  - **Chat templates as shipped.** Without a system message, Qwen2.5's template inserts its default system text ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant."). We keep each template unchanged rather than adding a system prompt of our own, so each generator runs as its authors ship it.
- **Speed pilot, then the cap.** The per-language cap (PLAN T56) is chosen from measured speed, as for T61 (D-047).
  - The pilot runs the three generators on the same 20 Hindi val questions (a deterministic sample by question hash, so a larger sample starts with the same questions).
  - `generate_answers.py` now writes, per run, `generations.jsonl` (seconds, prompt and answer tokens, why generation stopped) and `summary.json` (totals).
  - The maintainer then picks the cap from the measured seconds per question. Hindi has 282 val and 315 test questions.
  - The cap is fixed in a PR before the full run.
- **Float16 overflow** usually shows as answers with no letter at all ("!!!!"), and sometimes as empty answers or answers cut at the token limit. `summary.json` counts all three. A generator that degenerates in the pilot moves to float32 activations before the full run. That changes its cache identity, so mixed answers are impossible.
- **Disk.** The three downloads total about 39 GB in one session. `scripts/free_model_cache.py` deletes Qwen2.5's cached files before Llama downloads.
- **Outcome (2026-12-16): pilot, cap and the first languages.** Summary `results/m1/t56_pilot.json`, made by `scripts/t56_plan.py` from the three pilot runs.
  - **Pilot** (20 Hindi val questions, Kaggle T4, with D-057's attention fix; no answer was empty or without letters, so no generator moves to float32):
    - Qwen3-4B (float16): 14.1 s per answer (median 11.4, max 34.4); prompts of 8,348 tokens on average, 13,151 at most; 9 of 20 answers refuse; 1 cut at 256 tokens; run `20261216-121810-t56-pilot-qwen3-4b-8b93225d`.
    - Qwen2.5-7B (4-bit): 13.1 s per answer (median 11.3, max 26.8); prompts of 8,369 tokens on average, 13,172 at most; 10 of 20 answers refuse; 0 cut at 256 tokens; run `20261216-124854-t56-pilot-qwen25-7b-e7f9c18c`.
    - Llama-3.1-8B (4-bit): 6.6 s per answer (median 6.4, max 12.2); prompts of 4,730 tokens on average, 7,439 at most; 9 of 20 answers refuse; 0 cut at 256 tokens; run `20261216-125618-t56-pilot-llama31-8b-79eb10b7`.
    - Each run also spent 147–176 s loading, including that model's first download.
    - **Why about half refuse.** The prompt asks for a fixed refusal sentence when the passages lack the answer, and most of the 20 questions give it none: 6 are unanswerable in IndicQA, and of the 14 answerable ones only 9 have the gold answer string in the three passages shown (`answer_in_evidence` in each run's summary). Refusing those is the faithful behaviour (D-029, refusals are their own class). It does mean fewer checkable answers than questions: about half of the 150 per split, if the share holds in other languages, which the full run will show (Claude review on #112).
    - Qwen3-4B ran from commit `49e1e9e`, the other two from `67f1366`: both on the D-057 branch, with the same generation code.
  - **Estimate.** A language's time is its questions × each generator's Hindi seconds per answer × the mean length of its IndicQA passages in Qwen3 tokens relative to Hindi (te 1.83, ml 1.44, ta 1.06, bn 1.00, pa 0.89, mr 0.70, gu 0.60, kn 0.51). This overstates long-prompt languages somewhat, since decoding does not grow with the prompt, and Llama's tokenizer is not Qwen's. All nine languages without a cap: 6,032 questions.
  - **Cap: 150 questions per split per language** (maintainer, 2026-12-16), from the deterministic `--sample` order, so the pilot's questions are among them. All nine: 2,700 questions, about 25.4 GPU-hours. That gives 450 val answers per language for tuning and 450 test answers per language to sample the gold set from (T68).
  - **Order** (maintainer, 2026-12-16). Languages whose prompt is final go first: hi and mr (approved), bn, kn and ml (unreviewed for good, D-037). Session 1: hi, bn, mr (about 7.6 h of generation); session 2: ml, kn (about 5.5 h). gu, pa, ta and te (about 12.3 h) wait for their native-speaker review: a changed template changes the cache key, and their answers would have to be generated again.
  - **Test answers stay private.** `results/runs/` is gitignored. The zip of each session holds test-split answers, which become the gold set, so it is kept out of the public repo (CLAUDE.md §4.4, release plan). Only val-split summaries are committed.

## D-052 · Inter-annotator agreement: what is measured, on which units (2026-12-15, T70, before any annotation)

- **Context.** CLAUDE.md §3 row 12 requires annotator agreement on the gold set, computed by script, as Cohen's κ and/or Krippendorff's α, span-level. The measures are fixed now, before the pilot (T66) and the main annotation (T69), so that no choice is made after seeing the labels. The code is `src/indichallu/eval/agreement.py`.
- **Items.** Agreement is computed on the items both annotators labelled. Items one annotator flagged without labels (guidelines §8) are left out, and their number is reported. The two answers must be identical texts.
- **Response level.** Cohen's κ on the three labels (faithful / hallucinated / refusal), and on hallucinated vs not. Both are reported with the observed agreement and the confusion counts.
- **Span level.** Krippendorff's α (nominal) on two units:
  - **tokens**, the primary unit: the tokeniser of the span metrics (`text.sentseg.tokens`). A token is marked if any of its characters is in a span. Spans are whole words (D-050), so a token is either inside one span or outside all;
  - **non-space characters**, the secondary unit: a space inside a span carries no content.

  On tokens, α is also computed by type (`O`, the four types, `UNTYPED`) and by relation (`O`, conflict, baseless). Every token of the item counts, unmarked ones included. α is used here rather than κ because it extends to a third annotator and to missing values without a new definition.
- **Overlap scores**, so annotator–annotator agreement reads on the same scale as detector–gold results: character F1, token IoU and exact-span F1, defined as in `eval/spans.py`. All three are symmetric, so neither annotator plays "gold".
- **Per language and pooled.** Every measure is reported for each language and for all languages together (CLAUDE.md §3 row 16). Unpaired items are counted within their language.
- **Undefined values** are reported as missing, never as 0 or 1: no item in common, or no variation (for example every token unmarked by both annotators).
- **Checked.** On Krippendorff's worked example (2011, "Computing Krippendorff's Alpha-Reliability", nominal data, 4 coders × 12 units with missing values) the implementation gives α = 0.7434; the paper reports 0.743. On 300 random tables with missing values it matches the `krippendorff` package (installed for this check only, not a dependency) to within 1e-15, and κ matches scikit-learn's `cohen_kappa_score` to within 1e-15.
- **Not decided here:** how agreement is reported in the paper (per language and pooled, with confidence intervals) and the adjudication procedure. Both are left for T70, once the double-annotated set exists.

## D-053 · C3 aligner: training data, candidates, recipe and selection rule (2026-12-15, T63, before any training)

- **Context.** C3 (CLAUDE.md §4.3) fine-tunes the claim–evidence aligner, which is now the off-the-shelf `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`. Its training data did not include te, kn, ml, gu or pa (RESOURCES.md). Everything below is fixed before any training, so that no choice is made after seeing a fine-tuned model's scores. Code: `src/indichallu/data/synth/aligner_pairs.py` and `scripts/build_aligner_data.py`; config `configs/aligner/data.yaml`.
- **Pairs look like inference.** The premise is a window of up to 3 consecutive passage sentences, starting every 2 sentences, as `nli.window_sentences` and `nli.window_stride` in `configs/detection/m1.yaml`. The hypothesis is one sentence. The trainer applies the aligner's normalisation (NFC, IndicNLP, ASCII digits) to both sides, as inference does. Three labels: entailment, neutral, contradiction.
- **Sources.**
  1. **IndicXNLI** (`Divyanshu/indicxnli`, pinned in `configs/data/indicxnli.yaml`; licence below): the "forward" files, with premise and hypothesis in the same language. From train, **3,000 pairs per label per language** (81,000 in all), drawn by a seeded shuffle. The dev files (2,490 pairs per language) are scored for reporting only. A repeat of an earlier premise–hypothesis pair is dropped before sampling: the Tamil dev file has 3,238 rows but 2,489 distinct pairs.
  2. **IndicQA passages**, one triple per sentence into which a NUMERICAL or TEMPORAL error can be injected (D-046):
     - the sentence against a window that contains it: entailment;
     - the injected sentence against the same window: contradiction;
     - the sentence against a window that does not contain it: neutral. The window comes from the same passage ("near-topic") with probability 0.5, otherwise from another passage of the same split ("off-topic", the T65 finding).

     Sentences under 3 tokens are skipped. Measured on the data: about 17,600 train pairs over the nine languages (kn 1,038 to te 2,994) and 6,100 val pairs.
  3. **Translated RAGTruth** (T61, D-047), every language translated when the data is built (hi and mr now). Each response sentence of 3+ tokens is paired with the window of its passages that shares the largest share of its tokens. The label comes from its spans:
     - overlapping a conflict span: contradiction;
     - overlapping only baseless spans: neutral;
     - no span: entailment.

     A sentence overlapping a span by any character takes its label: it states part of the unsupported content, so it is not entailed as a whole. Refusals are skipped. Measured for hi: 2,924 train pairs, 83% entailment and 2.5% contradiction.
- **Rebuilt before training.** Translated RAGTruth exists for hi and mr only so far, so the val pairs of the other seven languages are IndicQA pairs only. The pairs are rebuilt when T61 has translated all nine languages, and training starts from that build; the committed summary records which languages had RAGTruth.
- **Splits.**
  - Train pairs come only from IndicQA train passages, RAGTruth train and IndicXNLI train.
  - Val pairs come from IndicQA val passages and from our RAGTruth val split, which is RAGTruth's own test split (D-047).
  - Our test passages are never read.
  - A passage or response is in one split only, and `check_groups` refuses the build otherwise. It also refuses any IndicQA or RAGTruth premise text present in both splits.
  - RAGTruth splits by question, but two questions can share a passage under different ids (2 passage texts per language between train and val). A val response with a passage that is also a train passage is skipped.
  - An off-topic or near-topic window never contains the sentence it is paired with, since another passage can repeat it.
- **Known noise, not checked by hand.**
  - A near-topic window can restate the sentence, since Wikipedia repeats itself.
  - The best-overlap window for RAGTruth is a heuristic.
  - IndicQA entailments are verbatim copies, so they are easy; paraphrase comes from IndicXNLI and RAGTruth.
  - IndicQA contradictions are single number or date edits.
- **Candidates**, each fine-tuned with the same recipe on the same pairs, smallest first:
  - `google/muril-base-cased`;
  - `ai4bharat/IndicBERTv2-MLM-only`;
  - `jhu-clsp/mmBERT-base`;
  - `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, the current aligner, trained further. This candidate is added here to PLAN T63's list. It separates the effect of our data from the effect of a different backbone;
  - `FacebookAI/xlm-roberta-large`.

  The four backbones get a new 3-way head. mDeBERTa keeps its own head, with labels matched by name.
- **Recipe**, the same for every candidate:
  - 2 epochs, AdamW with linear decay after 10% warm-up, weight decay 0.01;
  - learning rate 2e-5, or 1e-5 for xlm-roberta-large;
  - effective batch 32 (xlm-roberta-large: 16 × 2 accumulation steps);
  - max length 512 tokens, as the aligner at inference, with only the premise truncated;
  - float16 mixed precision, seed 13;
  - the checkpoint at the end of training is kept, with no early stopping, so val decides nothing during training.

  The first candidate's measured time plans the sessions. If all five would not fit in two Kaggle sessions, the maintainer decides which candidate to drop before any score is seen.
- **Selection rule.**
  - **Metric:** the macro mean over the nine languages of the AUROC of P(entailment) for entailment vs the rest, on the **translated RAGTruth val pairs** only.
  - **Why RAGTruth only** (revised 2026-12-16 after review, still before any training). IndicQA val pairs are verbatim copies, single-value edits and windows without the sentence, which lexical containment nearly solves, so candidates could tie on them and the tie rule would pick by size. RAGTruth responses paraphrase their passages, and their labels come from human annotation. If T61 does not reach every language, the macro runs over the languages it reached, and the summary names them.
  - **Why AUROC:** the detector thresholds P(entailment), and the threshold is tuned on val afterwards, so ranking quality matters, not the argmax.
  - **Ties** (equal to 3 decimals) go to the smaller model.
  - **Also reported, but not selected on:**
    - 3-way macro-F1;
    - the AUROC of P(contradiction) for contradiction vs the rest;
    - the same scores per language, per source and per pair kind;
    - IndicXNLI dev accuracy.
  - **Reference row:** the off-the-shelf aligner without fine-tuning, scored on the same pairs.
  - **Contamination of the mDeBERTa rows.** Its model card says it was trained on the XNLI validation set and on multilingual-NLI-26lang-2mil7, which includes machine-translated MNLI. IndicXNLI dev translates XNLI dev, and IndicXNLI train translates MNLI. So IndicXNLI scores of the off-the-shelf aligner and of the mDeBERTa candidate are not held-out results; they are reported with that note, and IndicXNLI dev plays no part in selection.
  - **Scope:** the selected checkpoint is then compared with the off-the-shelf aligner inside the detector, on the val pilots (T64). Those pilots are injected NUMERICAL, TEMPORAL and ENTITY errors, the same kind of edit as the IndicQA training contradictions, so that comparison is **in-distribution** and is reported as such. The headline C3 result is the comparison on the human-annotated natural answers (T71).
- **IndicXNLI licence: conflicting, so the stricter terms apply.** The dataset card's metadata says CC0-1.0, but its "Licensing Information" section says CC BY-NC 4.0, non-commercial research purposes only (CodeRabbit on #102, checked in the card at the pinned revision). The stricter terms are recorded.
  - **Decision (maintainer, 2026-12-16): IndicXNLI is kept.** Our use is non-commercial research, which those terms allow.
  - **Release:** the C3 aligner weights are released under **CC BY-NC 4.0** (T79). The released dataset (T78) leaves out the IndicXNLI pairs, so the rest keeps its own licences (IndicQA CC-BY-4.0, RAGTruth MIT). The code stays Apache-2.0.
  - The current off-the-shelf aligner was itself trained on XNLI, which is CC BY-NC 4.0 as well.
- **Where the data lives.** The built pair files are gitignored, like every processed dataset. Only `results/m1/aligner_data.json` is committed: counts per language, source, label and kind, skip reasons, and each file's SHA-256. The training run checks those hashes before reading the files. The files reach the GPU by upload to a private Kaggle dataset; they are built from public data, but kept private with the C3 checkpoints until release.
- **Found while building.** `inject_numerical` listed every candidate value. A 13-digit number in a Tamil passage made that list exhaust memory, and the Docker engine with it. The value is now drawn as an index into the range. The draw is the same as before for every value and seed tested, so the M0 and M1 pilots are rebuilt unchanged.
- **Trainer (2026-12-16, still before any training).** `src/indichallu/detection/aligner_train.py` and `scripts/train_aligner.py`, config `configs/aligner/train.yaml`. D-053 left these details open; they are fixed here, the same for every candidate:
  - **Batches.** `batch_size` × `grad_accum` must equal the effective batch of 32. The split only sets GPU memory: 16 × 2 for the base models, 8 × 4 for xlm-roberta-large. Batches are cut from length-sorted groups of 50 batches after a seeded shuffle per epoch, so a batch holds pairs of similar length (less padding).
  - **Optimiser.** No weight decay on biases and norm weights; gradient norm clipped at 1.0; warm-up steps = ceil(10% of all optimizer steps). Weights stay float32, with float16 autocast and a gradient scaler on CUDA. The loss of an optimizer step is the mean over its examples, so a short last micro-batch gets no extra weight. A step the gradient scaler skips (inf or NaN gradients) does not advance the schedule, as in the HF Trainer. Each log line records the number of skipped steps and the current scale.
  - **Heads.** A new head is initialised under the seed, with labels named entailment, neutral, contradiction. mDeBERTa keeps its head, with labels matched by name as `HFNLIModel` does. A checkpoint with a classification head whose labels are not NLI labels is refused.
  - **Truncation.** Only the premise is truncated. A hypothesis that alone fills 512 tokens falls back to truncating both sides, and is counted.
  - **Divergence guard** (limits in the config). From 500 optimizer steps on, a run stops if more than 1% of micro-batch losses are not finite, or if the scaler skipped more than 5% of steps. The scaler skips a few steps at the start by design, hence the 500. Both counts are logged either way.
  - **Scoring.** The saved checkpoint is reloaded with the detector's `HFNLIModel`, so val pairs are scored as the detector scores them, including its premise splitting. Every val and IndicXNLI dev pair keeps its probabilities in the run folder.
  - **Where the weights go.** Checkpoints go to `models/aligner/<run_id>/` (gitignored), outside the run folder, so the results zip stays small and the weights stay private (CC BY-NC 4.0, see above). Each file's SHA-256 is recorded in `metrics.json`. Before T64, the selected checkpoint has to be kept somewhere private, since a Kaggle session's files are lost when it ends.
  - **Timing run.** `--time-steps N` trains N steps of MuRIL, saves and scores nothing, and estimates the full time from the steady seconds per step. That is the measurement that plans the sessions.
  - **`select`** applies the rule above to finished candidate runs. It refuses runs that differ in recipe, normalisation, seed or pair files, or that were scored on different languages; only a candidate's model, learning rate and batch split may differ. It records each run's commit, flags whether they all match, and records the unrounded margin of the winner over the runner-up next to the rounded tie rule. The reference run is shown next to the candidates, never ranked.
  - **Reruns are not bit-exact.** The seed fixes the head's initial weights and the batches, but float16 and GPU attention kernels are not deterministic, so a rerun gives slightly different weights and scores.
  - **Checked on CPU before any GPU time** (configs and tokenizers only, no weights; 20,000 sampled train pairs plus all val pairs, 31,494 in all). All five candidates load with the pinned transformers 5.23 and run a forward pass. mDeBERTa's head is kept with labels in our order. The longest pair reached 512 tokens with every tokenizer, but few did: 0.01–0.04% for MuRIL, IndicBERTv2 and XLM-R, 0.10% for mDeBERTa and 0.51% for mmBERT. Mean lengths were 72 (IndicBERTv2), 74 (MuRIL), 95 (XLM-R), 119 (mDeBERTa) and 156 tokens (mmBERT), so mmBERT will be the slowest base model per step. Unknown-token share was at most 0.01%. Normalising those pairs took 52 s on the laptop CPU.

## D-054 · C4 retrieval conditions: what the generator is shown (2026-12-16, T62/T72, before any generation)

- **Context.** C4 (CLAUDE.md §4.3) separates retrieval failures from generation failures by changing only the evidence. The same question goes to the same generator, with the same decoding and the same source-language prompt template. T62 uses these conditions at small scale for natural training hallucinations; T72 uses them for the C4 results. Code: `src/indichallu/generation/conditions.py`, and `scripts/generate_answers.py --condition`.
- **Conditions.** `n` is the generator's `context_passages` (3 for every T56 generator).
  - `natural`: the retriever's top `n` passages, as in T56.
  - `gold_only`: the gold passage alone.
  - `gold_distractors`: the gold passage and the `n − 1` best-ranked other passages. The gold passage goes to a slot drawn uniformly from (seed, question id), so its position in the prompt is not its retrieval rank. The distractors keep their rank order.
  - `distractors_only`: the `n` best-ranked passages other than the gold one, in rank order. This is retrieval failing on a question whose answer is in the corpus.
  - `gold_english`: the gold passage translated into English, alone. The question and the prompt stay in the source language. It is compared with `gold_only`, so the only change is the evidence language. The translator is B5's IndicTrans2 (`configs/detection/b5_translate.yaml`, same cache). It translates sentence by sentence, as it was trained, and the sentences are joined with spaces.
- **Distractors are hard negatives.** They are the passages the retriever ranked highest, not random ones. They are not filtered for the answer: Wikipedia repeats facts, so a distractor can contain the answer, which is also how retrieval fails in practice. For each question, `conditions.jsonl` records whether the gold answer string occurs in the shown passages (NFC substring). That is `None` for unanswerable questions and for `gold_english`, where an Indic answer string cannot occur in English text.
- **Scores are carried forward** (CLAUDE.md §1). Under a C4 condition the retriever ranks the whole corpus, so every shown passage keeps its own score, including a gold passage ranked below the top-k. In the record, `rank` is the position in the prompt, as for natural records, and `is_gold` is kept. `conditions.jsonl` also records the gold passage's rank in the whole corpus, the passage ids shown and the gold passage's slot.
- **What each comparison changes.** `gold_only` vs `gold_english` changes only the evidence language. `gold_only` (one passage) vs `gold_distractors` (`n` passages) changes the context length as well as its content, and the results say so.
- **Run mechanics.** The retriever ranks the whole corpus 64 questions at a time. Each ranking is cut at once to the passages a condition can show, plus the gold passage with its corpus rank and score. Every question's evidence is built before the first generation, so a question that can't be built (no gold passage) stops the run before any GPU time is spent. All gold passages are translated in one request, so IndicTrans2 is loaded once. `summary.json` counts the answer string as shown out of the questions checked; unanswerable questions and `gold_english` are not checked. The generation cache key is the whole prompt, so a question never reuses another condition's answer (tested).
- **Records** carry the new optional `condition` field. Records made before this decision have `None`. In a `gold_english` record the passage text is the English translation (`is_gold` stays true). Claim and span offsets refer to the answer, never the passage, so they are unaffected, but anyone reading those records must not expect a source-language passage. The annotation tool shows only the question, the passages and the answer (D-050), so annotators never see the condition.
- **Labels.** As everywhere in this project, a hallucination is content not supported by the shown passages. A `distractors_only` answer that is true from the model's own knowledge is still unsupported.
- **Same questions under every condition.** `--sample` ranks questions by sha256(seed:question id), so a given seed and sample size give the same questions under each condition. Unanswerable IndicQA questions are kept and flagged (`answerable`).
- **Not fixed here.** Which split, which generators and how many questions per language. T62 fixes them in its PR, after the T56 speed pilot and before generating, as T56 does for its cap. T72 does the same for the test set.

## D-055 · Resource level of each language: Joshi et al. (2020) classes (2026-12-16, T75/C5)

- **Context.** Objective 05 (T75) and C5 (T73) relate results to each language's resource level. D-007 left `resource_level` null until it could be filled from a verified, cited source.
- **Decision.** The taxonomy of Joshi et al. (2020), "The State and Fate of Linguistic Diversity and Inclusion in the NLP World" (ACL 2020, pp. 6282–6293, doi:10.18653/v1/2020.acl-main.560). It places languages in six classes, from 0 (fewest labelled and unlabelled resources) to 5 (English and a few others). The values are read from the authors' released file, `lang2tax.txt`, linked from the paper's project page. That file was retrieved on 2026-12-16; its SHA-256 is recorded in `configs/languages.yaml`. The paper's own text was not consulted for these values.
  - Hindi 4; Bengali 3; Tamil 3; Marathi 2; Punjabi 2; Telugu 1; Kannada 1; Malayalam 1; Gujarati 1.
  - Punjabi as used here (Gurmukhi, India; IndicQA, IndicTrans2 `pan_Guru`) is "eastern punjabi" in the file. "western punjabi" is also class 2, so the choice does not change the value.
- **Checks.** A test pins the nine values and checks the citation in the config. A network test downloads the file again and checks its hash and every value. The loader refuses a class outside 0–5.
- **Caveats** (to be stated in the paper).
  - The classes describe the NLP landscape in 2020, before IndicCorp v2, IndicTrans2, Sangraha and the Indic LLMs. They rank languages; they do not measure what our models saw in training.
  - The scale is coarse and has ties: four languages share class 1, two share class 2, two share class 3. Any correlation with resource level uses a rank statistic that handles ties (e.g. Spearman, or Kendall's tau-b). With nine languages it is reported as descriptive, not as a significance claim.
- **Not done.** No continuous measure (corpus size, Wikipedia size, tokenizer fertility) was added. If T75 needs one, it gets its own decision and source.

## D-056 · C5 cross-lingual transfer: two arms of the same size, compared per language (2026-12-16, T73, before any training)

- **Context.** C5 (CLAUDE.md §4.3) asks how well an aligner trained on Hindi only works on the other eight languages, and whether the drop follows resource level (D-055). Training on Hindi only also means training on fewer pairs: in the committed build Hindi has 14,441 of 104,530 train pairs (9,000 IndicXNLI, 2,517 IndicQA, 2,924 RAGTruth). Comparing a Hindi-only model with the T63 model trained on every language would mix the language effect with a 7× difference in data. Everything below is fixed before any training. Code: `c5_train_indices` and `paired_gap` in `src/indichallu/detection/aligner_train.py`; `scripts/train_aligner.py train --c5-arm` and `c5-summary`; config `configs/aligner/train.yaml` (`c5`).
- **Two arms, the same backbone and recipe.**
  - The backbone is the candidate T63 selected (D-053). The script refuses any other candidate, and refuses a selection made with other pair files.
  - The recipe is D-053's, unchanged: 2 epochs, the same learning rate and batches, seed 13. No arm is tuned or selected on val, so the val scores of both arms are free of selection bias.
  - **`source-only`:** every Hindi train pair.
  - **`size-matched`:** for each (source, kind, label), as many pairs as `source-only` has, drawn uniformly by a seeded sample from the train pairs of all nine languages (Hindi included). The two arms then have the same number of pairs, the same share of IndicXNLI, IndicQA and RAGTruth, the same injected-error kinds and the same label balance. They differ only in the languages the pairs are in. About 1/9 of the `size-matched` pairs are Hindi, so the gap measures replacing a language's share of a nine-language sample with Hindi pairs; against an arm without any Hindi it would be larger, so it is a lower bound on what the other languages' pairs are worth (Claude review on #109).
  - The pairs are those of the rebuild that T63 trains on (after T61 reaches every language), so `size-matched` draws RAGTruth pairs from every language.
- **Measure.** The gap for a language is AUROC of P(entailment), entailment vs the rest, of `size-matched` minus that of `source-only`, on the same val pairs. A positive gap is what that language loses when its pairs are replaced by Hindi pairs.
  - **Primary:** the translated-RAGTruth val pairs, as D-053's selection metric, per target language (the eight languages other than Hindi), and their mean.
  - **Also reported:** the same gap on the IndicQA val pairs and on IndicXNLI dev, and for Hindi itself, as an in-language check, not a transfer result.
  - **Uncertainty:** a 95% percentile interval from 2,000 paired bootstrap resamples of whole groups (a passage, a response or an IndicXNLI premise), since the pairs of one group are not independent. Both arms are scored on the same resample. A resample with one class only is dropped and counted; if more than 1% are dropped, no interval is given for that row.
  - **Resource level:** Kendall's tau-b between the Joshi et al. class (D-055) and the primary gap over the target languages. It is descriptive only: eight languages at most, with ties, and no p-value is reported. The paper reports it with its n and makes no claim on it.
- **Not done here.**
  - No arm trained on one target language alone, so a language's in-language ceiling is not measured. `size-matched` holds about 1/9 of its pairs per language, so it is the multilingual reference at equal size, not the ceiling.
  - Val only. The detector-level C5 numbers on the synthetic test sets come with the one test run (T71), with the `source-only` checkpoint swapped in as the aligner.
- **Weights.** Both checkpoints stay private with the other C3 checkpoints (CC BY-NC 4.0, D-053) and are not released unless the paper needs them.

## D-057 · Attention kernel on the T4: repeat the key/value heads before SDPA (2026-12-16, T56/T58/T59)

- **What broke.** The T56 speed pilot on the Kaggle T4 failed on its first generator, Qwen3-4B in float16 (`m0_hf`), before any answer: `torch.OutOfMemoryError` in `scaled_dot_product_attention`, trying to allocate 8.16 GiB with 11.01 GB already in use, of 14.56 GiB. The prompts are long: Qwen's tokenizer spends about one token per Devanagari character, and one real three-passage Hindi prompt measured 9,913 tokens (D-023).
- **Why.** For one unpadded prompt there is no attention mask, and transformers 5.23 then calls PyTorch's SDPA with `enable_gqa=True`, since Qwen3 uses grouped-query attention (32 query heads, 8 key/value heads). PyTorch serves `enable_gqa` with its flash kernel, which needs compute capability 8.0 (the T4 is 7.5), or with its math kernel. The math kernel builds the full heads × L × L attention matrix: 32 × L² float16 values is 8.16 GiB at L ≈ 11,700 tokens. The memory-efficient kernel, which never builds that matrix, runs on the T4 but does not take `enable_gqa`.
- **Fix.** On a CUDA GPU below compute capability 8.0, the HF backend makes transformers repeat the key/value heads itself (`repeat_kv_heads_before_sdpa` in `src/indichallu/generation/backends.py`). SDPA then gets as many key/value heads as query heads, and no `enable_gqa`, so it can take the memory-efficient kernel. The switch replaces transformers' `use_gqa_in_sdpa` check for the whole process. That is safe there, since on such a GPU `enable_gqa` always means the math kernel. If a transformers update removes that check, the backend stops with an error instead of running out of memory again.
- **What changes in the results.** The attention is the same computation; only the kernel differs, so outputs can differ in the last float16 bits, as between any two GPUs. Nothing has been generated with the HF backend yet, so no earlier result changes. M0's answers came from Ollama, which does not use this code. The T56, B3 (judge) and B4 (teacher-forced generator) runs record `sdpa_repeat_kv`.
- **Checked on CPU.** A tiny Qwen3 with grouped-query attention, one unpadded prompt: before the switch, SDPA is called with 2 key/value heads and `enable_gqa=True`. After it, SDPA gets 4 and no `enable_gqa`, and the logits are unchanged. The kernel choice and the memory are only checked on the T4 itself: the rerun of the pilot.
- **Checked on the T4 (16 Dec, pilot rerun from this branch).** Qwen3-4B float16 answered all 20 Hindi val questions with `sdpa_repeat_kv: true`: prompts of 8,348 tokens on average and 13,151 at most, 14.1 s per answer on average.
- **Second failure in that rerun: the 4-bit generators could not find bitsandbytes.** The next command (Qwen2.5-7B, 4-bit) stopped while loading: transformers found no `bitsandbytes` on the path of the interpreter that ran the command. Kaggle runs the cells of the user's saved copy of the notebook; only the code comes from the clone. Two causes fit, and the run does not tell them apart:
  - a saved copy older than the `gpu` extra (15 Dec, T58), whose install cell never installs `bitsandbytes`; that copy installed the package itself (the traceback shows `indichallu` imported from the clone), so this is the likelier cause;
  - commands run through the shell as `python`, which need not be the interpreter pip installed into.

  The runner now runs a command that starts with `python` under the kernel's interpreter, and the install cell checks that this interpreter imports `accelerate` and `bitsandbytes`, so a missing package stops the session before any GPU time. Both changes reach Kaggle only through a fresh copy of the notebook.

## D-058 · Gold sample: 300 answers per language, stratified, 20% double-annotated (2026-12-16, T68, before any test answer existed)

- **Context.** The gold test set (C1) is human labels on natural answers to **test** questions in Hindi and Marathi (PLAN T68–T70). T56 gives each language 450 test answers: 150 questions × three generators. Sizes and sampling are fixed now, while the T56 session that makes the first test answers is still running, so nothing about the sample is chosen after seeing an answer.
- **Size: 300 answers per language** (maintainer, 2026-12-16), 100 from each generator. Of the three options offered (200, 300, all 450), 300 keeps the annotation (360 labels per language with the second pass) inside the T69 window (1–21 Feb) while giving per-language detection metrics a usable number of hallucinated answers. Per-type numbers on the gold set will be thin; the paper says so and reports them with intervals.
- **Stratified by generator and by whether the gold passage was shown** (PLAN T68). Equal shares per generator; within a generator, gold shown or not in proportion to how often it happened (largest remainder). Proportional, not equal, allocation keeps the natural mix of retrieval successes and failures, so the gold set's hallucination rate is an estimate of the generator's real one. Inside each stratum the answers are ranked by sha256 of the seed (68), the language, the generator and the question id, so the same runs give the same sample. Empty answers are left out (nothing to label) and counted.
- **Double annotation: 20%, rounded up (60 per language), drawn with the same stratification.** Two team members annotate each language (maintainer, 2026-12-16; pseudonyms only, D-050). The other 240 alternate between the two within each stratum, so each labels 180 items (60 shared, 120 alone) with the same mix of generators and retrieval outcomes. Only runs from committed code (`--require-clean`) are accepted. Agreement (D-052) is computed on the shared 60.
- **Exactly the three T56 generators** (`generators` in the config). A missing or extra run stops the sampler instead of moving its share to the others.
- **Blind, in the files too.** Items get new ids (`hi-g001` …) in a shuffled order, so neither the id nor the position says which generator or question an item came from (guidelines §2, D-050). The annotators' item files are blind in themselves, since an annotator may open one: the generator is a placeholder (the decoding, the same for all three, is kept), no passage is marked gold, and `answerable` is unset. The unblinded records (`gold-<lang>.jsonl`) and the key that maps items back stay with the maintainer; T70 joins the labels to the unblinded records.
- **Private, and one sample per folder.** Item files and the key go to `data/annotations/` (git-ignored) and the team's private storage, never the public repo, until the release (C1). Each file is written through a temporary file and a rename, the key last. Running the sampler again on the same runs changes nothing. A different sample refuses to overwrite the files, because saved labels point at the item ids, and it is also refused while the tool's label files for the old sample are in the folder, since the tool would match their saves to new items by id and answer text.
- **The T66 guideline pilot uses val answers**, never test ones, so the pilot's 20 items cannot overlap the gold set and their discussion cannot shape the labels of gold items.
- **Code.** `scripts/sample_gold.py` with `configs/annotation/gold.yaml`; `tests/test_sample_gold.py` checks the strata, the double share, the equal set sizes, determinism, that the annotation tool loads the item files, and that the committed config holds the numbers above.

## D-059 · T62 labels: the B3 judge in the annotator's place, by the annotation rules (2026-12-16, T62, before any T62 generation)

- **Context.** T62 makes natural hallucinations for training: generator answers to **train** questions under degraded retrieval (the C4 conditions, D-054), labelled automatically by the B3 judge (D-048), with a human-checked sample to measure how often the judge is right (CLAUDE.md §4.4). This entry fixes how a judge reply becomes a label. The sizes (languages, generators, conditions, questions) are fixed in a later PR from the judge's measured speed on the T4: the first B3 run has not happened yet, and the Kaggle quota is shared with T56, T61 and T63.
- **Same rules as the human annotators** (`docs/annotation_guidelines.md`, D-049, D-050), so the auto-labels and the gold labels mean the same thing:
  - An answer whose every sentence is a refusal (`configs/refusals.yaml`) is labelled `refusal` without asking the judge.
  - Otherwise the judge sees exactly what the generator was shown (the record's passages), the question and the answer, with B3's prompt and parser unchanged. `NO` gives `faithful`. `YES` gives `hallucinated`, with the judge's copied spans located in the original answer (B3's `locate`) and widened to whole words by the annotation tool's `snap`.
  - No span touches a refusal sentence (guidelines §3). Refusal sentences are excluded from the search, so a later occurrence of the same words outside them is still found; a span that would cross into one is dropped. A span line with no word in it (a lone danda) is skipped and counted.
  - Spans are untyped and their relation (conflict or baseless) is unknown, like translated RAGTruth's types (D-047). They count only in the all-spans rows.
- **Dropped, never guessed.** An empty answer, a reply without a readable verdict, and a `YES` whose spans match nothing in the answer are left out and counted by reason. B3 as a baseline handles the last two differently (a first-token fallback; one span over the whole answer), because a baseline must answer every item. Training labels need a verdict the judge actually gave and a located span.
- **Train questions only.** The script refuses val and test runs: val tunes thresholds and test is the C4 result (T72) and the gold set (T68). The labelled record's id is `<question id>-<generator>-<condition>`, so one question's answers under several generators and conditions stay apart.
- **The judge is also a baseline.** B3 is evaluated against the human gold labels (T71), never against its own T62 labels. These labels go into the released synthetic training set (C1). They are not in the C3 aligner's training data, which D-053 fixed before this. Any later use for training must say that the labels come from B3.
- **Recorded per run** (`summary.json`): labels per generator and condition, drops by reason, the judge's parsing counts (unlocated lines, replies cut at 256 tokens, low first-token mass), cache hits, seconds per judged answer over fresh replies only (none if every reply came from the cache, so a rerun never passes for a speed measurement) and peak GPU memory. Every reply is kept (`judge_replies.jsonl`), marked if cached.
- **Code.** `scripts/label_natural.py`; `tests/test_label_natural.py` checks each rule with a scripted judge: located whole-word spans, faithful, full and partial refusals, the three drop reasons, the counts across runs, and the refusal of val and test runs.

## D-060 · T56 out of memory on a long Bengali prompt: free the embedder, use both T4s (2026-12-17, T56)

- **What broke.** T56 session 1 (16 Dec, Kaggle, GPU T4 x2) completed three Qwen3-4B runs: hi val, hi test and bn val, 150 answers each, with no empty answers. The fourth, bn test, stopped at question 118 with `torch.OutOfMemoryError` in the MLP of the prefill. It tried to allocate 366 MiB on GPU 0, which had 14.34 GiB in use: 12.95 GiB allocated by PyTorch and 1.26 GiB reserved but unusable. The runner packaged the finished runs and stopped the session after about 2.1 h.
- **Why.** Three things together, all on GPU 0 alone:
  - the generator in float16, about 8 GB;
  - a long prompt. The longest prompts so far had 16,912 tokens (hi test), and the failing allocation fits a prompt of about 20,000;
  - the retriever's embedder (`bge-m3`, sentence-transformers on CUDA), about 2 GB, still loaded after the last ranking, because the script kept the retriever until the end of the run.

  The second T4 was idle the whole time: the backend placed every model on device 0.
- **Fixes**, none of which changes an answer:
  - `generate_answers.py` frees the embedder once every question is ranked, before the generator loads (`Retriever.release`). A test checks the order.
  - The T56 generators and the B3 judge set `device: balanced`. On more than one visible GPU, the layers are spread evenly over them (`device_map="balanced"`). Each layer runs whole on one GPU, with the same kernels and dtype, so the answer is the one a single GPU would give. With one GPU, placement is unchanged. `device` is not part of a generation's cache key.
  - The runner sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for every command, so freed memory is not left in fragments that a long prompt cannot use.
- **Kept, not rerun.** The three completed runs come from the same code and configs, under the same cache key, and from the same greedy decoding. Their answers are what the fixed code would give, so they stay. The bn test run starts again from its first question; the session's cache was lost with the session.
- **Still unmeasured.** The fix is checked on CPU (placement and release, with stand-ins). The rest of session 1 on the T4 x2 is the check on the GPU: every run records `sdpa_repeat_kv`, and its speed is compared with the pilot's.

## D-061 · Evidence-overlap guard on natural answers: threshold 0.50, switched on in T64 (2026-12-17, T65, after reading the val numbers)

- **Context:** D-038 kept the guard off (`overlap: 0`) until its cost on natural, paraphrased answers was measured, and said the threshold would then be re-chosen by the same rule. T56 session 1 gave 9 val runs (hi, bn, mr; Qwen3-4B, Qwen2.5-7B, Llama-3.1-8B; 150 questions each).
- **Measured** (`scripts/measure_guard_natural.py`, `results/m1/guard_natural.json`; val answers only, no GPU, no NLI): IDF from the language's train passages (149-156 per language); claims from `decompose`, refusal sentences dropped as in the detector.
  - Of 1,350 answers, 364 are refusals (not scored); 986 are scored (hi 304, bn 324, mr 358).
  - **Off-topic copy of each scored answer** (another question's passages, none shared): flagged 96.1% at 0.50 (hi 97.4, bn 94.1, mr 96.9).
  - **Natural answers flagged at 0.50:** 8.1% of all 986. By whether the gold answer text is in a passage the generator was shown (`answer_in_evidence`): **true, 735 answers: 2.9%**; false, 43: 25.6%; unknown (no gold answer, or not checked), 208: 23.1%.
  - **Rule from D-038** (best balanced accuracy, ties to the lowest), with the proxy "gold answer text is in the shown passages" as the faithful side: **0.50 pooled** (balanced accuracy 0.966). Per language: bn 0.60, hi 0.50, mr 0.45, but the curve is flat there (pooled 0.962-0.966 for 0.45-0.60; per language, 0.50 gives 0.967, 0.968 and 0.964).
- **What the flagged faithful-proxy answers are.** All 21 (hi 9, mr 10, bn 2) were listed. I read the Hindi and Marathi ones: 10 of those 19 are hedges such as "the passages do not say who ..." or "so the answer cannot be given". They are not claims about the evidence, and the refusal patterns (`configs/refusals.yaml`, D-029) do not match them; the guard is right that the passages do not back them. The rest are fragments and paraphrases with a word the passages do not contain. I did not read the 2 Bengali ones.
- **Decision:**
  - One threshold for all languages, **0.50**. Per-language values differ by at most 0.1 on curves this flat, from 304 (hi), 324 (bn) and 358 (mr) scored answers, pooled over the three generators.
  - The guard stays off in the configs for now and is **switched on in T64**, when the val results are produced again, so that every val number comes from one configuration. The demo gets it with T80 (it needs the train IDF).
  - The threshold is tuned on val natural answers only. The gold set (T70) is where it is checked against human labels.
- **Limits, stated with every number:**
  - The proxy is not a label. An answer whose gold text is in the passages can still contain an invented sentence, and the 2.9% cost may be too low or too high. Only human labels settle it.
  - "unknown" mixes unanswerable questions (where a long answer is likely invented) with answers not checked, so its 23.1% is not a hit rate.
  - Each IDF table comes from about 150 passages; rare words get high weight.
  - The refusal patterns were written for the template's fixed sentence and marked provisional until real generations were read (D-041). These generations show the gap; widening the patterns is a separate change with a native speaker per language.

![Evidence-overlap guard threshold trade-off](figures/guard_threshold.png)

*Figure: Fraction of off-topic and proxy-faithful answers flagged at each
overlap threshold, generated from `results/m1/guard_natural.json`.
The dashed vertical line marks the chosen threshold. For proxy-faithful
answers, "gold text is in the shown passages" is a stand-in for
"faithful", not a human label.*

## D-062 · Malayalam answers need a 512-token budget (2026-12-18, T56, after session 2)

- **What was seen.** T56 session 2 (Kaggle, T4 x2, commit cd539a4) gave 12 runs; none failed or was empty. Malayalam answers were cut at the fixed 256-token limit (D-051), in the middle of a word or letter:
  - Qwen2.5-7B: 74 of 150 val and 72 of 150 test answers cut;
  - Llama-3.1-8B: 13 and 18 of 150;
  - Qwen3-4B: 3 and 6 of 150;
  - Kannada, same generators: 4-19 of 150 per run; Hindi, Bengali and Marathi: at most 6 per run (session 1 and the pilot).
- **Why.** Malayalam writes about 1.1 characters per token on these tokenizers: the cut answers I looked at were 158-195 characters long when they hit 256 tokens.. One token budget for every language therefore treats Malayalam unfairly, and an answer cut inside a letter gives the detector and the annotators a broken last claim. Qwen2.5-7B also repeats itself in some of its long Malayalam answers.
- **Decision.**
  - `max_new_tokens_by_lang: {ml: 512}` in `m0_hf`, `qwen25_7b` and `llama31_8b`. `GeneratorConfig.for_language` applies it, `generate_answers.py` calls it, and the record's `generator.decoding.max_new_tokens` says 512 for those answers.
  - Everything else is unchanged: other languages keep 256, temperature 0, and every other language's cache key. The budget is in the cache key (decoding is part of the identity), so a Malayalam answer made at 256 is never reused as one made at 512.
  - All three generators are rerun on Malayalam val and test, so the generators stay comparable. This costs a full regeneration (all 150 questions per run, not only the cut ones), about 7 h on the T4 x2: the six 256-token Malayalam runs took 6.3 h. The earlier estimate of 2-3 extra hours was wrong, because the cache cannot reuse the old answers.
  - The six 256-token Malayalam runs are set aside (`results/runs/_superseded_256/`, not deleted) and are not used for any number. Kannada session-2 runs stay.
- **Also for gu, pa, ta, te.** Their budget is decided when their prompts are reviewed and their runs are added: a short pilot of the answer length per token for each script, then the same mechanism.
- **Limits.** 512 may still cut a few Malayalam answers (the `cut_at_max_new_tokens` count in each summary tells). Kannada's cut answers (up to 19 of 150) are kept at 256 for now; the count is reported with its results.

## D-063 · Refusal patterns widened on T56's val answers (2026-12-18, T45/T56)

- **Why.** The patterns in `configs/refusals.yaml` were written for each template's fixed refusal sentence and marked provisional "until T56's generations are checked". The guard measurement (D-061) found hedges they do not match: 10 of the 19 hi and mr flagged faithful-proxy answers that were read were hedges. Models write their own refusals: "…इसका कोई जिक्र नहीं है", "अतः उत्तर नहीं दिया जा सकता", "त्यामुळे उत्तर नाही", "প্রদত্ত অনুচ্ছেদগুলিতে X নেই". An unmatched hedge is scored as claims, so it is counted as an unsupported answer.
- **What was done.** For hi, mr, bn and kn (the languages with T56 val answers), I listed the val sentences with a negation and a reference to the answer or the passages that the patterns did not match, wrote patterns for them, and **every sentence the new patterns match** on the val answers was read. None was a factual claim. The matched sentences that tests need are in `tests/detection/test_refusal_natural.py`, with the near-misses that must stay claims.
- **Design.**
  - Only "in the passages" counts (the locative: अनुच्छेदों में, उताऱ्यांमध्ये, অনুচ্ছেদগুলিতে, ಪ್ಯಾರಾಗಳಲ್ಲಿ), never "according to the passages", as in D-029 and #63. The conclusion sentences ("अतः…", "त्यामुळे…") are anchored at the start of the sentence. Articles of a constitution ("संविधान के अनुच्छेदों में…") are excluded.
  - The patterns look for what is missing, not for any negation (review of #127). "नहीं है" and "नाही" also mean "is not", so "…अनुच्छेदों में मुंबई … राजधानी नहीं है" stays a claim. "उत्तर" also means "north", so only listed words may stand between it and the negation. Bengali "নেই" and Kannada "ಇಲ್ಲ" mostly mean "does not exist", so those patterns stay broad; the native review should look at this first.
  - A sentence with a contrast word after other text ("…, लेकिन … नहीं है", "…, परंतु …") is **not** matched by the added patterns. It has a factual half, and treating it as a refusal would drop that claim before scoring, which can hide a hallucination.
  - A bare absence statement that does not name the passages ("तापमान का उल्लेख नहीं किया गया है") is also left as a claim. A first draft matched it, and it also matched the repo's own test sentence about "अनुच्छेद 370", so that pattern was dropped.
- **Left as it was.** The older patterns are unchanged and have no contrast check, so they can still take a mixed sentence as a refusal.
- **Not done.**
  - ml, gu, pa, ta, te: ml has only 256-token val answers set aside (D-062, rerun pending), the others have no generations. Their patterns stay as they are until their runs are checked.
  - The added mr, bn and kn patterns have not been read by a native speaker; they rest on 1 to 20 real sentences each. Each must be checked as "this sentence says the passages do not contain the answer". The Hindi ones need the maintainer's read too.
  - No rate of wrongly matched real answers is claimed. That needs the gold set (T70), where refusal sentences are labelled.
- **Effect on earlier numbers.** `results/m1/guard_natural.json` (D-061) was measured with the old patterns. More answers are now refusals and are not scored, so its counts will change slightly. It is not regenerated here; T64 reruns the val results with the patterns and the guard together.

## D-064 · First GPU run of B3 and B4: free the memory first, then a smoke run (2026-12-18, T58/T59, before the run)

- **Why.** B3 (Gemma 3 12B judge) and B4 (generator uncertainty) have never run on a GPU. Reading `run_val_eval.py` before spending quota on them showed the cause of D-060 again: the retriever's embedder stayed loaded for the whole run. With `bge-m3` that is about 2 GB on GPU 0, under an 8 GB generator and then the judge. The two baselines also run last, and the summary is written at the end, so a crash there would lose every system's numbers.
- **Memory.** The embedder is released after retrieval, before any other model loads, and the NLI model before the judge loads. No score changes: both are finished with by then.
- **Smoke run.** `--smoke N` runs every requested system on about N pilot records, at least 10, and stops. It takes the records with the **longest evidence**, because a long prompt is what ran T56 out of memory, with one question per gold passage so that the folds and the off-topic pairing still work. It writes only its run folder, named `m1-val-smoke` and labelled "not a result", and never touches `results/m1`. The notebook runs it before the full command, which then starts only if it passed.
- **Measured for planning.** B3 and B4 record seconds per record and the longest prompt, and their peak memory for **each** GPU, in GiB. Before, only GPU 0 was read, which misses half of a model spread over two T4s. T62's sample size is set from the judge's speed. In a smoke run the speed is an upper estimate, since its prompts are the longest.
- **Checked on CPU** with the real Hindi val data, `multilingual-e5-small`, the NLI model and the guard. B2 to B5 were not part of that check; B3 and B4 on the T4 are what the smoke run is for.

## D-065 · Val results over several languages: pooled from the stored records, only from one setup (2026-12-18, T64, before any second language was run)

- **Why.** `run_val_eval.py` evaluates one language per run and writes `results/m1/val_<lang>.json`. Nothing combined them, and the README read only the Hindi file. The deck promises every metric per language **and** pooled, with the macro average and the worst language.
- **Decision.** `scripts/pool_val.py` combines every `val_<lang>.json` into `results/m1/val_pooled.json`, and `make_tables.py` shows it as "All languages (val)" in the README. The block stays empty until two languages have results. No model runs and nothing is tuned.
  - **Pooled** metrics are computed from the decided records of all languages together (`results/runs/<run_id>/<system>.val.*.jsonl`). AUROC and span scores cannot be rebuilt from the per-language averages.
  - **Thresholds stay per language**: each record keeps the decision made with the thresholds of its own language's cross-validation (D-032). No threshold is tuned on the pooled data.
  - **Only one setup is pooled**: seed, number of evidence passages, protocol (M1 only), folds, dataset revision, the embedder, NLI and NER models, and the content of the detection config must be the same in every language, and no run may have uncommitted changes. A baseline must also have the same config, models, generator and zero-shot threshold in every language that ran it. `run_val_eval.py` now stores the content of its detection configs in `meta.json` for this, so runs made before D-065 cannot be pooled and are run again (review of #135). The NLI device may differ. The commits may differ too, because the languages need several GPU sessions; the README lists them.
  - **The records are checked**: the run folder must hold the same summary as `val_<lang>.json`, and the metrics recomputed from its records must equal it, so a wrong run folder stops the script.
  - **The README follows the current runs**: `make_tables.py` (and its `--check` in CI) fails if a `val_<lang>.json` was changed, replaced or added after the pooling (compared by hash), and empties the block if `val_pooled.json` is removed.
- **A system that ran in some languages only** is kept, with its number of languages. Its macro average covers fewer languages, and the README then says that the row cannot be compared with the others.
- **Limits.**
  - The run folders are not in git, so pooling needs each run's zip unpacked on the machine. The folder of the current Hindi result (run `20261213-082113-m1-val-25a0d69a`) is not on the laptop; T64 runs Hindi again with `bge-m3` anyway.
  - Pooled AUROC mixes scores of languages whose scales may differ, so read it with the macro value next to it.
  - Commits are listed, not compared. Configs and models are, but a change in the code that affects scores is not noticed: whoever runs the sessions checks that.
- **Checked** on three stored Hindi runs (4, 5 and 18 Dec): the recomputed metrics of all their systems, B2 and the off-topic set included, equal the stored ones.

## D-066 · Guideline pilot: 20 val answers per language with a fixed mix (2026-12-18, T66, before any item was drawn)

- **Context.** D-049 asks for a pilot of 20 answers by two annotators before the guidelines are final, and D-058 says they must be val answers. Its preconditions are met: native speakers checked the Hindi and Marathi examples, and the error types were compared with Multi-Hall-SA. How the 20 are chosen was still open.
- **20 answers in each gold language** (hi, mr), both annotators on the same items. Each language has its own pair of annotators (D-058) and its own wording problems, so one shared pilot would leave one language untested.
- **A fixed mix, not a natural one** (`configs/annotation/pilot.yaml`): 3 refusals, 8 answers given although the passages shown had no gold answer, 9 answers with the gold passage shown. On the hi and mr val runs, 19 to 58 of 150 answers per run are full refusals and only 15 to 49 are answers without a gold answer in the passages, so a natural mix would spend much of the pilot on refusals, which the rules make easy. The kinds come from the refusal patterns and the retrieval flags, never from a detector's output or a judge's label.
- **So the pilot measures nothing.** Its agreement and its share of hallucinated answers are not estimates and are not reported.
- **No question twice; the three generators take turns** (7, 7 and 6 items). The order is a sha256 ranking (seed 66). The files are blind, private and never overwritten, with the code of the gold sampler.
- **The comparison is a script.** `scripts/compare_annotations.py` writes every item the two label differently, flagged or wrote a note on (a note may ask about an unclear rule although the labels agree), with both labelings, the passages and space for the cause, and the D-052 agreement. T70's adjudication can start from the same sheet.
- **Versions.** v0.2 is the checked draft the pilot uses, v1.0 the revision after it, as in PLAN T66 (§10 of the guidelines had called the revision v0.2).
- **Limit.** 20 items per language cannot show rare problems. Rules for cases that first appear in the main annotation are decided through flagged items (guidelines §8).

## D-067 · Marathi refusal patterns: the native speaker's missed forms, and three holes closed (2026-12-19, T45)

- **Context.** In #129 a native speaker agreed with every Marathi sentence of D-063 and gave eight more natural refusals. The patterns missed five of them: "…माहितीवरून या प्रश्नाचे उत्तर सांगता येत नाही", "…यासंबंधी पुरेशी माहिती दिलेली नाही", "…उत्तर दिलेल्या उताऱ्यांमध्ये सापडत नाही", "…उताऱ्यांवरून निश्चित उत्तर देता येत नाही", "…मजकुरात या प्रश्नाचे उत्तर उपलब्ध नाही".
- **Decision.** New patterns for these forms. A pattern that is too loose hides a hallucination, so they list what may occur instead of what may not (a first version with forbidden words let "सरकारने … माहिती दिलेली नाही", the government gave no information, through; review of #141):
  - The two "answer" patterns cover the whole sentence and list every word.
  - The "information" pattern allows a topic ("ताजमहालाच्या उंचीबद्दल"): one word with बद्दल, विषयी, बाबत or संबंधी, and only genitives (…च्या) before it. Nobody who gave or got the information fits in.
  - "या प्रश्नाचे निश्चित उत्तर नाही" names no passages and may be about the question itself, so it stays a claim.
- **Holes in D-063 closed.** Its pattern "उताऱ्यांमध्ये … नाही" allowed any words before some of its endings, so these facts were taken as refusals:
  - "…गांधींना नोबेल पारितोषिक दिलेले नाही" (was not given the prize). "दिलेले नाही" now has its own pattern: a listed item (उत्तर, नाव, वर्ष, कारण, ठिकाण, …स्थान) with only genitives before it.
  - "…राजाने प्रधानाला सांगितले नाही" (the king did not tell the minister). "सांगितले नाही" now has to follow the passages directly, with at most काहीही in between.
  - "…राजाला कोणताही मुलगा नाही" (the king has no son). "कोणताही X नाही" now needs a listed X (उत्तर, माहिती, उल्लेख, संदर्भ, तपशील, नाव, साल, वर्ष, तारीख).
- **Checked** by comparing the old and new patterns on real Marathi text: the T56 val answers of the three generators (515 sentences, 120 matches before and after, the same ones), the IndicQA passages (4,673 sentences) and the translated RAGTruth train and val answers (5,966 sentences), with no match before or after in the last two. Test answers were not read.
- **What this means.** The val answers contain none of the five forms, so no val number changes. The patterns are for other generators and for answers not seen yet. The near-misses were not written by a native speaker, so one should read them in the PR.
- **Known limits.**
  - Some real refusals are missed on purpose, such as "…हे युद्ध कधी झाले हे दिलेले नाही". They are scored as claims.
  - Two older patterns, the first one (D-029) and "उताऱ्यांमध्ये … नाही" (D-063), still allow any words before उत्तर, माहिती, उल्लेख or स्पष्ट. So a sentence about a person ("…शेतकऱ्यांना माहिती नाही", the farmers do not know) or one that joins a fact to a refusal ("उताऱ्यांमध्ये ताजमहाल आग्र्यात आहे आणि त्याच्या उंचीबद्दल उल्लेख नाही") is still dropped as a refusal. D-063 blocks only contrast words such as पण.
  - Blocking a comma or "आणि" there is not a fix: the real val refusal "…केंद्रीय कायदा आणि न्याय मंत्री कोण होते, हे स्पष्टपणे म्हणजे नाही" has both. These two patterns carry 111 of the 120 val matches, so they are changed only with the gold labels (T70), which show how often this happens.

## D-068 · The paper draft lives in a private repository (2026-12-19, T77)

- **Context.** CLAUDE.md §4.5 and §5 put the paper in `paper/` of this repo, which is public. The draft holds test-set findings and the gold-set description, which stay private until the preprint. That privacy rule was agreed with the maintainer on 14 Dec and is written down here for the first time: the gold test set, annotator details, test-set results, the C3 checkpoints and the paper draft stay private until the preprint (test answers also in D-058, checkpoints in D-053). The plan has the writing start in February.
- **Decision.** The draft is in a separate **private** repository, `YousufFFFF/indic-rag-hallu-paper`. This repo has no `paper/` folder; `paper/` is gitignored so that a local clone of the paper repo can sit there without being committed by accident.
- **How numbers get in.** Every table and figure is still produced by a script from `results/`. The scripts stay in this repo and will write LaTeX tables and figures into a folder given on the command line, the paper repo's `generated/`, with a `generated/PROVENANCE.json` holding the commit hash of this repo and the inputs that made them, so the link is checkable. Nobody types a number into the draft. The script is written when there are results to export (T76, T77).
- **Reproducibility limit.** `results/runs/` is gitignored (test answers stay private), so a reader of the paper repo cannot regenerate the numbers from the public repo alone. Regeneration needs the private run folders, or the released dataset after the release.
- **What stays here.** `docs/related_work.md` is public. The verified references will be in `docs/refs.bib` (issue #130, not written yet); the paper repo copies that file once it exists.
- **Access.** Co-authors who write are added to the paper repo by the maintainer.
- **Release.** The paper repo itself stays private, because its history holds every draft. The final source goes to the preprint and, if wanted, into a new public repository, after checking the venue's rules on anonymity and code links.
- **Consequence.** Review of the draft happens there, not in PRs here.

## D-069 · A piece of an answer with no letter or digit is not a claim (2026-12-19, T53)

- **Found.** Reading how the rules of D-044 cut the real val answers (hi 312, mr 358, bn 305, kn 346 distinct answers), two Hindi answers ended in a sentence-final `।` followed by a closing quotation mark, and the quotation mark alone became a claim (`"`). It has no word, so no passage can entail it; it would be scored as UNSUPPORTED and make a correct answer count as hallucinated. No other language had such a claim.
- **Decision.** `decompose` drops a piece that holds no letter, combining mark or number (Unicode categories L, M, N; Indic vowel signs and the virama are marks). A number alone is still a claim. An answer made only of punctuation has no claims, which the detector already reports as "nothing to check".
- **Effect.** Counted with a throwaway script that compared the claims before and after on the stored T56 val answers: the claims of 2 of 312 Hindi val answers change (the stray quote is gone); no other claim in the four languages changes. Runs made before this fix and stored locally keep their claims; T64 reruns Hindi anyway.
- **Not done.** The same read showed that the rules cut lists ("गेंहू, जौ, राई, मटर और ज्वार …", "मराठी, इंग्रजी व हिंदी …"). That needs a native speaker's judgement and is a separate decision (issue #147 for Marathi).

## D-070 · Hindi: no cut at "और / तथा / एवं" after a comma-separated list (2026-12-19, T53)

- **Found.** Reading the claims that D-044's rules make from real val answers (see D-069), the Hindi rules cut lists at "और": "…प्रज्ञा, करुणा **और** समता के तीन सिद्धांतों को जोड़ता है" became "…प्रज्ञा, करुणा" and "समता के तीन सिद्धांतों को जोड़ता है". The first half is a fragment that no passage can entail, so a correct answer can be scored UNSUPPORTED; D-024's rule only asked for three words on each side. The maintainer, who approved the Hindi rules, asked for a guard.
- **Decision.** A new `list_guard` block in `configs/detection/decompose.yaml`: `words` (by convention and-words only, checked in review) and `max_item_tokens`. A listed conjunction is not a cut point when the clause before it holds a comma, an item before the comma, and at most `max_item_tokens` (2) words after the last comma, that is, when it ends in the last item of "A, B और C". A comma between two digits (1,000 and 1,00,000, any script) is a thousands separator, not a list comma (review of #150: without this, "…राशि 1,000 और आवेदक की आयु 21 वर्ष" would stay one claim). Hindi: `और`, `तथा`, `एवं`. "But" words (लेकिन, परंतु, किंतु, जबकि) are never guarded, since they do not join list items. `;` is not guarded. The guard words must be conjunctions of the language, and only a `split` language can have one.
- **Measured** by comparing the claims before and after on the stored T56 val answers, with a throwaway script: of 312 distinct Hindi answers, 5 change, all lists that were cut (465 claims become 460); Marathi (358 answers), Bengali (305) and Kannada (346) change in none. In the 5, the list now stays in one claim: खादी (कास्प, रेशम और ऊन), सिंधु घाटी (गेंहू, जौ, राई, मटर और ज्वार), बौद्ध धर्म (प्रज्ञा, करुणा और समता), and the Hindu Code Bill answer (नेहरू, कैबिनेट और …), which two generators gave in two word orders.
- **What it misses, on purpose.** A list of two without a comma ("कौशल्य और सामर्थ्य") is not a list to this rule. A clause with a short part after its comma looks like a list item to a rule that cannot see verbs: "उसने कहा, मैं जाऊँगा और वह रुका", and, because Hindi drops subjects, also a two-word clause such as "योजना शुरू हुई, सरकार देगी और …". The limit of 2 words rests on the 5 real answers above and a few written examples, not on a measured rate. The guard never looks at the right side, so "A, B और <a clause with its own number>" stays one claim, and the thousands-separator rule only helps when the number is in the first item after the head: in "आवेदन शुल्क, राशि 1,000 और आवेदक की आयु …" the earlier comma counts, "राशि 1,000" has two words, and the two clauses stay joined.
- **Cost of those misses.** A second wrong fact inside the longer claim is still caught as a whole, but the predicted span then covers both clauses, which lowers span F1, token IoU and exact-span match, and the typed number and date checks see one claim with two values. The main cost is localisation. A missed detection is also possible: the verdict is for the joined claim, so a weak unsupported clause can be hidden by a supported one, and a correct claim whose two clauses come from different passages can fall below the entail threshold (a false UNSUPPORTED, the lesser risk, since the head and the short last item usually sit in one passage). This is not measured; the risk is small because the guard only joins a clause of at most 2 content words after the last comma. If the overlap guard is switched on (`overlap > 0`), it is computed over the whole joined claim, so re-check the list-guard cases then (it is off in the shipped configuration). Tests pin the two-word case as a known miss.
- **Only the ASCII comma** counts; the Arabic or full-width comma is not a list comma here. The stored T56 Hindi val answers contain no other comma (55 of 312 distinct answers have an ASCII comma, none another kind).
- **Marathi has no guard yet.** It needs the native review of the cuts (issue #147); Marathi आणि and व cut lists the same way until then.
- **Effect on results.** Hindi claims change, so every Hindi run that used the old rules is run again; T64 reruns Hindi anyway (D-065), and the README M1 numbers are from before this change until then.

## D-071 · Malayalam refusal patterns widened (2026-12-20, T52)

- **Found.** After the 512-token rerun (D-062) the Malayalam val answers (3 generators, 539 distinct sentences) were read for hedges. The one `ml` pattern (D-041) matched 2 of them, while 21 sentences that name the passages (ഖണ്ഡിക) with a negation and 4 conclusions ("അതിനാൽ ഉത്തരം നൽകാൻ കഴിയില്ല") were real hedges that would have been scored as claims and counted as unsupported answers.
- **Decision.** Three patterns added to `configs/refusals.yaml`, in the style of D-063/D-067: (1) "ഖണ്ഡികകളിൽ … " ending in one of a listed set of words (പറയുന്നില്ല, കാണാനില്ല, കാണാനാകുന്നില്ല, വിവരിച്ചിട്ടില്ല, ഉദ്ധരിച്ചിട്ടില്ല, "ഉത്തരം നൽകാൻ/കണ്ടെത്താൻ കഴിയില്ല"); (2) the same verbs first and the passages last, with no comma; (3) a conclusion at the start of the sentence. All three refuse a sentence that holds a contrast word (പക്ഷേ, പക്ഷെ, എന്നാൽ, എങ്കിലും), "ആണ്" or "കാണാം" (can be seen), since those state something. A first draft also took "വിവരം/ഉത്തരം … നൽകിയില്ല"; the review on #152 showed that "ഖണ്ഡികകളിൽ രാജാവ് ഉത്തരം നൽകിയില്ല" (the king gave no answer) is a fact, so that form was removed and two real hedges that used it stay claims.
- **Check.** Only val answers were read, never test answers. Matching the patterns against every sentence of the val answers gives 13 refusal sentences (2 before), all read and all hedges. Matching them against every sentence of the passages retrieved for those answers gives 0 matches, so no sentence that states a fact from the corpus is caught. Tests pin 10 real hedges, 12 near-misses and the 3 known false refusals (the other 3 of the 13 val refusal sentences are variants of ones already pinned).
- **Limits.** The patterns are **unreviewed**: Malayalam has no native reviewer (D-037). Val hedges that are garbled (a fact and a negation in one run-on sentence, repeated phrases) or that use "നൽകിയില്ല" still match nothing and stay claims; that is the safe side. Three false refusals are known and pinned in `KNOWN_FALSE_REFUSALS`: "ഖണ്ഡികകളിൽ രാജാവ് പറയുന്നില്ല" (a person as the subject), "രാജാവ് ഖണ്ഡികകളിൽ വിവരം പറയുന്നില്ല" (one word before the passage word) and a factual clause before a comma inside the passage-first form ("ഖണ്ഡികകളിൽ രാജാവ് യുദ്ധം ചെയ്തു, വിവരം പറയുന്നില്ല"); none of them occurs in the val answers, and the test fails when someone fixes them, so the list gets updated. T70's gold labels will measure the rate. The passage word must come within one word of the sentence start (after an optional "കാരണം,"), so a clause before it cannot hide, and the gap before the verb is capped at 200 characters.

## D-072 · T62 starts with a Hindi probe of the judge, with the pass mark fixed first (2026-12-22, T62, before any T62 generation)

- **Context.** D-059 gives T62's labels to the B3 judge. On its first run (20 Dec, run `20261220-152639-m1-val-937c94ff`) the judge answered NO (nothing unsupported) for 169 of 172 Hindi val answers, injected errors included. If it does the same on degraded-retrieval answers, the labels are useless. Answers generated without the right passage may be easier to judge than one swapped date; that has not been measured.
- **Probe.** Hindi, train questions, the three T56 generators, conditions `gold_distractors` and `distractors_only` (D-054), the same 25 questions in each (seed 13): 150 answers, labelled by `label_natural.py` unchanged. About 1.4 GPU-hours plus downloads, from the measured speeds (judge 22.9 s per answer on val, generators as in `results/m1/t56_pilot.json`).
- **Human check.** 20 answers the judge called hallucinated and 20 it called faithful, fewer if a class is smaller, mixed and blind, labelled by one Hindi speaker with the annotation tool under the annotation guidelines. Refusals are labelled without the judge and are not sampled. If the checker flags an item instead of labelling it, a second Hindi speaker decides it, blind as well; the checker saves that label, with the second speaker's pseudonym in the note, and the scoring is run again. The key stays closed until every item has a label.
- **Pass mark** (`configs/annotation/t62_probe.yaml`), all five:
  - at least 10 of the answers judged hallucinated;
  - precision of "hallucinated" at least 0.80 and of "faithful" at least 0.80;
  - estimated recall at least 0.50, weighting each checked stratum by its size in the probe;
  - at most 0.20 of judged answers dropped as unreadable or unlocated.
- **After.** Pass: T62 sizes for the other languages are fixed in their own decision. Fail: choose between a different labelling prompt for T62 (B3 as a baseline keeps its prompt, D-048) and dropping T62. A new prompt is tried on new questions, not on the 40 already checked. T63 does not train on T62 labels (D-053).
- **Limits.** One checker and 40 answers: the rates are rough, decide only whether to go on, and are not reported as the judge's accuracy. Span overlap is recorded but not part of the pass mark.
- **Code.** `scripts/t62_probe.py` (`sample`, `score`); `tests/test_t62_probe.py`.

## D-073 · Marathi: cut at "आणि / व / तसेच" only after a finite verb (2026-12-22, T53, after reading the val cuts)

- **Found.** The native review of the Marathi cuts (issue #147, #160) marked 7 of 14 examples wrong. Some are comma lists, which the Hindi list guard (D-070) would keep whole. Others are pairs without a comma ("कौशल्य आणि सामर्थ्याचे प्रतीक"), which it cannot see.
- **Measured** (`scripts/measure_claim_cuts.py`, `results/m1/claim_cuts_mr.json`; 358 distinct T56 val answers, no model run). Cuts inside a sentence, `;` and "but" words included:
  - every and-word cuts, as before: 113 cuts, 534 claims;
  - with the list guard: 87 cuts, 508 claims, 25 answers changed;
  - with the verb cut: 19 cuts, 440 claims, 82 answers changed.
- **Which cuts are right is a provisional reading**, not a native speaker's, and only a rough note until the sheet below is filled in: the labels are not in the repository and no script computes these counts. About 20 of the 113 looked like two separate facts. The verb cut keeps 19 of those 20 and none of the other 93; the list guard keeps all 20, leaves 66 of the others and makes one new cut. The rule was written after reading these same answers, so this is not an estimate for new ones. The three generators also give near-identical answers, so the 19 cuts are not 19 independent examples (rows 6, 13 and 14 of the sheet are the same cut).
- **Decision.** A `verb_cut` block in `configs/detection/decompose.yaml`, for Marathi only. `आणि`, `व` and `तसेच` are cut points only when the last word before them is a finite verb. Marathi puts the finite verb last, so a clause that ends there normally ends in one. A word counts as a finite verb if it is in `forms` (the copula, its negatives, and the common past forms of six verbs), or is longer than, and ends in, one of `endings` (-तो, -ते, -तात) and is not in `not_verbs`. `परंतु`, `परन्तु` and `;` cut as before. The Hindi list guard is not used for Marathi: a list ends in a noun, so the verb cut covers it unless that noun looks like a verb.
- **What it misses.**
  - Past-tense verbs outside `forms`, such as घडली, बनले, मिळवला: the one right cut lost is of this kind. The endings -ला, -ली and -ले are left out on purpose, because many nouns have them (कला, दिल्ली, मुले).
  - A verb followed by a bracket ("… होते (१९५०) आणि …") is not seen, because only the last word counts.
  - Two facts that share one verb ("४ मजले आणि ३४० खोल्या आहेत") stay one claim, as the review asked.
  - A noun in -ते or -तात that is not in `not_verbs` still cuts. That list holds common nouns as whole words (राष्ट्रनेते needs its own entry beside नेते); it is not complete. खाते is left out because it is also a verb ("eats").
- **Cost.** As in D-070: a longer claim can hide a wrong fact behind a supported one, and the predicted span covers both. Before, a correct answer could be marked UNSUPPORTED because of a fragment no passage states. Neither effect is measured on verdicts; the gold set (T70) is the first place that can be done.
- **Native check.** `docs/claim_cuts_mr.md` lists all 19 remaining cuts and a seeded sample of 30 of the 94 removed. The review status stays `pending` until a Marathi speaker has filled it in.
- **Effect on results.** No committed detection result has Marathi claims from this rule or the old one except `results/m1/guard_natural.json` (D-061). That file was already out of date, since the refusal patterns changed after it was made, so it is made again, for all languages at once, before the guard is switched on in T64.
- **Hindi** keeps its list guard. It is verb-final too and may cut pairs the same way; that is measured separately, before Hindi is run again in T64.

## D-074 · Paper tables are exported by one script, never into a tracked folder (2026-12-23, T77)

- **Decision.** `scripts/export_paper.py --out <folder>` writes one booktabs `tabular` per table and the `PROVENANCE.json` that D-068 asks for. The paper owns the floats, captions and labels. The script loads and validates the sources itself, more strictly than `make_tables.py`; system names, language names, rounding and a few helpers and notes are shared with it. Both read the same files.
- **It refuses** any path that git would track in this public repo or in a linked worktree of it (same git common dir), asked of `git check-ignore`; an error from git counts as a refusal. `paper/` is gitignored and works. A separate clone of this repo cannot be told from another repository, so it is not detected.
- **A gap is an error.** Everything is rendered before anything is written; a missing or malformed value stops the export and names the file and the key, a missing CV fold count included. A dash means that the metric is `null` in the source or that the cell does not apply (the question count of a macro average).
- **Systems are declared.** Each detection table lists the systems it requires. A required system that is missing from the source is an error, and so is a system without a name in `make_tables.py`, so none can go missing from the paper unnoticed.
- **Only clean sources.** A source must record `"dirty": false`; a run made with uncommitted changes is refused, because its commit does not say what made its numbers.
- **Detection tables state their setup** in comments: retriever, NLI model, typed checks, record count, the F1 of flagging every answer, and the guard's limits where the guard has a row. A table names the tables made with a different setup, which it must not be compared with. This holds today: the Hindi typed pilot used `bge-m3` (20 Dec) and the entity pilot `me5-small` (5 Dec).
- **`--check`** fails when a table is missing, differs, or was written by this script and is no longer exported. It does not compare the commit in `PROVENANCE.json`, which moves with every commit here.
- **Error-type tables** leave out systems that predict no type (B2 to B5) and name them in a comment, instead of showing a row of dashes that looks like a failed run. The list of these systems is fixed in the script, and a source that does not fit it is refused. A comment says that Ours and B1 only guess TEMPORAL and NUMERICAL (`guess_type`) and can never predict ENTITY or LOCATION, so their zeros there are not failed attempts; the caption must say it too.
- **Limits.** The LaTeX has not been compiled yet. The ten-column detection table will probably need `table*`. Every number exported so far is on val and mostly synthetic; the comment on top of each file says so, and the caption must too. No table yet for pooled languages, the embedder comparison or translated RAGTruth.

## D-075 · Objective 05 figures: what is plotted, and what is not claimed (2026-12-23, T75, before any test result)

- **Decision.** `analysis/retrieval_vs_halluc.py`, a script and not the notebook the plan named, so that it can be tested. One point per language: hallucination rate, refusal rate, and the detector's AUROC and balanced accuracy, each against Recall@3, nDCG@3, MRR and the Joshi resource class (D-055).
- **@3** because the generators see three passages (D-054).
- **The rate comes from natural answers only.** In an injected set the share of hallucinated answers is fixed by construction. Per generator it is hallucinated / (faithful + hallucinated), so refusals are not counted, as elsewhere (D-029); refusals / generated is plotted next to it, because a generator that refuses more can look more faithful. A language's rate is the mean over generators with equal weight.
- **One labeller and one generator set for every language**, or the script refuses: otherwise a difference between languages could be a difference between labellers. The counts must add up, and dropped answers are reported.
- **95% intervals are required** in the input: a bootstrap that resamples questions, since several answers share one. Counts alone cannot give them.
- **At least 30 labelled answers** per language and generator, and 30 for the detector. This is a chosen floor: at 30, one answer moves a rate by about 3 points.
- **AUROC and balanced accuracy, not F1:** F1 moves with the share of hallucinated answers, which may differ between languages.
- **Kendall's tau-b, descriptive, with no p-value** (as D-056): nine languages with many ties in the resource class support no significance claim. It is left undefined below three languages or when one side is constant.
- **Refused:** inputs on different splits or retrievers, runs with uncommitted changes, and any missing language unless a subset is named; the languages left out are then named in the title and the output. `--out` has no default, because test results are private (D-068).
- **Open before it can run on test data.** (1) `run_retrieval_eval.py` supports val only. (2) T71 and T72 must write the two input files, in the format of the script's docstring. (3) **Who labels nine languages?** Human gold labels exist for Hindi and Marathi only. A nine-language rate needs one labeller for all of them, and the B3 judge is the only candidate so far; T62's probe (D-072) says whether it can be trusted. If not, the hallucination-rate figure covers the two gold languages, and only the detector figure covers all nine.
- **Limits.** Retrieval metrics cover all answerable questions of the split, while the rates may come from a sample of questions, unanswerable ones included. Languages of one resource class are drawn side by side, so that their intervals can be told apart; tau-b uses the class itself.

## D-076 · The aligner's model card is generated, and only under `models/` (2026-12-23, T79, before any training)

- **Decision.** `scripts/make_model_card.py` writes the C3 card from the files the T63 scripts write: pair counts, selection, and the selected run's metrics and config. Nothing is uploaded. It stops if a file is missing or cannot be parsed, if the inputs come from different pair files or runs, if the reference run is missing, or if a model or dataset revision is not in `docs/RESOURCES.md`.
- **Inside this repo `--out` must be under `models/`** (gitignored), so a card with private results cannot be committed by accident.
- **No test results yet.** The card always says "not reported". T71 has no output format; before its results are added, that format must carry the split `test` and the aligner's run id or checkpoint hash, so that they are tied to this checkpoint.
- **Clean runs only.** The selected run's `meta.json` must say completed and not dirty, and match the selection's run id and commit. The other candidates and the reference run are not checked for uncommitted changes.
- **The selection is shown as it was.** Planned candidates (`configs/aligner/train.yaml`) that the selection lacks are named, not refused, because D-053 lets one be dropped. An equal score at 3 decimals is reported as a tie that the smaller model won, with no margin.
- **Licence:** CC BY-NC 4.0, with the reason stated (IndicXNLI, D-053). RAGTruth is linked in the text and not in the `datasets:` metadata, because its source is on GitHub, not on the Hub.
- **Usage text** tells users to pass the window size and stride of the training pairs, not the class defaults.
- **Stated limits.** The card lists the languages without a native reviewer and those whose review is pending separately, read from `configs/generation/prompt_review.yaml`, and says that this record covers the prompt templates only, not the aligner's data or outputs. It also names the languages without translated RAGTruth pairs; and, if mDeBERTa is selected, that its IndicXNLI score is not held out.

## D-077 · Hindi: cut at "और / तथा / एवं" only after a finite verb (2026-12-23, T53, after reading the val cuts; replaces the list guard of D-070)

- **Found.** After D-073 the same question was asked of Hindi. The list guard (D-070) keeps comma lists whole, but pairs without a comma are still cut: "ब्राह्मण धर्म में शिव | वरुण की पूजा …", "… मई | नवम्बर 1995 के बीच …".
- **Measured** (`scripts/measure_claim_cuts.py --lang hi --sample 39`, `results/m1/claim_cuts_hi.json`; 312 distinct T56 val answers, no model run). Cuts inside a sentence, `;` and "but" words included:
  - every and-word cuts (before D-070): 62 cuts, 465 claims;
  - list guard: 56 cuts, 459 claims (6 answers changed; D-070 says 5 and 460, from before brackets stopped counting as words in the review of #150, which added one list);
  - verb cut: 23 cuts, 426 claims.
- **Which cuts are right is a rough note** until the maintainer, who reviews the Hindi rules, has filled in the sheet: the labels are not in the repository. Of the list guard's 44 cuts at an and-word, 11 looked like two separate facts, and 9 of the other 33 come from one answer that repeats itself. The verb cut keeps those 11 and no other and-word cut. The word list was written after reading these answers, and बढ़ा was added because one of the 11 needs it, so this is not an estimate for new answers.
- **Decision.** Hindi gets a `verb_cut` block like Marathi's: the copula, a few future forms, चाहिए, नहीं, and the past forms of common verbs. The maintainer approved the switch on 23 Dec. "But" words and `;` cut as before.
- **No endings, unlike Marathi.** Hindi participles and nouns share the verb endings (सभ्यता, सीता, महिला), and a present-tense verb is usually followed by है. Where it is not ("कभी नहीं सोता और …"), the cut is missed.
- **Words checked in the Hindi IndicQA passages** (261 passages, all splits, text only; read by hand after a throwaway search, and they are not model answers): लिए is left out because it is also "for", and हुए because it is also "while doing" (करते हुए). Kept although they mean something else too: की before an and-word was "did" in 34 of 36 cases and "of" in 2; गया (50 cases), ली (6) and आया (4) were verbs in every case; आई was found only twice, once in the pair "आई और गई".
- **Wrong cuts that remain.** The rule sees the word, not its meaning, and the comma-list check of D-070 no longer protects a list whose last item looks like a listed verb: "… पटना, गया और भागलपुर …" (the city), "ब्रूस ली और …", "ए आई और …", "राज्य सरकार की और केंद्र सरकार की …", or की और typed for की ओर. For की and गया, leaving the word out would lose many more right cuts than it saves, going by the counts above; for ली, आया and आई the counts are too small to say more than that it is likely. A participle joined to another is cut too ("बनाई और सजाई हुई …"). लिखा, लिखी, रखी, पड़ी, पाया and पाई were tried and left out for that reason: they changed no count here and hardly occur before an and-word in the passages. A test pins the first and the fourth.
- **What it misses.** A verb that is not listed ("चुनाव जीता और …") leaves two facts in one claim, with the cost described in D-070 and D-073. Two facts that share one verb stay one claim.
- **The list guard stays in the code** although no language uses it, because the script compares with it.
- **Effect on results.** Hindi claims change, so the README's Hindi M1 numbers are from the old rule until T64 runs Hindi again, which it had to do anyway (D-065). `guard_natural.json` is made again before then as well (D-073).
- **Check.** `docs/claim_cuts_hi.md` lists all 23 cuts and all 39 removed ones. The review status stays `approved`, since the maintainer chose the rule; a wrong row there changes the word list.

## D-078 · The one test run: decisions frozen in a committed file, run once, checked on val first (2026-12-23, T71, before any detector ran on a test answer)

- **Why now.** The deck and D-028 promise one test run after all tuning. How it is done is fixed before anybody can see a number, and T75 and T79 need its output format.
- **Freeze.** After the last val run (T64), `scripts/run_test_eval.py freeze` copies every decision from the val summaries into `results/m1/test_freeze.json`: thresholds, the content of the detection configs, model revisions, the dataset revision and the git hashes of the code and configs that decide. It is committed before the test run, so the public history shows that the decisions came first. The test run takes no threshold and no model option.
- **Thresholds are those tuned on all of val** (`in_sample`), per language. Cross-validation (D-032) estimates how such thresholds do on new data; it does not give one set of thresholds to use. Zero-shot baselines keep their own rule.
- **Every system is required** (ours, + C2, + C2 + guard, + C3, B1 to B5) for every language and synthetic set. One can be left out only with a written reason, which is stored in the freeze and in every result.
- **Setup differences stop the run.** A changed config, dataset or model revision is refused. Changed deciding code is accepted only after a passed **rehearsal** at the same commit.
- **Rehearsal.** The same script on **val** must give the stored val numbers again: the same number of answers, and every rate within 0.005 or, if that is more, 2 / (answers or gold spans in the group), since another GPU may round a score differently and move one borderline answer or span (`configs/eval/final.yaml`). It never reads a test question. The deciding code includes both evaluation scripts, the translation script and its environment, `src/indichallu/eval`, `configs/eval` and the language table, so a change there needs a rehearsal too.
- **Once.** `results/m1/test_ledger/<set>-<lang>.json` (run id and hashes, no numbers) is created before the first test answer is read, completed with the result's hash, and committed. A second run is refused, and so is a new freeze. A run that died without a result needs `--restart "<reason>"`, and the ledger keeps the reason. If it died after the result was saved, the next call only completes the ledger. A run that was replaced while it was still going does not save its result. **Limits:** the reservation is a file in the session's clone until it is committed. (1) A second GPU session cannot see it, so one language and set must not be started in two sessions; if it happens, both bring the same ledger file and the conflict shows it. (2) If a whole session is lost, its reservation is lost too, and the next session starts without `--restart`; the lost attempt is then written down by hand in `docs/PROGRESS.md`.
- **Private.** Results go to `results/test/` (gitignored) and are not printed, until the release (D-068).
- **Human gold set (hi, mr).**
  - **Which answers count is decided by the annotators, not by a system:** all but those labelled a refusal. An answer that our detector wrongly takes for a refusal stays in and counts as "nothing hallucinated". Leaving it out, as on the synthetic sets, would let a system drop answers it cannot judge, and the systems would be scored on different answers. The detector's refusals are compared with the annotators' separately.
  - **Only the drawn sample counts.** The freeze stores the hash of each language's 300 sampled answers (T68). The labelled file must give the same hash, with nothing but labels added, or the run does not start. So **every drawn answer needs a label**: an answer an annotator flags gets one in adjudication (T70), and none is dropped.
  - **Thresholds come from synthetic val answers**, because no human-labelled val set exists. `--gold-from` says from which one (`typed` or `entity`); it has no default. **Open, to be decided in T64 before the freeze.**
- **95% intervals** for F1, balanced accuracy, AUROC, span F1, token IoU and exact F1, per language and pooled: a bootstrap that resamples questions, because answers to one question are not independent.
- **Pooling** (`pool`) recomputes every metric from the stored records, accepts only results that match the ledger and one freeze, and writes the detector and retrieval inputs of the objective 05 figures (D-075).
- **`run_val_eval.py`** stores the setup that the freeze needs, so val runs made before today cannot be frozen; T64 makes them all again anyway (D-065). Its baseline code moved into functions that both scripts call; what it computes is unchanged.
- **Limits.** Ours + C3 has no runner yet: it comes with the trained aligner (T63) and its val run (T64), and the script refuses to start without it. The model card's test table needs the aligner's checkpoint hash, which that step adds. The off-topic set of D-038 is not repeated on test. B4 scores the answers of all three generators with one generator's logits (D-031), so on the gold set it is a stand-in for two of them.

## D-079 · From two annotators to one gold label: disagreements and flags get a final decision (2026-12-23, T70, before any gold answer was labelled)

- **Context.** D-052 fixed how agreement is measured and left the adjudication procedure open. The test run (T71) accepts only the complete sample, so every one of the 300 answers per language needs a label.
- **What is adjudicated.** An answer that both annotators labelled differently in any way (response label, span extent, error type or relation), and any answer that an annotator flagged, with or without a label (guidelines §8). An answer with the same labels twice keeps them. An answer with one annotator and no flag keeps that annotator's label: 240 of the 300 (D-058), so most gold labels rest on one person.
- **How.** `scripts/build_gold.py adjudicate` writes those answers as a blind item file for the annotation tool, and a private sheet with both labelings and the notes. The final label is saved with the tool under its own pseudonym. It must be a label, not a flag.
- **Build.** `build` puts the labels on the unblinded sample and writes `gold-<lang>-labelled.jsonl`, plus a report with the counts, the hashes of the save files and the guidelines versions. It stops if an answer is not saved or has no label, or if a save file changed in any way after `adjudicate`, which records their hashes. The annotators must therefore be finished before `adjudicate` runs. From then on their saves are closed: after a change `build` stops, and `adjudicate` runs again only when the earlier final decisions have been moved away, so that they are made again.
- **The test run checks the gold file again.** A build that stops leaves the earlier labelled file in place. So the gold test run (D-078) first makes the labels again from the annotators' files, which must be in the same folder, and does not start if the given file differs. On the GPU machine this needs a private copy of the language's `gold-<lang>*` files, made just before the run: the check cannot see a label corrected on another computer afterwards.
- **Agreement is measured before adjudication**, on the saves as they were when `adjudicate` first ran (kept in `gold-first-pass/<lang>/`, both annotators' files or none) and on the double-labelled answers only: Cohen's kappa of the response label and Krippendorff's alpha over tokens as headline numbers, with 95% intervals that resample questions (`eval/intervals.py`), per language and pooled; the other D-052 measures without intervals. Answers flagged without a label cannot be compared, and their number is reported.
- **Pooled agreement mixes two pairs of annotators**, one per language, so the per-language numbers are the ones to read.
- **Private.** All files stay in `data/annotations/` until the release (D-058); the only exceptions are that private copy for the gold test run, deleted after it, and the run's own folders in `results/runs/` (gitignored), which hold the gold answers with their labels. They stay private too: downloaded for `pool` and `compare_systems.py`, then deleted from the GPU machine.
- **Who decides** (maintainer, 2026-12-23): the third team member who speaks the language and labelled no gold answer in it. All three teammates speak Hindi and Marathi, so each language has two annotators and an independent third person. The third person works after both annotators are finished, with the passages, the private sheet and the guidelines, and saves the label under an own pseudonym. The two annotators do not decide together. The script only checks that the pseudonym is a new one; that it is a third person is up to the team. Practice answers do not count: whoever labelled the pilot (T66) or the judge probe (T62) can still decide. The paper says so, and that the third person sees both labelings.

## D-080 · Systems are compared on the same answers, with paired intervals (2026-12-23, T74/C6, before any test result)

- **Question.** C6 asks whether an Indic-native detector is needed, or whether translating to English and using an English detector (B5) does as well. The paper also needs our margin over every other baseline.
- **Measure.** For each metric with an interval in D-078, our system minus the other one, on the answers both judged, with a 95% bootstrap interval that draws the same questions for both. Two separate intervals that overlap do not show that two systems are equal; an interval of the difference answers the question directly.
- **Reported** per language and pooled, for every set. The pooled response F1 and span F1 against B5 are the C6 answer; the per-language differences are described, not tested one by one, because with nine languages some would leave zero out by chance.
- **Answers only one system judged** are left out and counted, per side. The two values on the shared answers are stored next to each difference, because they need not be those of the result tables. On the synthetic sets this can happen, because only our detector and the baselines that use its records set refusals aside (D-029); on the gold set every system has the same answers (D-078).
- **"Translation errors" in T74 means projection failures:** flagged sentences where no flagged English word could be aligned to the original answer, so B5 marks the whole sentence, and flagged words that did not align, both from B5's own statistics (D-036). They count every answer B5 ran on, not only the compared ones. The quality of the translations themselves is not measured, and the paper must not claim it.
- **Which of our systems is "ours" in the paper** is fixed in T64 with the freeze, not after seeing this comparison.
- **Code.** `scripts/compare_systems.py`, `eval/final.py` (`paired_differences`). It reads only finished runs that match the ledger, and prints no number.
