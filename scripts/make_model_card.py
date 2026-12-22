"""The Hugging Face model card of the fine-tuned C3 aligner (PLAN T79, DECISIONS D-053).

    python scripts/make_model_card.py --repo-id <owner/name> --revision <tag> \\
        --out models/aligner/<run_id>/README.md

Nothing is uploaded. The card is written from the files the T63 scripts write:

* ``results/m1/aligner_data.json`` (``build_aligner_data.py``): pair counts and sources;
* ``results/m1/aligner_selection.json`` (``train_aligner.py select``): candidates, rule and
  the reference row;
* the selected run's folder (``train_aligner.py train``): ``metrics.json`` for the val scores,
  ``config.yaml`` for the recipe it really used and ``meta.json`` for its commit, which must
  be clean.

Model and dataset IDs, revisions and licences come from the pinned configs and must be in
``docs/RESOURCES.md``. A missing file or field, or inputs of different builds or runs, stop
the script with an error; no number is ever filled in.

So that no card is committed by accident, ``--out`` inside the repository must be under
``models/`` (gitignored).

The card has no test-set results yet. T71's output format is not fixed; before the results are
added here, it must carry the split ``test`` and the aligner's run id or checkpoint hash, so
that they are tied to this checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from indichallu.data.download import (
    INDICQA_CONFIG,
    INDICXNLI_CONFIG,
    RAGTRUTH_CONFIG,
    REPO_ROOT,
    load_pinned_dataset,
)
from indichallu.detection.align import LABELS
from indichallu.detection.aligner_train import TIE_DECIMALS
from indichallu.languages import DEFAULT_LANGUAGES_PATH, load_languages

DATA_SUMMARY = REPO_ROOT / "results" / "m1" / "aligner_data.json"
SELECTION = REPO_ROOT / "results" / "m1" / "aligner_selection.json"
RUNS = REPO_ROOT / "results" / "runs"
RESOURCES = REPO_ROOT / "docs" / "RESOURCES.md"
REVIEW = REPO_ROOT / "configs" / "generation" / "prompt_review.yaml"
TRAIN_CONFIG = REPO_ROOT / "configs" / "aligner" / "train.yaml"
TRANSLATION = REPO_ROOT / "configs" / "data" / "translate_ragtruth.yaml"
CODE_URL = "https://github.com/YousufFFFF/indic-rag-hallu"
LICENCE = "cc-by-nc-4.0"  # D-053: IndicXNLI's stricter terms
# trained on the XNLI validation set and machine-translated MNLI (its card; D-053)
XNLI_TRAINED = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
# (file, source) of each val table: its title and what its pairs are
VIEWS = {
    ("val", "ragtruth"): (
        "Translated RAGTruth, val",
        "Split: val (RAGTruth's own test split). Machine-translated data: LLM answers to English "
        "questions, whose human span labels were carried through the translation. Model selection "
        "used these pairs.",
    ),
    ("val", "indicqa"): (
        "IndicQA claim-evidence pairs, val",
        "Split: val. **Synthetic** data: copied sentences, injected number and date errors, and "
        "windows that do not contain the sentence. The training pairs are made the same way, "
        "so this is an in-distribution score.",
    ),
    ("xnli_dev", "indicxnli"): (
        "IndicXNLI, dev",
        "Split: IndicXNLI dev. Machine-translated general NLI, not RAG data. Not used for "
        "selection.",
    ),
}
METRICS = (
    ("auroc_entail", "AUROC entailment"),
    ("auroc_contradict", "AUROC contradiction"),
    ("macro_f1", "Macro-F1 (3-way)"),
    ("accuracy", "Accuracy"),
)


class CardError(ValueError):
    """An input is missing or does not match the others."""


class Doc:
    """A JSON or YAML input whose missing fields are reported with the file's name."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise CardError(f"missing input file: {self.path}")
        parse = json.loads if self.path.suffix == ".json" else yaml.safe_load
        try:
            self.data = parse(self.path.read_text(encoding="utf-8"))
        except (ValueError, yaml.YAMLError):  # the parser's message can quote the content
            raise CardError(f"cannot parse input file: {self.path}") from None

    def get(self, *keys: str) -> Any:
        node = self.data
        for i, key in enumerate(keys):
            if not isinstance(node, dict) or key not in node:
                raise CardError(f"{self.path}: missing field {'.'.join(keys[: i + 1])}")
            node = node[key]
        return node

    def number(self, *keys: str) -> float:
        value = self.get(*keys)
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise CardError(f"{self.path}: {'.'.join(keys)} is not a number")
        return value

    def score(self, *keys: str, digits: int = 3) -> str:
        """A metric; ``n/a`` where the scorer itself wrote null (a group of one class only)."""
        return "n/a" if self.get(*keys) is None else f"{self.number(*keys):.{digits}f}"


def pinned_dataset(path: Path):
    Doc(path)  # a missing or broken file is reported by its path
    return load_pinned_dataset(path)


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def check_recorded(resource_id: str, revision: str, resources: str) -> None:
    """The ID and its short revision share a row of docs/RESOURCES.md."""
    if not any(
        line.startswith("|") and f"`{resource_id}`" in line and f"`{revision[:12]}`" in line
        for line in resources.splitlines()
    ):
        raise CardError(f"{RESOURCES}: no row for {resource_id} at revision {revision[:12]}")


def check_out(out: Path, root: Path = REPO_ROOT) -> None:
    out, root = Path(out).resolve(), Path(root).resolve()
    if out.is_relative_to(root) and not out.is_relative_to(root / "models"):
        raise CardError(f"{out}: a card inside the repository must be under models/ (gitignored)")


def check_same_run(data: Doc, selection: Doc, metrics: Doc, config: Doc, meta: Doc) -> None:
    """The run is the selected one, finished on a clean commit, and every input comes from the
    same pair files."""
    name = selection.get("selected")
    files = {
        n: {k: data.get("files", n, k) for k in ("pairs", "sha256")}
        for n in ("train", "val", "xnli_dev")
    }
    for doc in (selection, metrics, config):
        if doc.get("data") != files:
            raise CardError(f"{doc.path}: made with other pair files than {data.path}")
    chosen = selection.get("candidates", name)
    if config.get("mode") != "train" or metrics.get("mode") != "train":
        raise CardError(f"{metrics.path}: not a T63 training run")
    if metrics.get("candidate") != config.get("candidate"):
        raise CardError(f"{metrics.path}: its candidate is not the one in {config.path}")
    same = {
        "run_id": metrics.get("run_id"),
        "model_id": metrics.get("candidate", "model_id"),
        "n_params": metrics.get("n_params"),
        "selection": metrics.get("selection"),
        "checkpoint_files": metrics.get("checkpoint", "files"),
    }
    for field, value in same.items():
        if chosen.get(field) != value:
            raise CardError(f"{metrics.path}: {field} differs from {name!r} in {selection.path}")
    if meta.get("run_id") != metrics.get("run_id") or meta.get("status") != "completed":
        raise CardError(f"{meta.path}: not the completed run {metrics.get('run_id')}")
    if meta.get("git", "dirty") is not False:
        raise CardError(f"{meta.path}: the run was made with uncommitted changes")
    if meta.get("git", "commit") != chosen.get("commit"):
        raise CardError(f"{meta.path}: its commit differs from {selection.path}")


def data_section(data: Doc, names: dict[str, str], resources: str) -> tuple[str, list[str]]:
    """The training-data section and the Hub dataset IDs for the front matter."""
    langs = data.get("langs")
    cfg = {k: data.number("config", k) for k in ("window_sentences", "window_stride")}
    pinned = {
        "indicxnli": pinned_dataset(INDICXNLI_CONFIG),
        "indicqa": pinned_dataset(INDICQA_CONFIG),
        "ragtruth": pinned_dataset(RAGTRUTH_CONFIG),
    }
    for key in ("indicxnli", "indicqa"):
        if data.get("sources", key) != f"{pinned[key].repo}@{pinned[key].revision}":
            raise CardError(f"{data.path}: sources.{key} is not the pinned revision")
    translator = Doc(TRANSLATION).get("translator")
    for rid, rev in [(p.repo, p.revision) for p in pinned.values()] + [
        (translator["model_id"], translator["revision"])
    ]:
        check_recorded(rid, rev, resources)

    totals = {s: dict.fromkeys(LABELS, 0) for s in pinned}
    rows = []
    for lang in langs:
        by_source = data.get("train", "labels", lang)
        counts = dict.fromkeys(pinned, 0)
        for source, labels in by_source.items():
            for label in LABELS:
                # the summary writes only the labels that occur
                n = data.number("train", "labels", lang, source, label) if label in labels else 0
                totals[source][label] += n
                counts[source] += n
        rows.append(
            [names[lang], *(f"{n:,}" for n in counts.values()), f"{sum(counts.values()):,}"]
        )
    n_train = data.number("files", "train", "pairs")
    if sum(sum(t.values()) for t in totals.values()) != n_train:
        raise CardError(f"{data.path}: train.labels do not add up to files.train.pairs")
    unused = [s for s, t in totals.items() if not sum(t.values())]
    if unused:
        raise CardError(f"{data.path}: no train pairs from {unused}")
    of = {s: f"{sum(t.values()):,}" for s, t in totals.items()}
    rows.append(["**All**", *of.values(), f"{n_train:,}"])
    label_rows = [[s, *(f"{t[x]:,}" for x in LABELS)] for s, t in totals.items()]
    xnli, qa, rag = pinned.values()
    rt_langs = ", ".join(names[x] for x in data.get("ragtruth_langs"))
    text = f"""## Training data

{n_train:,} premise-hypothesis pairs, from train splits only. No test passage was read. For \
IndicQA and RAGTruth the premise is a window of up to {cfg["window_sentences"]} consecutive \
sentences of a passage; windows start every {cfg["window_stride"]} sentences.

- **IndicXNLI** ([{xnli.repo}](https://huggingface.co/datasets/{xnli.repo}), revision \
`{xnli.revision[:12]}`, {xnli.licence}): {of["indicxnli"]} pairs, at most \
{data.number("config", "xnli_train_per_label"):,} per label and language. Machine-translated MNLI.
- **IndicQA** ([{qa.repo}](https://huggingface.co/datasets/{qa.repo}), revision \
`{qa.revision[:12]}`, {qa.licence}): {of["indicqa"]} **synthetic** pairs made from its passages. \
A sentence with a window that contains it is entailment; the sentence with an injected number or \
date error is contradiction; the sentence with a window that does not contain it is neutral.
- **Translated RAGTruth** ([{rag.repo}](https://github.com/{rag.repo}) on GitHub, commit \
`{rag.revision[:12]}`, {rag.licence}): {of["ragtruth"]} pairs in {rt_langs}. English LLM answers \
with human span labels, machine-translated with `{translator["model_id"]}`. A sentence that \
overlaps a conflict span is contradiction, one that overlaps only baseless spans is neutral, and \
one without a span is entailment.

Train pairs per language:

{table(["Language", "IndicXNLI", "IndicQA", "RAGTruth", "Total"], rows)}

Train pairs per label:

{table(["Source", *LABELS], label_rows)}

### Why the weights are non-commercial

The metadata of the IndicXNLI dataset card says CC0-1.0, but its licensing section says CC BY-NC \
4.0, for non-commercial research only. The two conflict, so the stricter terms are followed: these \
weights are released under **CC BY-NC 4.0**. The code that trains and runs them is Apache-2.0."""
    return text, [xnli.repo, qa.repo]


def recipe_section(selection: Doc, metrics: Doc, config: Doc) -> str:
    def r(key: str) -> float:
        return config.number("recipe", key)

    c = metrics.get("candidate")
    precision = "float16 mixed precision" if config.get("recipe", "fp16") else "float32"
    head = {
        "new": "A new 3-way head was added.",
        "kept": "The base model's own NLI head was kept.",
    }[metrics.get("head")]
    margin = selection.get("margin_over_runner_up")
    rows = []
    for row in selection.get("ranking"):
        model_id = selection.get("candidates", row["name"], "model_id")
        value = selection.score("candidates", row["name"], "selection", "value", digits=4)
        mark = " (**this model**)" if row["name"] == selection.get("selected") else ""
        rows.append([f"`{model_id}`{mark}", f"{row['n_params']:,}", value])
    ref = selection.get("reference")
    if ref is None:
        raise CardError(f"{selection.path}: no reference run; the card needs that row (D-053)")
    value = selection.score("reference", "selection", "value", digits=4)
    rows.append([f"`{ref['model_id']}` without fine-tuning (reference)", "-", value])
    ranking = selection.get("ranking")
    if margin is None:
        gap = ""
    elif ranking[0]["rounded"] == ranking[1]["rounded"]:
        gap = f" The first two are a tie at {TIE_DECIMALS} decimals, so the one with fewer "
        gap += "parameters was selected."
    else:
        gap = f" The margin over the runner-up is {margin:.4f}."
    absent = [
        f"`{c['model_id']}`"
        for c in Doc(TRAIN_CONFIG).get("candidates")
        if c["name"] not in selection.get("candidates")
    ]
    if absent:
        gap += f" **Planned candidates that are not in this selection:** {', '.join(absent)}."
    return f"""## Training recipe

- Base model: `{c["model_id"]}` at revision `{c["revision"]}` ({c["licence"]}). {head}
- {metrics.number("n_params"):,} parameters.
- {r("epochs")} epochs, {metrics.number("training", "optimizer_steps"):,} optimizer steps; AdamW, \
learning rate {c["lr"]:g}, weight decay {r("weight_decay"):g} (not on biases and norms), linear \
decay after {r("warmup_ratio"):.0%} warm-up, gradient norm clipped at {r("max_grad_norm"):g}.
- Batch {c["batch_size"]} x {c["grad_accum"]} accumulation steps; {precision}; seed \
{config.number("seed")}.
- At most {r("max_length")} tokens; only the premise is truncated.
- The checkpoint at the end of training is kept: no early stopping.
- Run `{metrics.get("run_id")}`, code commit \
`{selection.get("candidates", selection.get("selected"), "commit")}`.

## Selection rule

Fixed before any training: {selection.get("rule")}. The languages with such pairs are \
{", ".join(selection.get("langs"))}. Every candidate had the same recipe and the same pairs; the \
learning rate and the batch split are per candidate.{gap}

{table(["Candidate", "Parameters", "Macro AUROC entailment (translated RAGTruth, val)"], rows)}

The val scores of the selected model are slightly optimistic, since the choice was made on them."""


def evaluation_section(metrics: Doc, names: dict[str, str]) -> str:
    parts = [
        "## Evaluation\n\nScores of single premise-hypothesis pairs, not of the whole detector. "
        "AUROC entailment ranks entailment against the rest by P(entailment); AUROC contradiction "
        "does the same for contradiction. `n/a`: only one class in that group."
    ]
    base = metrics.get("candidate", "model_id")
    for (file, source), (title, note) in VIEWS.items():
        at = (file, "by_source", source)
        if source == "indicxnli" and base == XNLI_TRAINED:
            note += " **Not a held-out score:** the base model was trained on the XNLI data that "
            note += "this set translates."

        def row(name: str, *keys: str) -> list[str]:
            scores = [metrics.score(*keys, m) for m, _ in METRICS]
            return [name, f"{metrics.number(*keys, 'n'):,}", *scores]  # noqa: B023

        rows = [row(names[x], *at, "by_lang", x) for x in metrics.get(*at, "by_lang")]
        rows.append(row("**Pooled**", *at, "pooled"))
        header = ["Language", "Pairs", *(h for _, h in METRICS)]
        parts.append(f"### {title}\n\n{note}\n\n{table(header, rows)}")
    kinds = [
        [
            source,
            kind,
            f"{metrics.number('val', 'by_source', source, 'by_kind', kind, 'n'):,}",
            metrics.score("val", "by_source", source, "by_kind", kind, "accuracy"),
        ]
        for source in ("ragtruth", "indicqa")
        for kind in metrics.get("val", "by_source", source, "by_kind")
    ]
    parts.append(
        "### Accuracy per kind of pair, val\n\nThe same val pairs as above, pooled over "
        "languages.\n\n" + table(["Source", "Kind", "Pairs", "Accuracy"], kinds)
    )
    return "\n\n".join(parts)


def limitations_section(data: Doc, names: dict[str, str]) -> str:
    langs, review = data.get("langs"), Doc(REVIEW)
    by_status = {
        status: ", ".join(names[x] for x in langs if review.get(x, "status") == status)
        for status in ("unreviewed", "pending")
    }
    no_rt = [names[x] for x in langs if x not in data.get("ragtruth_langs")]
    items = [
        "It judges support by the given text only. A false claim that the passage states is "
        "entailed, and a true claim that the passage does not state is not.",
        "The training pairs were built automatically and not checked by hand. A window labelled "
        "neutral can restate the claim, and the RAGTruth window is chosen by word overlap.",
        "Most training text is machine-translated or synthetic. IndicQA entailments are exact "
        "copies, and its contradictions change a single number or date.",
        "The val and dev scores are on translated or synthetic pairs; they do not show how "
        "the model does on natural answers in these languages.",
        "No decision threshold is part of the model. Tune one on validation data of your own.",
    ]
    if by_status["unreviewed"]:
        items.append(
            f"**No native reviewer:** {by_status['unreviewed']}. The project had no native speaker "
            "to review its prompt templates in these languages."
        )
    if by_status["pending"]:
        items.append(
            f"**Native review pending:** {by_status['pending']}. The prompt templates in these "
            "languages were still waiting for their native reviewer when this card was written."
        )
    items.append(
        "The project's review record covers the prompt templates of its answer generator only. "
        "It says nothing about this model: no language has a recorded native review of the "
        "aligner's training data or outputs."
    )
    if no_rt:
        items.append(
            f"No translated RAGTruth pairs were used for {', '.join(no_rt)}: selection did not "
            "look at these languages."
        )
    return "## Limitations\n\n" + "\n".join(f"- {x}" for x in items)


def usage_section(repo_id: str, revision: str, data: Doc, metrics: Doc, config: Doc) -> str:
    max_length = config.number("recipe", "max_length")
    ascii_digits = config.get("normalize", "ascii_digits")
    order = (
        f"The model's own output order is {', '.join(LABELS)} (0, 1, 2)."
        if metrics.get("head") == "new"
        else "The model keeps the output order of its base model."
    )
    return f"""## Input and labels

- **Premise:** the evidence, a few consecutive sentences of one retrieved passage.
- **Hypothesis:** one claim from the answer, in the same language.
- Encode them as a pair, premise first. Both sides go through the same normalisation as in \
training: Unicode NFC, the IndicNLP normaliser{", and Indic digits as ASCII digits" * ascii_digits}.
- **Labels:** `entailment` (the premise supports the claim), `neutral` (it does not say), \
`contradiction` (it says otherwise). {order} Read the order from `config.id2label`, by name; the \
project's loader does, and always returns {", ".join(LABELS)}.

## How to use

With the project's code ([{CODE_URL.split("/")[-1]}]({CODE_URL})):

```python
from indichallu.detection.align import HFNLIModel
from indichallu.text.normalize import normalize

nli = HFNLIModel("{repo_id}", revision="{revision}", max_length={max_length})


def norm(text):
    return normalize(text, "hi", ascii_digits={ascii_digits}).text


premise = "योजना के लाभ राज्य सरकार द्वारा दिए जाते हैं।"
claim = "आवेदक की आयु 21 वर्ष होनी चाहिए।"
entail, neutral, contradict = nli.predict([(norm(premise), norm(claim))])[0]
```

For whole passages, use `indichallu.detection.align.Aligner`. It scores a claim against every \
window of a passage and gives each passage the scores of its most entailing window. Pass \
`window_sentences={data.number("config", "window_sentences")}` and \
`window_stride={data.number("config", "window_stride")}`, the windows of the training pairs; \
do not rely on the class defaults, which can differ."""


def make_card(args: argparse.Namespace) -> str:
    data, selection = Doc(args.data_summary), Doc(args.selection)
    selected = selection.get("selected")
    run_id = selection.get("candidates", selected, "run_id")
    run_dir = Path(args.run_dir) if args.run_dir else RUNS / run_id
    metrics, config = Doc(run_dir / "metrics.json"), Doc(run_dir / "config.yaml")
    check_same_run(data, selection, metrics, config, Doc(run_dir / "meta.json"))
    resources = RESOURCES.read_text(encoding="utf-8")
    base = metrics.get("candidate")
    check_recorded(base["model_id"], base["revision"], resources)
    Doc(DEFAULT_LANGUAGES_PATH)  # a missing or broken file is reported by its path
    names = {code: lang.name for code, lang in load_languages().items()}
    langs = data.get("langs")
    training, dataset_ids = data_section(data, names, resources)
    front = {
        "license": LICENCE,
        "language": langs,
        "library_name": "transformers",
        "pipeline_tag": "text-classification",
        "base_model": base["model_id"],
        "base_model_relation": "finetune",
        "datasets": dataset_ids,
        "tags": ["natural-language-inference", "hallucination-detection", "rag",
                 "faithfulness", "indic"],
    }  # fmt: skip
    intro = f"""# {args.repo_id.split("/")[-1]}

A claim-evidence aligner for {", ".join(names[x] for x in langs)}. Given a passage and one claim, \
it says whether the passage entails the claim, contradicts it, or does neither. It is \
`{base["model_id"]}` fine-tuned on natural language inference and claim-evidence pairs.

## Intended use

Checking the answers of a retrieval-augmented generation (RAG) system claim by claim. The model \
measures **faithfulness to the retrieved passages, not truth in the world**: it never asks "is \
this true?", only "does this passage say it?".

Not intended for fact-checking without evidence, for scoring a whole answer as one claim, or for \
any commercial use (see the licence below)."""
    parts = [
        "---\n" + yaml.safe_dump(front, sort_keys=False, allow_unicode=True) + "---",
        intro,
        usage_section(args.repo_id, args.revision, data, metrics, config),
        training,
        recipe_section(selection, metrics, config),
        evaluation_section(metrics, names),
        "### Test split\n\nTest-set results: **not reported**.",
        limitations_section(data, names),
    ]
    return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="where to write the card")
    p.add_argument("--repo-id", required=True, help="the Hub repository of the model, owner/name")
    p.add_argument("--revision", required=True, help="the Hub tag the loading example pins")
    p.add_argument("--data-summary", type=Path, default=DATA_SUMMARY)
    p.add_argument("--selection", type=Path, default=SELECTION)
    p.add_argument("--run-dir", type=Path, help="default: results/runs/<selected run>")
    args = p.parse_args(argv)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo_id):
        p.error("--repo-id must be owner/name")
    if not re.fullmatch(r"[\w.-]+", args.revision):
        p.error("--revision must be a tag or a commit")
    try:
        check_out(args.out)
        card = make_card(args)
    except CardError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(card, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
