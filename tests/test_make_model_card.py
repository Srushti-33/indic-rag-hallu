"""scripts/make_model_card.py on made-up inputs (T79).

The inputs are written by the T63 code itself (``counts``, ``breakdown``, ``select_runs``)
from random toy pairs, so their format cannot drift from what the card reads. No model runs.
"""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from indichallu.data.download import INDICQA_CONFIG, INDICXNLI_CONFIG, load_pinned_dataset
from indichallu.data.synth.aligner_pairs import LABELS, NLIPair, counts
from indichallu.detection.aligner_train import breakdown, selection_score

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mc, ta = load("make_model_card"), load("train_aligner")
KINDS = {
    "indicxnli": ("xnli",) * 3,
    "indicqa": ("copy", "off-topic", "injected-NUMERICAL"),
    "ragtruth": ("span-free", "baseless", "conflict"),
}


def pairs(sources, split, per_label=4):
    out = []
    for source, langs in sources.items():
        for lang in langs:
            for i in range(3 * per_label):
                label, kind = LABELS[i % 3], KINDS[source][i % 3]
                out.append(NLIPair("p", "h", label, lang, split, source, kind, f"{split}{i}"))
    return out


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(data) if path.suffix == ".yaml" else json.dumps(data)
    path.write_text(text, encoding="utf-8")


def edit(path, change):
    data = json.loads(path.read_text("utf-8"))
    change(data)
    dump(path, data)


@pytest.fixture
def inputs(tmp_path):
    langs = ["hi", "bn", "kn"]
    train = pairs({"indicxnli": langs, "indicqa": langs, "ragtruth": ["hi"]}, "train")
    val = pairs({"indicqa": langs, "ragtruth": ["hi"]}, "val")
    dev = pairs({"indicxnli": langs}, "val")
    sets = {"train": train, "val": val, "xnli_dev": dev}
    files = {
        n: {"path": f"x/{n}.jsonl", "pairs": len(p), "sha256": n[0] * 64} for n, p in sets.items()
    }
    xnli, qa = load_pinned_dataset(INDICXNLI_CONFIG), load_pinned_dataset(INDICQA_CONFIG)
    data = {
        "config": {"window_sentences": 3, "window_stride": 2, "xnli_train_per_label": 4},
        "langs": langs,
        "ragtruth_langs": ["hi"],
        "sources": {
            "indicxnli": f"{xnli.repo}@{xnli.revision}",
            "indicqa": f"{qa.repo}@{qa.revision}",
        },
        "files": files,
        **{n: counts(p) for n, p in sets.items()},
    }
    dump(tmp_path / "data.json", data)

    cfg, _, candidates = ta.load_config()
    rng = np.random.default_rng(0)
    runs = []
    for i, cand in enumerate([*candidates[:2], candidates[3], None]):
        mode = "train" if cand else "reference"
        run_cfg = ta.run_config(cfg, data, mode, cand)
        m = {"run_id": f"run-{i}", "mode": mode, "data": run_cfg["data"]}
        if cand:
            m |= {
                "candidate": run_cfg["candidate"],
                "head": "kept" if cand.model_id == mc.XNLI_TRAINED else "new",
                "n_params": 1000 + i,
                "training": {"optimizer_steps": 4321, "train_seconds": 1.0},
                "checkpoint": {"files": {"config.json": str(i)}},
            }
        else:
            m |= {"model_id": mc.XNLI_TRAINED}
        for name in ("val", "xnli_dev"):
            y = np.array([LABELS.index(p.label) for p in sets[name]])
            signal = 1.0 if i == 0 else 0.1  # the first candidate is selected
            logits = rng.normal(size=(len(y), 3)) * 0.3 + signal * np.eye(3)[y]
            probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            m[name] = breakdown(sets[name], probs)
        m["selection"] = selection_score(m["val"])
        folder = tmp_path / f"run-{i}"
        dump(folder / "metrics.json", m)
        dump(folder / "config.yaml", run_cfg)
        git = {"commit": "c" * 40, "dirty": False}
        dump(folder / "meta.json", {"run_id": f"run-{i}", "status": "completed", "git": git})
        runs.append(folder)
    ta.select_runs(runs, tmp_path / "selection.json")
    return tmp_path


def run(root, *extra, n=0):
    return mc.main(
        ["--out", str(root / "out" / "README.md"), "--repo-id", "someone/aligner"]
        + ["--revision", "v1.0", "--data-summary", str(root / "data.json")]
        + ["--selection", str(root / "selection.json"), "--run-dir", str(root / f"run-{n}")]
        + list(extra)
    )


def card(root):
    return (root / "out" / "README.md").read_text("utf-8")


def test_card_from_the_trainers_own_files(inputs):
    assert run(inputs) == 0
    text = card(inputs)
    front = yaml.safe_load(text.split("---\n")[1])
    assert front["license"] == "cc-by-nc-4.0"
    assert front["language"] == ["hi", "bn", "kn"]
    assert front["base_model"] == "google/muril-base-cased"
    assert front["datasets"] == ["Divyanshu/indicxnli", "ai4bharat/IndicQA"]

    metrics = json.loads((inputs / "run-0" / "metrics.json").read_text("utf-8"))
    hi = metrics["val"]["by_source"]["ragtruth"]["by_lang"]["hi"]
    assert f"| Hindi | 12 | {hi['auroc_entail']:.3f} | {hi['auroc_contradict']:.3f} |" in text
    assert f"{metrics['selection']['value']:.4f}" in text
    assert "| Hindi | 12 | 12 | 12 | 36 |" in text and "| **All** | 36 | 36 | 12 | 84 |" in text
    assert "4,321 optimizer steps" in text and "learning rate 2e-05" in text
    assert "entailment, neutral, contradiction (0, 1, 2)" in text
    assert "not truth in the world" in text
    assert "it says nothing about this model" in text.lower()
    assert "window_sentences=3" in text and "window_stride=2" in text
    # the fixture's selection leaves out two candidates of configs/aligner/train.yaml
    absent = "`jhu-clsp/mmBERT-base`, `FacebookAI/xlm-roberta-large`"
    assert f"**Planned candidates that are not in this selection:** {absent}." in text
    assert "The margin over the runner-up is" in text
    assert "Test-set results: **not reported**" in text
    assert "**No native reviewer:** Bengali, Kannada." in text
    assert "No translated RAGTruth pairs were used for Bengali, Kannada" in text
    assert "Not a held-out score" not in text
    assert not re.search(r"\bNone\b|\bnan\b|TODO|INSERT", text)


def test_loading_example_runs_against_the_repo_api(inputs, monkeypatch):
    import indichallu.detection.align as align

    calls = []

    class Fake(align.HFNLIModel):
        def __init__(self, model_id, revision, max_length=512):
            calls.append((model_id, revision, max_length))

        def predict(self, items):
            calls.append(items)
            return np.array([[0.1, 0.8, 0.1]])

    monkeypatch.setattr(align, "HFNLIModel", Fake)
    assert run(inputs) == 0
    exec(re.search(r"```python\n(.*?)```", card(inputs), re.S)[1], {})
    assert calls[0] == ("someone/aligner", "v1.0", 512)
    assert len(calls[1]) == 1 and "21" in calls[1][0][1]


def test_a_kept_nli_head_and_its_contamination_are_stated(inputs):
    selection = json.loads((inputs / "selection.json").read_text("utf-8"))
    selection["selected"] = "mdeberta-nli"
    dump(inputs / "selection.json", selection)
    assert run(inputs, n=2) == 0
    text = card(inputs)
    assert "keeps the output order of its base model" in text and "(0, 1, 2)" not in text
    assert "**Not a held-out score:**" in text


def test_missing_or_mismatched_inputs_stop_with_their_name(inputs, capsys):
    def fails(message, *extra, **kw):
        assert run(inputs, *extra, **kw) == 1
        assert message in capsys.readouterr().err
        assert not (inputs / "out").exists()

    # the folder of a candidate that was not selected
    fails("run_id differs", n=1)

    def restoring(path, change, message):
        before = path.read_text("utf-8")
        edit(path, change)
        fails(message)
        path.write_text(before, encoding="utf-8")

    meta = inputs / "run-0" / "meta.json"
    restoring(meta, lambda x: x["git"].update(dirty=True), "made with uncommitted changes")
    restoring(meta, lambda x: x["git"].pop("dirty"), "missing field git.dirty")
    restoring(meta, lambda x: x["git"].update(commit="d" * 40), "its commit differs")
    restoring(meta, lambda x: x.update(run_id="other"), "not the completed run")
    m, d, s = inputs / "run-0" / "metrics.json", inputs / "data.json", inputs / "selection.json"
    restoring(
        m,
        lambda x: x["val"]["by_source"]["indicqa"]["by_lang"]["bn"].pop("macro_f1"),
        "missing field val.by_source.indicqa.by_lang.bn.macro_f1",
    )
    restoring(m, lambda x: x["training"].pop("optimizer_steps"), "training.optimizer_steps")
    restoring(d, lambda x: x["files"]["val"].update(sha256="0" * 64), "other pair files")
    restoring(d, lambda x: x["train"]["labels"].pop("kn"), "missing field train.labels.kn")
    restoring(
        d, lambda x: x["train"]["labels"]["kn"].pop("indicqa"), "do not add up to files.train"
    )
    restoring(s, lambda x: x.update(reference=None), "no reference run")
    for path in (m, d, s, meta, inputs / "run-0" / "config.yaml"):
        kept = path.read_text("utf-8")
        path.unlink()
        fails(f"missing input file: {path}")
        path.write_text('{"private": 0.7654321, : [', encoding="utf-8")
        assert run(inputs) == 1
        out = capsys.readouterr()
        assert out.err == f"error: cannot parse input file: {path}\n" and not out.out
        path.write_text(kept, encoding="utf-8")
    assert run(inputs) == 0


def test_a_tie_is_called_a_tie_not_a_negative_margin(inputs):
    def tie(sel):
        first, second = sel["ranking"][:2]
        second["rounded"] = first["rounded"]
        sel["margin_over_runner_up"] = -0.0004

    edit(inputs / "selection.json", tie)
    assert run(inputs) == 0
    text = card(inputs)
    assert "a tie at 3 decimals, so the one with fewer parameters" in text
    assert "margin over the runner-up" not in text and "-0.0004" not in text


def test_pending_and_unreviewed_prompts_are_listed_apart(inputs, monkeypatch):
    review = inputs / "review.yaml"
    dump(review, {x: {"status": s} for x, s in
                  (("hi", "approved"), ("bn", "unreviewed"), ("kn", "pending"))})  # fmt: skip
    monkeypatch.setattr(mc, "REVIEW", review)
    assert run(inputs) == 0
    text = card(inputs)
    assert "**No native reviewer:** Bengali." in text
    assert "**Native review pending:** Kannada." in text


def test_card_cannot_be_written_where_git_would_see_it(tmp_path):
    for bad in ("README.md", "docs/model_card.md", "models/../README.md"):
        with pytest.raises(mc.CardError, match="must be under models/"):
            mc.check_out(ROOT / bad)
    mc.check_out(ROOT / "models" / "aligner" / "x" / "README.md")
    mc.check_out(tmp_path / "README.md")


def test_every_candidate_and_dataset_is_in_resources():
    resources = mc.RESOURCES.read_text("utf-8")
    for c in ta.load_config()[2]:
        mc.check_recorded(c.model_id, c.revision, resources)
    with pytest.raises(mc.CardError, match="no row for"):
        mc.check_recorded("google/muril-base-cased", "0" * 40, resources)


def test_committed_data_summary_gives_a_data_section():
    names = {c: lang.name for c, lang in mc.load_languages().items()}
    text, ids = mc.data_section(
        mc.Doc(mc.DATA_SUMMARY), names, mc.RESOURCES.read_text(encoding="utf-8")
    )
    n = json.loads(mc.DATA_SUMMARY.read_text("utf-8"))["files"]["train"]["pairs"]
    assert f"{n:,} premise-hypothesis pairs" in text and len(ids) == 2
