"""scripts/train_aligner.py end to end on CPU with tiny models (T63, D-053).

The tiny models are built here from a config and a word-level tokenizer, so nothing is
downloaded. The toy task puts the label in the hypothesis ("yes", "maybe", "no"), which a
one-layer model learns in a few steps.
"""

import importlib.util
import json
import random
import shutil
from pathlib import Path

import pytest
import yaml

from indichallu.data.synth.aligner_pairs import LABELS, NLIPair, write_pairs
from indichallu.detection.aligner_train import Candidate, Recipe, encode_pairs, train

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ta", ROOT / "scripts" / "train_aligner.py")
ta = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ta)

WORDS = [f"w{i}" for i in range(20)]
MARK = {"entailment": "yes", "neutral": "maybe", "contradiction": "no"}


def tiny_tokenizer(path: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {
        t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *WORDS, *MARK.values()])
    }
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    fast.save_pretrained(path)
    return fast, len(vocab)


def tiny_models(root: Path) -> tuple[Path, Path]:
    """A masked-LM backbone (gets a new head) and an NLI classifier whose labels are in
    another order than ours (keeps its head)."""
    import torch
    from transformers import BertConfig, BertForMaskedLM, BertForSequenceClassification

    torch.manual_seed(0)
    mlm, nli = root / "mlm", root / "nli"
    _, n = tiny_tokenizer(mlm)
    tiny_tokenizer(nli)
    kw = dict(
        vocab_size=n,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        initializer_range=0.2,
    )
    BertForMaskedLM(BertConfig(**kw)).save_pretrained(mlm)
    order = ["contradiction", "entailment", "neutral"]
    BertForSequenceClassification(
        BertConfig(
            **kw,
            num_labels=3,
            id2label=dict(enumerate(order)),
            label2id={lab: i for i, lab in enumerate(order)},
        )
    ).save_pretrained(nli)
    return mlm, nli


def toy_pairs(n, split, rng):
    out = []
    for i in range(n):
        label = LABELS[i % 3]
        lang = "hi" if i % 2 else "mr"
        source = ("indicxnli", "indicqa", "ragtruth")[(i // 3) % 3] if split == "val" else "indicqa"
        premise = " ".join(rng.choices(WORDS, k=rng.randint(3, 12)))
        hyp = f"{rng.choice(WORDS)} {MARK[label]}"
        out.append(NLIPair(premise, hyp, label, lang, split, source, "toy", f"{split}-{i}"))
    return out


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("aligner")
    rng = random.Random(0)
    data = root / "data"
    files = {}
    for name, split, n in (("train", "train", 300), ("val", "val", 36), ("xnli_dev", "val", 12)):
        pairs = toy_pairs(n, split, rng)
        if name == "xnli_dev":
            pairs = [NLIPair(**{**p.__dict__, "source": "indicxnli"}) for p in pairs]
        count, sha = write_pairs(pairs, data / f"{name}.jsonl")
        files[name] = {
            "path": f"data/processed/aligner/{name}.jsonl",
            "pairs": count,
            "sha256": sha,
        }
    summary = root / "aligner_data.json"
    summary.write_text(json.dumps({"files": files, "ragtruth_langs": ["hi", "mr"]}), "utf-8")
    mlm, nli = tiny_models(root)
    raw = yaml.safe_load(ta.CONFIG.read_text("utf-8"))
    cfg = {
        **raw,
        "data_summary": str(summary),
        "recipe": {
            **raw["recipe"],
            "effective_batch": 4,
            "max_length": 32,
            "log_every": 25,
            "length_group": 2,
        },
        "eval_batch_size": 8,
        "candidates": [
            dict(
                name="tiny-new",
                model_id=str(mlm),
                revision="local",
                licence="test",
                lr=1e-2,
                batch_size=2,
                grad_accum=2,
            ),
            dict(
                name="tiny-nli",
                model_id=str(nli),
                revision="local",
                licence="test",
                lr=1e-2,
                batch_size=4,
                grad_accum=1,
            ),
        ],
    }
    config = root / "train.yaml"
    config.write_text(yaml.safe_dump(cfg), "utf-8")
    det = root / "m1.yaml"
    det.write_text(yaml.safe_dump({"nli": {"model_id": str(nli), "revision": "local"}}), "utf-8")
    common = ["--config", str(config), "--data-dir", str(data), "--device", "cpu"]
    common += ["--results-root", str(root / "runs"), "--checkpoint-root", str(root / "ckpt")]
    return {"root": root, "common": common, "det": det, "data": data, "config": config}


def run_dirs(root: Path) -> dict[str, Path]:
    out = {}
    for meta in sorted((root / "runs").glob("*/meta.json")):
        out[json.loads(meta.read_text("utf-8"))["name"]] = meta.parent
    return out


def test_train_reference_and_select_end_to_end(setup):
    s = setup
    assert ta.main(["train", "--candidates", "all", *s["common"]]) == 0
    assert ta.main(["reference", "--detection-config", str(s["det"]), *s["common"]]) == 0
    runs = run_dirs(s["root"])
    assert set(runs) == {"t63-aligner-tiny-new", "t63-aligner-tiny-nli", "t63-aligner-reference"}

    new = json.loads((runs["t63-aligner-tiny-new"] / "metrics.json").read_text("utf-8"))
    kept = json.loads((runs["t63-aligner-tiny-nli"] / "metrics.json").read_text("utf-8"))
    assert new["head"] == "new" and kept["head"] == "kept"
    assert new["training"]["optimizer_steps"] == new["training"]["total_steps"] == 2 * 75
    assert new["selection"]["langs"] == ["hi", "mr"]
    assert set(new["val"]["by_source"]) == {"indicqa", "indicxnli", "ragtruth"}
    assert new["xnli_dev"]["pooled"]["n"] == 12

    log = [json.loads(x) for x in (runs["t63-aligner-tiny-new"] / "train_log.jsonl").open()]
    assert log[-1]["step"] == 150 and log[-1]["loss"] < log[0]["loss"]  # it learned something
    assert log[-1]["lr"] == 0.0  # linear decay to zero
    # the label sits in the hypothesis: a trained model ranks entailment first
    assert new["val"]["pooled"]["auroc_entail"] > 0.9

    # checkpoints: the new head is named in our order, the kept head keeps its own
    for m, order in ((new, list(LABELS)), (kept, ["contradiction", "entailment", "neutral"])):
        conf = json.loads((Path(m["checkpoint"]["path"]) / "config.json").read_text("utf-8"))
        assert [conf["id2label"][str(i)] for i in range(3)] == order
        assert "config.json" in m["checkpoint"]["files"]
    meta = json.loads((runs["t63-aligner-tiny-new"] / "meta.json").read_text("utf-8"))
    assert meta["models"]["backbone"]["revision"] == "local"
    scores = (runs["t63-aligner-tiny-new"] / "val_scores.jsonl").read_text("utf-8").splitlines()
    assert len(scores) == 36 and len(json.loads(scores[0])["probs"]) == 3

    out = s["root"] / "selection.json"
    assert ta.main(["select", "--out", str(out), "--runs", *map(str, runs.values()),
                    "--config", str(s["config"])]) == 0  # fmt: skip
    sel = json.loads(out.read_text("utf-8"))
    assert sel["selected"] in {"tiny-new", "tiny-nli"} and sel["langs"] == ["hi", "mr"]
    assert set(sel["candidates"]) == {"tiny-new", "tiny-nli"}
    assert sel["reference"]["model_id"].endswith("nli")
    assert sel["same_commit"] and len(sel["commits"]) == 1
    assert sel["margin_over_runner_up"] >= 0

    # runs made with another recipe are never ranked together (Claude review on #103)
    other = s["root"] / "other-recipe"
    shutil.copytree(runs["t63-aligner-tiny-nli"], other)
    cfg = yaml.safe_load((other / "config.yaml").read_text("utf-8"))
    cfg["recipe"]["epochs"] = 3
    (other / "config.yaml").write_text(yaml.safe_dump(cfg), "utf-8")
    with pytest.raises(ValueError, match="differ in recipe"):
        ta.select_runs([runs["t63-aligner-tiny-new"], other], s["root"] / "x.json")
    with pytest.raises(ValueError, match="no completed candidate runs"):
        ta.select_runs([runs["t63-aligner-reference"]], s["root"] / "x.json")


def test_timing_run_saves_and_scores_nothing(setup):
    s = setup
    ckpts = set((s["root"] / "ckpt").glob("*")) if (s["root"] / "ckpt").exists() else set()
    assert ta.main(["train", "--candidates", "tiny-new", "--time-steps", "3", *s["common"]]) == 0
    run = run_dirs(s["root"])["t63-aligner-tiny-new-timing"]
    timing = json.loads((run / "timing.json").read_text("utf-8"))
    assert timing["training"]["optimizer_steps"] == 3 and timing["mode"] == "timing"
    assert timing["training"]["estimated_total_seconds"] >= 0
    assert timing["training"]["timing_includes_startup"]  # 3 steps <= the 10 left out
    assert not (run / "metrics.json").exists() and not (run / "val_scores.jsonl").exists()
    assert set((s["root"] / "ckpt").glob("*")) == ckpts
    with pytest.raises(ValueError, match="timing run cannot be selected"):
        ta.select_runs([run], s["root"] / "x.json")


def test_pair_files_must_match_the_committed_hashes(setup, tmp_path):
    s = setup
    for name in ("train", "val", "xnli_dev"):
        (tmp_path / f"{name}.jsonl").write_bytes((s["data"] / f"{name}.jsonl").read_bytes())
    with (tmp_path / "val.jsonl").open("a", encoding="utf-8") as f:
        f.write("\n")
    args = [a if a != str(s["data"]) else str(tmp_path) for a in s["common"]]
    with pytest.raises(ValueError, match="SHA-256 differs"):
        ta.main(["reference", "--detection-config", str(s["det"]), *args])
    (tmp_path / "val.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="val.jsonl is missing"):
        ta.main(["reference", "--detection-config", str(s["det"]), *args])


def test_c5_arms_train_on_matched_pairs_and_compare_per_language(setup, tmp_path):
    s = setup
    summary = json.loads((s["root"] / "aligner_data.json").read_text("utf-8"))
    data = {n: {k: summary["files"][n][k] for k in ("pairs", "sha256")} for n in ta.DATA_FILES}
    sel = tmp_path / "selection.json"
    common = [*s["common"], "--selection", str(sel)]
    # C5 waits for the T63 selection, and trains the selected candidate only
    with pytest.raises(FileNotFoundError, match="after the T63 selection"):
        ta.main(["train", "--candidates", "tiny-new", "--c5-arm", "source-only", *common])
    sel.write_text(json.dumps({"selected": "tiny-new"}), "utf-8")  # Claude review on #109
    with pytest.raises(ValueError, match="not a T63 selection"):
        ta.main(["train", "--candidates", "tiny-new", "--c5-arm", "source-only", *common])
    sel.write_text(json.dumps({"selected": "tiny-nli", "data": data}), "utf-8")
    with pytest.raises(ValueError, match="selected candidate 'tiny-nli'"):
        ta.main(["train", "--candidates", "tiny-new", "--c5-arm", "source-only", *common])
    sel.write_text(json.dumps({"selected": "tiny-new", "data": {**data, "val": {}}}), "utf-8")
    with pytest.raises(ValueError, match="other pair files"):
        ta.main(["train", "--candidates", "tiny-new", "--c5-arm", "source-only", *common])
    sel.write_text(json.dumps({"selected": "tiny-new", "data": data}), "utf-8")
    for arm in ta.C5_ARMS:
        assert ta.main(["train", "--candidates", "tiny-new", "--c5-arm", arm, *common]) == 0
    runs = run_dirs(s["root"])
    own, matched = runs["t73-c5-source-only-tiny-new"], runs["t73-c5-size-matched-tiny-new"]
    m_own = json.loads((own / "metrics.json").read_text("utf-8"))
    m_matched = json.loads((matched / "metrics.json").read_text("utf-8"))
    assert m_own["c5"]["train_langs"] == {"hi": 150}  # the toy train pairs alternate hi, mr
    assert m_matched["c5"]["train_pairs"] == 150 and set(m_matched["c5"]["train_langs"]) == {
        "hi",
        "mr",
    }
    assert m_own["training"]["optimizer_steps"] == 2 * 38  # 150 pairs, batches of 4
    with pytest.raises(ValueError, match="c5 run cannot be selected"):
        ta.select_runs([own], tmp_path / "x.json")

    out = tmp_path / "c5.json"
    assert ta.main(["c5-summary", "--out", str(out), "--runs", str(own), str(matched),
                    "--config", str(s["config"])]) == 0  # fmt: skip
    res = json.loads(out.read_text("utf-8"))
    assert res["source_lang"] == "hi" and res["candidate"] == "tiny-new"
    assert res["primary"] == "val/ragtruth" and res["targets"] == ["mr"]
    assert set(res["views"]) == {"val/ragtruth", "val/indicqa", "xnli_dev/indicxnli"}
    g = res["views"]["val/ragtruth"]["mr"]
    assert g["n"] == 6 and g["gap"] == pytest.approx(g["b"] - g["a"])
    assert res["resource_level"] == {"mr": 2}
    assert res["kendall_tau_b_level_vs_gap"]["tau_b"] is None  # fewer than 3 targets
    with pytest.raises(ValueError, match="one run of each arm"):
        ta.c5_summary([own], ta.load_config(s["config"])[0], tmp_path / "y.json")
    with pytest.raises(ValueError, match="not a C5 arm"):
        ta.c5_summary([own, runs["t63-aligner-tiny-new"]], {}, tmp_path / "y.json")
    with pytest.raises(SystemExit):
        ta.main(["train", "--candidates", "tiny-new", "tiny-nli", "--c5-arm", "size-matched",
                 *common])  # fmt: skip


def test_unknown_or_repeated_candidates_are_refused(setup):
    for names in (["nope"], ["tiny-new", "tiny-new"]):
        with pytest.raises(SystemExit):
            ta.main(["train", "--candidates", *names, *setup["common"]])
    with pytest.raises(SystemExit):
        ta.main(["train", *setup["common"]])
    with pytest.raises(SystemExit):
        ta.main(["select", "--config", str(setup["config"])])


def test_only_the_premise_is_truncated(tmp_path):
    tok, _ = tiny_tokenizer(tmp_path)
    long_premise = " ".join(WORDS * 3)  # 60 words
    feats, stats = encode_pairs(tok, [(long_premise, "w1 yes"), ("w2 w3", "w4 no")], 16)
    first = tok.convert_ids_to_tokens(feats[0]["input_ids"])
    assert len(first) == 16 and first[-3:] == ["w1", "yes", "[SEP]"]
    assert stats == {"premise truncated": 1, "hypothesis truncated": 0, "pairs": 2}
    feats, stats = encode_pairs(tok, [("w2 w3", " ".join(WORDS))], 16)
    assert len(feats[0]["input_ids"]) == 16 and stats["hypothesis truncated"] == 1
    # the chunk size only bounds memory: the encoding does not depend on it
    pairs = [(long_premise, "w1 yes"), ("w2 w3", "w4 no"), ("w5", " ".join(WORDS))] * 3
    assert encode_pairs(tok, pairs, 16, chunk=2) == encode_pairs(tok, pairs, 16)


def test_uneven_micro_batches_give_the_mean_over_examples(tmp_path, monkeypatch):
    """3 + 1 examples in two micro-batches update the weights exactly as one batch of 4
    (CodeRabbit on #103: the old 1/len(accum) weighting gave the lone example half).

    Plain SGD stands in for AdamW here: Adam divides each gradient by its own size, so a
    near-zero gradient that differs only in float summation order gives a full-size
    difference in the update, and the comparison failed on CI's CPU. Under SGD the update
    is proportional to the gradient, which is what this test is about."""
    import torch

    monkeypatch.setattr(torch.optim, "AdamW", torch.optim.SGD)
    from transformers import BertConfig, BertForSequenceClassification

    tok, n = tiny_tokenizer(tmp_path)
    conf = BertConfig(
        vocab_size=n,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=3,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    pairs = [("w1 w2 w3", "w4 yes"), ("w5", "w6 no"), ("w7 w8", "w9 maybe"), ("w10", "w11 yes")]
    feats, _ = encode_pairs(tok, pairs, 32)
    recipe = Recipe(epochs=1, effective_batch=4, max_length=32, warmup_ratio=0.0)
    weights = []
    for batch_size, accum in ((3, 2), (4, 1)):
        torch.manual_seed(0)
        model = BertForSequenceClassification(conf)
        start = torch.cat([p.detach().flatten() for p in model.parameters()])
        c = Candidate("x", "m", "r", "t", 1e-1, batch_size, accum)
        train(model, tok, feats, [0, 2, 1, 0], c, recipe, seed=13, device="cpu", log=lambda r: None)
        weights.append(torch.cat([p.detach().flatten() for p in model.parameters()]))
        assert (weights[-1] - start).abs().max() > 1e-4  # the step did move the weights
    assert torch.allclose(weights[0], weights[1], atol=1e-6)


def test_committed_config_is_d053():
    cfg, recipe, cands = ta.load_config()
    det = yaml.safe_load(ta.DETECTION.read_text("utf-8"))
    assert cfg["seed"] == 13 and recipe.epochs == 2 and recipe.effective_batch == 32
    assert (recipe.warmup_ratio, recipe.weight_decay, recipe.fp16) == (0.1, 0.01, True)
    assert recipe.max_length == det["nli"]["max_length"]
    assert cfg["normalize"]["ascii_digits"] == det["normalize"]["ascii_digits"]
    assert [c.model_id for c in cands] == [
        "google/muril-base-cased",
        "ai4bharat/IndicBERTv2-MLM-only",
        "jhu-clsp/mmBERT-base",
        "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        "FacebookAI/xlm-roberta-large",
    ]
    assert {c.name: c.lr for c in cands}["xlmr-large"] == 1e-5
    assert all(c.lr == 2e-5 for c in cands if c.name != "xlmr-large")
    mdeberta = cands[3]
    assert (mdeberta.model_id, mdeberta.revision) == (
        det["nli"]["model_id"],
        det["nli"]["revision"],
    )
    resources = (ROOT / "docs" / "RESOURCES.md").read_text("utf-8")
    for c in cands:  # each pinned revision is the one recorded in RESOURCES.md
        assert f"`{c.revision[:12]}`" in resources, c.name


@pytest.mark.slow
@pytest.mark.network
def test_real_candidates_load_and_run_without_weights():
    """Each candidate's config and tokenizer at its pinned revision (small files, no
    weights): the model builds with a 3-way output and runs a forward pass (D-053 addendum)."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    from indichallu.detection.aligner_train import head_label_ids

    pairs = [("आयु 21 वर्ष होनी चाहिए। योजना राज्य सरकार की है।", "आयु 21 वर्ष है।")] * 2
    for c in ta.load_config()[2]:
        tok = AutoTokenizer.from_pretrained(c.model_id, revision=c.revision)
        conf = AutoConfig.from_pretrained(c.model_id, revision=c.revision)
        ids = head_label_ids(conf.id2label, conf.num_labels)
        assert (ids is not None) == (c.name == "mdeberta-nli"), c.name
        conf.num_labels = 3
        feats, stats = encode_pairs(tok, pairs, 512)
        assert stats["premise truncated"] == 0 and tok.unk_token_id not in feats[0]["input_ids"]
        model = AutoModelForSequenceClassification.from_config(conf)
        with torch.no_grad():
            logits = model(**tok.pad(feats, return_tensors="pt")).logits
        assert tuple(logits.shape) == (2, 3), c.name
        del model
