"""Objective 05 figures (T75). Every number here is made up and stays in tmp_path."""

import importlib.util
import json
from pathlib import Path

import pytest

from indichallu.languages import load_languages

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "retrieval_vs_halluc", ROOT / "analysis" / "retrieval_vs_halluc.py"
)
rvh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rvh)

LANGS = list(load_languages())


def make_inputs():
    """Recall rises and the hallucination rate falls from language to language."""
    run = {"split": "test", "run_id": "made-up", "git_commit": "0" * 40, "dirty": False}
    steps = dict(zip(LANGS, range(len(LANGS)), strict=True))
    return {
        "retrieval": {
            **run,
            "chosen": "other",
            "embedders": {
                "emb": {
                    "per_language": {
                        lang: {"recall@3": 0.5 + i / 20, "ndcg@3": 0.4 + i / 20, "mrr": 0.5}
                        for lang, i in steps.items()
                    }
                },
                "other": {"per_language": {}},
            },
        },
        "rates": {
            **run,
            "embedder": "emb",
            "source": "natural",
            "condition": "natural",
            "labelled_by": "nobody",
            "generators": ["made-up"],
            "per_language": {lang: {"n": 20, "positives": 10 - i} for lang, i in steps.items()},
        },
        "detector": {
            **run,
            "embedder": "emb",
            "system": "made-up",
            "source": "injected",
            "per_language": {
                lang: {"auroc": 0.6 + i / 40, "balanced_accuracy": 0.6} for lang, i in steps.items()
            },
        },
    }


@pytest.fixture
def inputs():
    return make_inputs()


def cli(tmp_path, inputs, *extra):
    argv = ["--out", str(tmp_path / "out"), *extra]
    for what, data in inputs.items():
        path = tmp_path / f"{what}.json"
        if data is not None:
            path.write_text(json.dumps(data), encoding="utf-8")
        argv += [f"--{what}", str(path)]
    return rvh.main(argv)


def test_writes_figures_and_the_values_behind_them(tmp_path, inputs):
    assert cli(tmp_path, inputs) == 0
    out = tmp_path / "out"
    for name in ("objective05_hallucination.png", "objective05_detector.png"):
        assert (out / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    result = json.loads((out / "objective05.json").read_text(encoding="utf-8"))
    assert [r["lang"] for r in result["languages"]] == LANGS
    hi = result["languages"][0]
    assert (hi["recall@3"], hi["hallucination_rate"], hi["resource_level"]) == (0.5, 0.5, 4)
    tau = result["kendall_tau_b"]
    assert tau["n"] == 9 and tau["descriptive"] is True
    assert tau["values"]["hallucination_rate"]["recall@3"] == pytest.approx(-1)
    assert tau["values"]["hallucination_rate"]["mrr"] is None  # constant: undefined
    assert tau["values"]["auroc"]["ndcg@3"] == pytest.approx(1)
    assert result["inputs"]["detector"]["system"] == "made-up"


def test_same_inputs_give_the_same_files(tmp_path, inputs):
    files = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        assert cli(tmp_path / name, inputs) == 0
        files.append({p.name: p.read_bytes() for p in (tmp_path / name / "out").iterdir()})
    assert files[0] == files[1] and len(files[0]) == 3


def test_tau_b_corrects_for_ties():
    # 5 pairs: 4 concordant, 0 discordant, of 6; one tie in x, one in y: 4 / sqrt(5 * 5)
    assert rvh.tau_b([1, 1, 2, 3], [1, 2, 3, 3]) == pytest.approx(0.8)
    assert rvh.tau_b([1, 2], [1, 2]) is None
    assert rvh.tau_b([1, 1, 1], [1, 2, 3]) is None


@pytest.mark.parametrize("what", ["retrieval", "rates", "detector"])
def test_missing_file_or_language_is_refused(tmp_path, inputs, capsys, what):
    assert cli(tmp_path, {**inputs, what: None}) == 2
    assert f"{what}: no file" in capsys.readouterr().err
    data = inputs[what]
    block = data["embedders"]["emb"] if what == "retrieval" else data
    del block["per_language"]["pa"]
    assert cli(tmp_path, inputs) == 2
    assert f"{what}: no results for 'pa'" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    # leaving a language out is possible, but only by naming the others
    assert cli(tmp_path, inputs, "--languages", "hi", "mr", "bn") == 0


@pytest.mark.parametrize(
    ("what", "key", "value", "message"),
    [
        ("rates", "source", "injected", "must be 'natural'"),
        ("rates", "condition", "gold_only", "must be 'natural'"),
        ("rates", "labelled_by", None, "missing 'labelled_by'"),
        ("rates", "embedder", "unknown", "detector used 'emb'"),
        ("retrieval", "split", "val", "retrieval is on split 'val'"),
        ("detector", "split", "val", "detector is on split 'val'"),
        ("detector", "source", None, "missing 'source'"),
        ("detector", "dirty", True, "uncommitted"),
        ("detector", "run_id", None, "missing 'run_id'"),
    ],
)
def test_inputs_that_do_not_belong_together_are_refused(
    tmp_path, inputs, capsys, what, key, value, message
):
    inputs[what][key] = value
    assert cli(tmp_path, inputs) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("what", "key", "value"),
    [
        ("rates", "n", 0),
        ("rates", "positives", 21),
        ("rates", "positives", None),
        ("detector", "auroc", None),
        ("detector", "balanced_accuracy", 1.5),
    ],
)
def test_undefined_values_are_refused(tmp_path, inputs, capsys, what, key, value):
    inputs[what]["per_language"]["ta"][key] = value
    assert cli(tmp_path, inputs) == 2
    assert "ta has" in capsys.readouterr().err


def test_reads_the_committed_retrieval_summary():
    """The real file from run_retrieval_eval.py fits; the rates here are made up."""
    inputs = make_inputs()
    path = ROOT / "results" / "m1" / "retrieval_val.json"
    inputs["retrieval"] = real = json.loads(path.read_text(encoding="utf-8"))
    for what in ("rates", "detector"):
        inputs[what].update(split="val", embedder="bge-m3")
    rows = rvh.combine(**inputs, languages=LANGS)
    per_language = real["embedders"]["bge-m3"]["per_language"]
    assert [r["recall@3"] for r in rows] == [per_language[lang]["recall@3"] for lang in LANGS]


def test_labels_of_close_points_do_not_overlap():
    fig, ax = rvh.plt.subplots(figsize=(3, 3))
    xs, ys = [1, 1, 1, 1, 2], [0.50, 0.50, 0.505, 0.51, 0.9]
    ax.scatter(xs, ys)
    ax.margins(0.18)
    fig.canvas.draw()
    rvh.label_points(ax, xs, ys, ["te", "kn", "ml", "gu", "hi"])
    boxes = [t.get_window_extent() for t in ax.texts]
    rvh.plt.close(fig)
    assert len(boxes) == 5
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[:i])
