"""Objective 05 figures (T75). Every number here is made up and stays in tmp_path."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from indichallu.languages import load_languages

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "retrieval_vs_halluc", ROOT / "analysis" / "retrieval_vs_halluc.py"
)
rvh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rvh)

LANGS = list(load_languages())


def counts(hallucinated, labelled=40, refusals=8, dropped=2):
    return {
        "generated": labelled + refusals + dropped,
        "refusals": refusals,
        "dropped": dropped,
        "faithful": labelled - hallucinated,
        "hallucinated": hallucinated,
    }


def make_inputs():
    """Recall rises and the hallucination rate falls from language to language."""
    run = {"split": "test", "run_id": "made-up", "git_commit": "0" * 40, "dirty": False}
    ci = {"ci": {"level": 0.95, "groups": "question"}}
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
            **ci,
            "per_language": {
                lang: {
                    "labelled_by": "nobody",
                    # 80 labelled answers of gen-b do not outweigh the 40 of gen-a
                    "generators": {"gen-a": counts(20 - i), "gen-b": counts(20 - 2 * i, 80, 20, 0)},
                    "ci": {"hallucination_rate": [0.1, 0.6], "refusal_rate": [0.1, 0.3]},
                }
                for lang, i in steps.items()
            },
        },
        "detector": {
            **run,
            "embedder": "emb",
            "system": "made-up",
            "source": "injected",
            **ci,
            "per_language": {
                lang: {
                    "n": 100 + i,
                    "auroc": 0.6 + i / 40,
                    "balanced_accuracy": 0.6,
                    "ci": {"auroc": [0.5, 0.9], "balanced_accuracy": [0.5, 0.7]},
                }
                for lang, i in steps.items()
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
    assert (hi["recall@3"], hi["resource_level"]) == (0.5, 4)
    # equal weight: (20/40 + 20/80) / 2 and (8/50 + 20/100) / 2, not the pooled 40/120, 28/150
    assert hi["hallucination_rate"] == 0.375 and hi["refusal_rate"] == pytest.approx(0.18)
    assert (hi["n_generated"], hi["n_labelled"], hi["n_dropped"]) == (150, 120, 2)
    assert hi["generators"]["gen-b"]["hallucination_rate"] == 0.25
    assert hi["generators"]["gen-a"]["dropped"] == 2
    assert hi["ci"]["refusal_rate"] == [0.1, 0.3]
    assert result["generators"] == ["gen-a", "gen-b"] and result["labelled_by"] == "nobody"
    assert "all answerable questions" in result["scope"]
    assert result["omitted_languages"] == []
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
    result = json.loads((tmp_path / "out" / "objective05.json").read_text(encoding="utf-8"))
    assert result["omitted_languages"] == ["ta", "te", "kn", "ml", "gu", "pa"]
    assert "omitted: ta, te, kn, ml, gu, pa" in rvh.describe_languages(result["languages"])


@pytest.mark.parametrize(
    ("what", "key", "value", "message"),
    [
        ("rates", "source", "injected", "must be 'natural'"),
        ("rates", "condition", "gold_only", "must be 'natural'"),
        ("rates", "ci", None, "missing 'ci'"),
        ("detector", "ci", {"level": 0.9, "groups": "question"}, "ci is"),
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
    ("what", "path", "value", "message"),
    [
        ("rates", [], 0.3, "the entry of 'ta' is not a JSON object"),
        ("retrieval", [], [], "the entry of 'ta' is not a JSON object"),
        ("rates", ["labelled_by"], "someone else", "labelled_by differs"),
        ("rates", ["labelled_by"], None, "missing 'labelled_by'"),
        ("rates", ["generators"], {"gen-a": counts(5)}, "generators differs"),
        ("rates", ["generators"], ["gen-a"], "counts for each generator"),
        ("rates", ["generators", "gen-a"], 3, "is not a JSON object"),
        ("rates", ["generators", "gen-a", "dropped"], 3, "is not generated"),
        ("rates", ["generators", "gen-a", "refusals"], None, "whole numbers"),
        ("rates", ["generators", "gen-a"], counts(5, labelled=29), "need at least 30"),
        ("rates", ["ci"], None, "missing 'ci'"),
        ("rates", ["ci", "refusal_rate"], None, "no interval"),
        ("rates", ["ci", "hallucination_rate"], [0.5, 0.6], "outside its interval"),
        ("detector", ["n"], 29, "need at least 30"),
        ("detector", ["auroc"], None, "ta has auroc"),
        ("detector", ["balanced_accuracy"], 1.5, "ta has balanced_accuracy"),
        ("detector", ["ci", "auroc"], [0.5, None], "ta has auroc"),
    ],
)
def test_bad_language_entries_are_refused(tmp_path, inputs, capsys, what, path, value, message):
    data = inputs[what]
    node = (data["embedders"]["emb"] if what == "retrieval" else data)["per_language"]
    *parents, last = ["ta", *path]
    for key in parents:
        node = node[key]
    node[last] = value
    assert cli(tmp_path, inputs) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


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


def test_languages_of_one_class_are_drawn_side_by_side():
    rows = [{"resource_level": level, "mrr": 0.5} for level in (1, 4, 1)]
    assert rvh.x_positions(rows, "resource_level") == pytest.approx([0.91, 4, 1.09])
    assert rvh.x_positions(rows, "mrr") == [0.5, 0.5, 0.5]


def test_labels_of_close_points_do_not_overlap():
    fig, ax = rvh.plt.subplots(figsize=(3, 3))
    xs, ys = [1, 1, 1, 1, 2], [0.50, 0.50, 0.505, 0.51, 0.9]
    ax.scatter(xs, ys)
    ax.margins(0.18)
    fig.canvas.draw()
    intervals = [[y - 0.01, y + 0.01] for y in ys]
    rvh.label_points(ax, xs, ys, ["te", "kn", "ml", "gu", "hi"], intervals)
    names = [t for t in ax.texts if t.get_text()]
    boxes = [t.get_window_extent() for t in names]
    lines = {t.xy for t in ax.texts if not t.get_text()}
    points = ax.transData.transform(list(zip(xs, ys, strict=True)))
    rvh.plt.close(fig)
    assert len(boxes) == 5
    for i, box in enumerate(boxes):  # nearest to its own point, or joined to it by a line
        gaps = [
            max(box.x0 - x, x - box.x1, 0) ** 2 + max(box.y0 - y, y - box.y1, 0) ** 2
            for x, y in points
        ]
        assert gaps[i] <= min(gaps) + 1e-6 or (xs[i], ys[i]) in lines
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[:i])


@pytest.mark.parametrize("value", [5, ["bge-m3"]])
@pytest.mark.parametrize(
    ("what", "key"),
    [("retrieval", "embedders"), ("rates", "per_language"), ("detector", "per_language")],
)
def test_a_block_that_is_not_an_object_is_a_clean_error(what, key, value):
    inputs = make_inputs()
    inputs[what][key] = value
    with pytest.raises(ValueError, match="JSON object"):
        rvh.combine(**inputs, languages=LANGS)


def test_a_label_far_from_a_crowded_point_is_joined_to_it_from_its_edge():
    fig, ax = rvh.plt.subplots(figsize=(3, 3))
    angles = [2 * np.pi * k / 8 for k in range(8)]
    xs = [0.5, *(0.5 + 0.03 * np.cos(a) for a in angles), 0, 1]
    ys = [0.5, *(0.5 + 0.03 * np.sin(a) for a in angles), 0, 1]
    ax.scatter(xs, ys)
    fig.canvas.draw()
    rvh.label_points(ax, xs, ys, [f"l{i}" for i in range(11)], [[y, y] for y in ys])
    names = {t.xy: t.get_window_extent() for t in ax.texts if t.get_text()}
    lines = [t for t in ax.texts if not t.get_text()]
    assert lines
    for line in lines:
        box = names[line.xy]
        point = ax.transData.transform(line.xy)
        x, y = point + np.array(line.get_position()) * fig.dpi / 72
        assert box.x0 - 0.01 <= x <= box.x1 + 0.01 and box.y0 - 0.01 <= y <= box.y1 + 0.01
        # on the border, not inside
        assert min(abs(x - box.x0), abs(x - box.x1), abs(y - box.y0), abs(y - box.y1)) < 0.01
    rvh.plt.close(fig)
