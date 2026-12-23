"""T70 / D-079: from two annotators' saves to the gold file. All data here is made up."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from indichallu.annotate import core
from indichallu.data.schema import Record, RetrievedPassage, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_gold", ROOT / "scripts" / "build_gold.py")
bg = importlib.util.module_from_spec(spec)
sys.modules["build_gold"] = bg  # dataclasses look the module up
spec.loader.exec_module(bg)

SAMPLE = "a" * 64
WRONG = {"type": "NUMERICAL", "relation": "conflict"}


def record(i, model="org/real"):
    return Record.model_validate(
        {
            "id": f"hi-g{i:03d}",
            "lang": "hi",
            "split": "test",
            "source": "natural",
            "question": f"प्रश्न {i // 2}?",
            "retrieved": [
                RetrievedPassage(
                    passage_id="p", text=f"गाँव में {i} लोग हैं।", score=0.5, rank=1, is_gold=True
                )
            ],
            "generator": {
                "model": model,
                "revision": "r",
                "decoding": {"temperature": 0, "max_new_tokens": 8},
            },
            "answer": f"गाँव में {900 + i} लोग हैं।",
            "sample_id": SAMPLE,
        }
    )


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Ten answers: 0-3 for both annotators, 4-6 for a1 only, 7-9 for a2 only."""
    write_jsonl([record(i) for i in range(10)], tmp_path / "gold-hi.jsonl")
    for n, ids in ((1, [0, 1, 2, 3, 4, 5, 6]), (2, [0, 1, 2, 3, 7, 8, 9])):
        write_jsonl([record(i, "blind") for i in ids], tmp_path / f"gold-hi-set{n}.jsonl")
    monkeypatch.setattr(bg, "FOLDER", tmp_path)
    return tmp_path


def save(folder, items, annotator, labels):
    """``labels``: number -> "faithful", "hallucinated" or "flag"."""
    ordered, _ = core.load_items(folder / f"{items}.jsonl")
    store = core.Store(folder / f"{items}.{annotator}.jsonl")
    for item in ordered:
        label = labels.get(int(item.id[-3:]))
        if label is None:
            continue
        at = item.answer.index("9")
        spans = [{"start": at, "end": at + 3, **WRONG}] if label == "hallucinated" else []
        flag = label == "flag"
        store.save(
            core.make_annotation(
                item, annotator, None if flag else label, spans, flag, "क्यों" if flag else ""
            )
        )


def annotate(folder, a=None, b=None):
    """Both label everything hallucinated, except as given."""
    save(folder, "gold-hi-set1", "a1", dict.fromkeys(range(10), "hallucinated") | (a or {}))
    save(folder, "gold-hi-set2", "a2", dict.fromkeys(range(10), "hallucinated") | (b or {}))


def test_disagreements_and_flags_are_adjudicated_and_the_gold_set_is_complete(folder, capsys):
    annotate(folder, a={1: "faithful", 5: "flag"}, b={3: "flag"})
    assert bg.main(["adjudicate", "--lang", "hi"]) == 0
    assert "3 of 10" in capsys.readouterr().out
    items = list(read_jsonl(folder / "gold-hi-adjudication.jsonl"))
    assert [r.id for r in items] == ["hi-g001", "hi-g003", "hi-g005"]
    assert {r.generator.model for r in items} == {"blind"} and not any(r.labels for r in items)
    sheet = (folder / "gold-hi-adjudication.md").read_text(encoding="utf-8")
    assert "third person who gives the final label" in sheet  # nobody agrees on one (D-079)
    assert "together" not in sheet and "Agreed label" not in sheet
    assert "## hi-g001" in sheet and "## hi-g005\n\n- **a1**: no label" in sheet and "क्यों" in sheet

    assert bg.main(["build", "--lang", "hi"]) == 2  # no decisions yet
    assert "exactly one save file" in capsys.readouterr().err
    save(folder, "gold-hi-adjudication", "adj", {1: "faithful", 3: "hallucinated"})
    assert bg.main(["build", "--lang", "hi"]) == 2
    assert "1 answers not saved yet" in capsys.readouterr().err
    save(folder, "gold-hi-adjudication", "adj", {5: "flag"})
    assert bg.main(["build", "--lang", "hi"]) == 2
    assert "still open" in capsys.readouterr().err
    save(folder, "gold-hi-adjudication", "adj", {5: "faithful"})
    assert bg.main(["build", "--lang", "hi"]) == 0

    gold = list(read_jsonl(folder / "gold-hi-labelled.jsonl"))
    assert len(gold) == 10 and {r.generator.model for r in gold} == {"org/real"}
    faithful = [r.id for r in gold if r.labels.response.value == "faithful"]
    assert faithful == ["hi-g001", "hi-g005"]
    report = json.loads((folder / "gold-hi-labelled.report.json").read_text(encoding="utf-8"))
    assert report["adjudicated_because"] == {"different labels": 1, "flagged": 2}
    assert report["labels"] == {"faithful": 2, "hallucinated": 8}
    # only the labels were added to the sampled answers
    bare = [r.model_copy(update={"labels": None}) for r in gold]
    assert bare == list(read_jsonl(folder / "gold-hi.jsonl"))


def test_without_disagreement_there_is_nothing_to_adjudicate(folder, capsys):
    annotate(folder)
    assert bg.main(["adjudicate", "--lang", "hi"]) == 0
    assert "0 of 10" in capsys.readouterr().out
    assert [p.name for p in folder.glob("*adjudication*")] == ["gold-hi-adjudication.json"]
    assert bg.main(["build", "--lang", "hi"]) == 0
    assert bg.main(["build", "--lang", "hi"]) == 0  # the same result again is fine


def test_unfinished_or_changed_annotation_stops(folder, capsys):
    save(folder, "gold-hi-set1", "a1", dict.fromkeys(range(10), "faithful"))
    save(folder, "gold-hi-set2", "a2", {0: "faithful"})
    assert bg.main(["adjudicate", "--lang", "hi"]) == 2
    assert "6 answers not saved yet" in capsys.readouterr().err
    save(folder, "gold-hi-set2", "a2", dict.fromkeys(range(10), "faithful") | {1: "flag"})
    assert bg.main(["adjudicate", "--lang", "hi"]) == 0
    save(folder, "gold-hi-adjudication", "adj", {1: "faithful"})
    save(folder, "gold-hi-set2", "a2", {2: "hallucinated"})  # a late change
    capsys.readouterr()
    assert bg.main(["build", "--lang", "hi"]) == 2
    assert "changed since adjudicate ran" in capsys.readouterr().err
    assert bg.main(["adjudicate", "--lang", "hi"]) == 2  # the old sheet is not replaced
    assert "decisions on earlier labels" in capsys.readouterr().err


@pytest.mark.parametrize(("second", "adjudicator"), [("a1", "adj"), ("a2", "a2")])
def test_every_role_has_its_own_pseudonym(folder, capsys, second, adjudicator):
    save(folder, "gold-hi-set1", "a1", dict.fromkeys(range(10), "faithful"))
    save(folder, "gold-hi-set2", second, dict.fromkeys(range(10), "hallucinated"))
    if second == "a2":
        assert bg.main(["adjudicate", "--lang", "hi"]) == 0
        save(folder, "gold-hi-adjudication", adjudicator, dict.fromkeys(range(10), "faithful"))
    assert bg.main(["build", "--lang", "hi"]) == 2
    err = capsys.readouterr().err
    assert "labelled by 'a1'" in err or "own pseudonym" in err


def test_agreement_uses_the_labels_before_adjudication(folder):
    annotate(folder, a={1: "faithful", 5: "flag"}, b={2: "faithful", 3: "flag"})
    with pytest.raises(ValueError, match="run adjudicate first"):
        bg.agreement_report(folder, ["hi"], n_boot=50)
    bg.main(["adjudicate", "--lang", "hi"])
    report = bg.agreement_report(folder, ["hi"], n_boot=50)
    assert report["double_without_both_labels"] == {"hi": 1}
    assert report["pooled"]["items_both"] == 3  # 0, 1 and 2; never the single answers
    headline = report["headline"]["pooled"]["response_kappa"]
    assert headline["value"] == report["pooled"]["response"]["kappa"] == pytest.approx(-0.5)
    alpha = report["headline"]["per_language"]["hi"]["span_alpha_token"]["value"]
    assert alpha == report["per_language"]["hi"]["spans"]["alpha_token"]


def test_a_label_changed_after_adjudication_stops_the_build(folder, capsys):
    """The same answers stay disputed, or none is any more: both are noticed (CodeRabbit, #173)."""
    annotate(folder, a={1: "faithful"})
    assert bg.main(["build", "--lang", "hi"]) == 2
    assert "run adjudicate first" in capsys.readouterr().err
    assert bg.main(["adjudicate", "--lang", "hi"]) == 0
    save(folder, "gold-hi-adjudication", "adj", {1: "faithful"})
    for late in ("refusal", "faithful"):
        save(folder, "gold-hi-set2", "a2", {1: late})
        capsys.readouterr()
        assert bg.main(["build", "--lang", "hi"]) == 2
        assert "changed since adjudicate ran" in capsys.readouterr().err


def test_a_flagged_final_decision_is_not_final(folder, capsys):
    annotate(folder, a={1: "faithful"})
    bg.main(["adjudicate", "--lang", "hi"])
    items, _ = core.load_items(folder / "gold-hi-adjudication.jsonl")
    store = core.Store(folder / "gold-hi-adjudication.adj.jsonl")
    store.save(core.make_annotation(items[0], "adj", "faithful", [], True, "not sure"))
    assert bg.main(["build", "--lang", "hi"]) == 2
    assert "still open" in capsys.readouterr().err
    assert not (folder / "gold-hi-labelled.jsonl").exists()


def test_a_cut_off_save_is_reported_and_never_repaired(folder, capsys):
    annotate(folder)
    path = folder / "gold-hi-set1.a1.jsonl"
    cut = path.read_bytes()[:-20]
    path.write_bytes(cut)
    assert bg.main(["adjudicate", "--lang", "hi"]) == 2
    assert "cut off" in capsys.readouterr().err and path.read_bytes() == cut


def test_a_failed_write_leaves_no_file(folder, monkeypatch):
    write = Path.write_text

    def fail_on_the_second(self, *args, **kwargs):
        if self.name == ".b.tmp":
            raise OSError("disk full")
        return write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_on_the_second)
    with pytest.raises(OSError, match="disk full"):
        bg.write_new({folder / "a": "x", folder / "b": "y"})
    assert not [p for p in folder.iterdir() if p.name in ("a", "b", ".a.tmp", ".b.tmp")]


def test_a_language_without_comparable_answers_is_shown(folder):
    annotate(folder, a=dict.fromkeys(range(4), "flag"))
    bg.main(["adjudicate", "--lang", "hi"])
    report = bg.agreement_report(folder, ["hi"], n_boot=5)
    assert report["per_language"]["hi"]["items_both"] == 0
    assert report["headline"]["per_language"]["hi"]["response_kappa"] is None


def test_after_a_late_change_the_old_decision_is_not_used_again(folder, capsys):
    """Moving only the files that the first error names must not be enough (Claude, #173)."""
    annotate(folder, a={1: "faithful"})
    bg.main(["adjudicate", "--lang", "hi"])
    save(folder, "gold-hi-adjudication", "adj", {1: "faithful"})
    save(folder, "gold-hi-set2", "a2", {1: "refusal"})
    capsys.readouterr()
    for name in ("gold-hi-adjudication.json", "gold-hi-adjudication.md"):
        assert bg.main(["adjudicate", "--lang", "hi"]) == 2
        assert "gold-hi-adjudication.adj.jsonl" in capsys.readouterr().err
        (folder / name).unlink()
    assert bg.main(["adjudicate", "--lang", "hi"]) == 2
    (folder / "gold-hi-adjudication.adj.jsonl").unlink()
    assert bg.main(["adjudicate", "--lang", "hi"]) == 0
    assert bg.main(["build", "--lang", "hi"]) == 2  # a new decision is needed
    save(folder, "gold-hi-adjudication", "adj", {1: "faithful"})
    assert bg.main(["build", "--lang", "hi"]) == 0
    assert bg.main(["adjudicate", "--lang", "hi"]) == 0  # nothing changed: allowed
    assert len(bg.agreement_report(folder, ["hi"], n_boot=5)["saves_sha256"]) == 2


def test_labels_changed_after_talking_never_count_as_agreement(folder):
    annotate(folder, a={1: "faithful"})
    bg.main(["adjudicate", "--lang", "hi"])
    before = bg.agreement_report(folder, ["hi"], n_boot=5)
    save(folder, "gold-hi-set1", "a1", {1: "hallucinated"})  # now the same as a2
    for path in folder.glob("gold-hi-adjudication*"):
        path.unlink()
    assert bg.main(["adjudicate", "--lang", "hi"]) == 0  # the whole step again
    after = bg.agreement_report(folder, ["hi"], n_boot=5)
    assert after == before and after["pooled"]["response"]["observed"] == 0.75
    assert bg.main(["build", "--lang", "hi"]) == 0  # the gold label does follow the change


def test_a_half_written_first_pass_is_made_again(folder, monkeypatch):
    """Dying between the two copies must not leave one annotator's labels (CodeRabbit, #173)."""
    annotate(folder, a={1: "faithful"})
    write = Path.write_bytes

    def die_on_the_second(self, data):
        if "set2" in self.name:
            raise RuntimeError("killed")
        return write(self, data)

    with monkeypatch.context() as m:
        m.setattr(Path, "write_bytes", die_on_the_second)
        with pytest.raises(RuntimeError, match="killed"):
            bg.main(["adjudicate", "--lang", "hi"])
    assert not list(folder.glob("gold-hi-adjudication*"))  # nobody saw a disagreement yet
    assert bg.main(["adjudicate", "--lang", "hi"]) == 0
    assert [p.name for p in (folder / bg.FIRST_PASS).iterdir()] == ["hi"]
    assert bg.agreement_report(folder, ["hi"], n_boot=5)["pooled"]["items_both"] == 4


def test_the_first_pass_holds_the_saves_that_were_checked(folder):
    annotate(folder)
    a, b = bg.load_sides(folder, "hi")
    save(folder, "gold-hi-set1", "a1", {1: "faithful"})  # saved while adjudicate runs
    bg.keep_first_pass(folder, "hi", a, b)
    kept = bg.load_sides(folder, "hi", folder / bg.FIRST_PASS / "hi")
    assert [x.sha256 for x in kept] == [a.sha256, b.sha256]


def test_a_superseded_gold_file_is_not_current(folder):
    """A refused rebuild leaves the old file; the test run must not take it (CodeRabbit, #173)."""
    annotate(folder, a={1: "faithful"})
    bg.main(["adjudicate", "--lang", "hi"])
    save(folder, "gold-hi-adjudication", "adj", {1: "faithful"})
    assert bg.main(["build", "--lang", "hi"]) == 0
    gold = folder / "gold-hi-labelled.jsonl"
    bg.check_current(gold, "hi")
    save(folder, "gold-hi-adjudication", "adj", {1: "refusal"})  # another final decision
    assert bg.main(["build", "--lang", "hi"]) == 2 and gold.exists()
    with pytest.raises(ValueError, match="does not have the labels"):
        bg.check_current(gold, "hi")
    save(folder, "gold-hi-set2", "a2", {2: "refusal"})  # an annotator's label
    with pytest.raises(ValueError, match="changed since adjudicate ran"):
        bg.check_current(gold, "hi")
