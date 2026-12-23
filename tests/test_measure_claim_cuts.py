"""The three Marathi rule sets compared by scripts/measure_claim_cuts.py (D-073)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "measure_claim_cuts", ROOT / "scripts" / "measure_claim_cuts.py"
)
mcc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mcc)

CLAUSES = "राष्ट्रपती भवनात ४ मजले आहेत आणि ३४० खोल्या आहेत."
LIST = "शेतकरी शेतात गहू, ज्वारी आणि बाजरी यांची लागवड करतात."
PAIR = "मानवी शरीराला प्रथिने व जीवनसत्त्वे आवश्यक असतात."


def write_run(runs, name, answers, split="val"):
    folder = runs / name
    folder.mkdir(parents=True)
    lines = [
        json.dumps({"id": f"mr-{i}", "lang": "mr", "split": split, "answer": a})
        for i, a in enumerate(answers)
    ]
    (folder / "records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_counts_and_sheet(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs, "1-t56-a-mr-val-x", [CLAUSES, LIST])
    write_run(runs, "2-t56-b-mr-val-x", [CLAUSES, PAIR])
    write_run(runs, "3-t56-b-mr-test-x", ["never read"], split="test")
    out, sheet = tmp_path / "out.json", tmp_path / "sheet.md"
    mcc.main(["--lang", "mr", "--runs", str(runs), "--out", str(out), "--review", str(sheet)])
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["distinct_answers"] == 3
    assert summary["runs"] == ["1-t56-a-mr-val-x", "2-t56-b-mr-val-x"]
    sets = summary["rule_sets"]
    assert [sets[n]["cuts"] for n in ("every_and_word", "list_guard", "verb_cut")] == [3, 2, 1]
    assert sets["verb_cut"] == {
        "cuts": 1,
        "claims": 4,
        "answers_changed": 2,
        "cuts_removed": 2,
        "cuts_added": 0,
    }
    text = sheet.read_text(encoding="utf-8")
    assert "मजले आहेत **[आणि]** ३४० खोल्या" in text
    assert "प्रथिने **[व]** जीवनसत्त्वे" in text
    assert "never read" not in text


def test_two_sentences_are_not_a_cut():
    answer = "ही योजना राज्य सरकार चालवते. तिचा लाभ सर्वांना मिळतो."
    assert mcc.cuts(answer, mcc.rules_for("mr"), "mr") == []


def test_a_test_split_record_or_no_run_stops_it(tmp_path):
    with pytest.raises(SystemExit, match="no T56"):
        mcc.load_answers(tmp_path, "mr")
    write_run(tmp_path, "1-t56-a-mr-val-x", [LIST], split="test")
    with pytest.raises(SystemExit, match="not a mr val record"):
        mcc.load_answers(tmp_path, "mr")


def test_a_kept_cut_is_the_same_cut_when_its_demonstrative_is_dropped():
    """Without the second cut the claim after the first is longer and loses its ते."""
    answer = "राष्ट्रपती भवनात ४ मजले आहेत आणि ते मोठे पक्षी आणि इतर प्राणी पाहतात."
    counts, found = mcc.measure([answer], mcc.rule_sets(mcc.rules_for("mr")), "mr")
    assert (counts["verb_cut"]["cuts_removed"], counts["verb_cut"]["cuts_added"]) == (1, 0)
    sheet = mcc.review_sheet(found, 30, "mr")
    assert "(all 1)" in sheet and "## B. The rule no longer cuts here (all 1)" in sheet


def test_a_very_long_sentence_is_shortened_on_the_sheet():
    answer = "यह योजना " + "बहुत " * 100 + "अच्छी है और इसका लाभ सबको मिलता है।"
    _, found = mcc.measure([answer], mcc.rule_sets(mcc.rules_for("hi")), "hi")
    sheet = mcc.review_sheet(found, 30, "hi")
    row = next(line for line in sheet.splitlines() if "**[और]**" in line)
    assert row.startswith("| 1 | … ") and "अच्छी है **[और]** इसका लाभ" in row
    assert len(row) < 2 * mcc.CONTEXT + 50
    assert sheet.startswith("# Hindi claim cuts") and "(D-077)" in sheet


def test_the_sheet_cuts_no_word_and_holds_no_invisible_character():
    answer = "वरन\u200c " + "राजा न्याय " * 40 + "करता है और " + "प्रजा सुखी " * 40 + "रहती है।"
    _, found = mcc.measure([answer], mcc.rule_sets(mcc.rules_for("hi")), "hi")
    ((_, left, right),) = found["verb_cut"]
    a, b = mcc.context(answer, mcc.sentences(answer, "hi")[0], left, right)
    assert 0 < a and b < len(answer) and answer[a - 1] == " " and answer[b] == " "
    assert mcc.visible("वरन\u200c दिन") == "वरन&#x200C; दिन"
