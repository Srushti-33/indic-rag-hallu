"""T46: the typed-verifier diagnostic counts correctly and respects the protocol."""

import importlib.util
from pathlib import Path

import pytest

from indichallu.data.schema import Record, RetrievedPassage

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dt", ROOT / "scripts" / "diagnose_typed.py")
dt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dt)

PASSAGE = "उत्खनन 1815 ई. में हुआ और 12 मूर्तियाँ मिलीं।"


def rec(answer, rid, span=None, typ="TEMPORAL"):
    labels = (
        {"response": "faithful", "spans": []}
        if span is None
        else {"response": "hallucinated", "spans": [{**span, "type": typ}]}
    )
    p = RetrievedPassage(passage_id="hi-p1", text=PASSAGE, score=0.9, rank=1, is_gold=True)
    return Record(
        id=f"hi-{rid}",
        lang="hi",
        split="val",
        source="injected",
        question="प्रश्न?",
        retrieved=[p],
        answer=answer,
        labels=labels,
    )


def test_summary_counts_flags_localisation_and_false_flags():
    caught = "उत्खनन 1804 ई. में हुआ"  # year changed: flagged on the gold span
    missed = "और 12 मूर्तियाँ 1815 में"  # value present in the evidence: not flagged
    out = dt.summarise(
        [
            rec(caught, "a", {"start": 7, "end": 11}),
            rec(missed, "b", {"start": 3, "end": 5}, typ="NUMERICAL"),
            rec("उत्खनन 1815 ई. में हुआ", "c"),  # faithful, no flag
        ]
    )
    assert out["TEMPORAL"]["n_flagged"] == 1 and out["TEMPORAL"]["localised_rate"] == 1.0
    assert out["NUMERICAL"]["n_flagged"] == 0 and out["NUMERICAL"]["localised_rate"] is None
    assert out["faithful"] == {"n": 1, "n_flagged": 0, "flag_rate": 0.0}


def test_temporal_and_either_checkers_and_missed_list():
    swapped = "उत्खनन 10 मई 1815 को हुआ"  # month not in the evidence: TEMPORAL flags it
    passage_with_date = "उत्खनन 10 जून 1815 को हुआ"
    r = rec(swapped, "d", {"start": 10, "end": 12})
    r.retrieved[0] = r.retrieved[0].model_copy(update={"text": passage_with_date})
    assert dt.summarise([r], "numeric")["TEMPORAL"]["missed"] == [{"id": "hi-d", "gold": "मई"}]
    t = dt.summarise([r], "temporal")["TEMPORAL"]
    assert (t["n_flagged"], t["n_localised"], t["missed"]) == (1, 1, [])
    assert dt.summarise([r], "either")["TEMPORAL"]["n_localised"] == 1


def test_test_split_is_refused_under_m1(capsys):
    with pytest.raises(SystemExit) as e:
        dt.main(["--split", "test"])
    assert e.value.code == 2 and "D-028" in capsys.readouterr().err
