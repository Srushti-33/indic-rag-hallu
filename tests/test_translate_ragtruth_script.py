"""T61 (D-047): the translated-RAGTruth script, end to end with a fake translator."""

import importlib.util
import json
from functools import partial
from pathlib import Path

import pytest

from indichallu.data.loaders.ragtruth import RTResponse, RTSpan
from indichallu.data.schema import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("trt", ROOT / "scripts" / "translate_ragtruth.py")
trt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trt)


def rt(rid, text, spans=(), split="train", source="1"):
    spans = tuple(RTSpan(text.index(s), text.index(s) + len(s), rel) for s, rel in spans)
    return RTResponse(
        rid, source, split, "good", "m", "Why?", ("Sky is blue. Grass is green.",), text, spans
    )


ROWS = [
    rt("1", "It is red. It is big.", [("red", "conflict")]),
    rt("2", "It is blue.", [("blue", "baseless")], split="test", source="2"),
    rt("3", "It is fine.", split="test", source="2"),
    rt("4", "Unable to answer based on given passages."),
    rt("5", "A [bracketed] answer.", [("answer", "baseless")]),
]


class FakeTranslator:
    """'Translates' by upper-casing; drops the markers of any text containing 'BIG'; a text
    containing 'LONG' comes back cut at the length limit; fails for languages in ``fail``."""

    def __init__(self):
        self.calls = []
        self.fail = set()

    def capped(self, texts, src, tgt):
        return ["LONG" in t.upper() for t in texts]

    def translate(self, texts, src, tgt):
        self.calls.append((len(texts), src, tgt))
        if tgt in self.fail:
            raise RuntimeError(f"translator failed for {tgt}")
        out = []
        for t in texts:
            u = t.upper()
            if "BIG" in u:
                for ch in "{}[]":
                    u = u.replace(ch, "")
            out.append(u.replace("<H>", "<h>").replace("</H>", "</h>"))
        return out


@pytest.fixture
def env(monkeypatch, tmp_path):
    fake = FakeTranslator()
    monkeypatch.setattr(trt, "responses", lambda cfg: list(ROWS))
    monkeypatch.setattr(trt, "make_translator", lambda cfg, seed: fake)
    monkeypatch.setattr(trt, "start_run", partial(trt.start_run, results_root=tmp_path / "runs"))
    monkeypatch.setattr(trt, "PILOT_SUMMARY", tmp_path / "pilot.json")
    monkeypatch.setattr(trt, "RUN_SUMMARY", tmp_path / "run.json")
    monkeypatch.setattr(trt, "OUT_DIR", tmp_path / "out")
    return tmp_path, fake


def test_pilot_reports_survival_and_chooses_by_the_rule(env, monkeypatch):
    tmp, fake = env
    cfg = trt.load_config()
    cfg["pilot"]["responses"] = 5
    monkeypatch.setattr(trt, "load_config", lambda: cfg)
    assert trt.main(["pilot", "--langs", "hi", "mr"]) == 0
    s = json.loads((tmp / "pilot.json").read_text("utf-8"))
    # hallucinated train responses free of every style's markers: 1 only (5 has brackets)
    assert s["response_ids"] == ["1"] and s["responses"] == 1
    # the fake keeps "{", "[" and "<h>" markers alike, except in the sentence with BIG (no span)
    assert s["pooled_survival"] == {"curly": 1.0, "square": 1.0, "tag": 1.0}
    assert s["chosen_style"] is None  # D-047 pools all nine languages: two choose nothing
    assert {c[1:] for c in fake.calls} == {("en", "hi"), ("en", "mr")}


def test_a_complete_pilot_chooses_and_skips_mixed_and_cut_responses(env, monkeypatch):
    tmp, _ = env
    rows = [
        *ROWS,
        rt("6", "It is red and big.", [("red", "conflict"), ("big", "baseless")]),
        rt("7", "It is long.", [("long", "baseless")]),
    ]
    monkeypatch.setattr(trt, "responses", lambda cfg: rows)
    assert trt.main(["pilot"]) == 0  # all nine languages
    s = json.loads((tmp / "pilot.json").read_text("utf-8"))
    assert s["response_ids"] == ["1", "7"]  # 6 mixes both relations in one sentence
    assert s["chosen_style"] == "curly"  # tie -> first listed
    hi = s["per_language"]["hi"]["styles"]["curly"]
    assert hi["kept"] == 1 and hi["dropped"] == {trt.CAPPED: 1}


def test_choose_style_prefers_survival_then_order():
    assert trt.choose_style({"a": 0.5, "b": 0.9, "c": 0.9}, ["a", "b", "c"]) == "b"


def test_run_refuses_without_a_style(env, monkeypatch):
    cfg = trt.load_config()
    cfg["style"] = None
    monkeypatch.setattr(trt, "load_config", lambda: cfg)
    assert trt.main(["run", "--langs", "hi"]) == 2


def test_the_full_run_settings_follow_the_pilot():
    """D-047: the style chosen by the pilot's rule and the cap the maintainer fixed."""
    cfg = trt.load_config()
    pilot = json.loads((ROOT / "results" / "m1" / "ragtruth_marker_pilot.json").read_text("utf-8"))
    assert len(pilot["per_language"]) == 9 and pilot["dirty"] is False
    assert pilot["git_commit"].startswith("6e0b4e8")  # the run D-047's outcome cites
    assert cfg["style"] == pilot["chosen_style"] == "square"
    assert cfg["style"] == trt.choose_style(pilot["pooled_survival"], list(cfg["markers"]))
    assert cfg["max_responses"] == 500


def test_run_writes_records_and_counts(env, monkeypatch):
    tmp, _ = env
    cfg = trt.load_config()
    cfg["style"] = "square"
    monkeypatch.setattr(trt, "load_config", lambda: cfg)
    assert trt.main(["run", "--langs", "hi"]) == 0
    records = {r.id: r for r in read_jsonl(tmp / "out" / "hi.jsonl")}
    assert set(records) == {"hi-rt1", "hi-rt2", "hi-rt3", "hi-rt4"}  # 5 clashes with [ ]
    r1 = records["hi-rt1"]
    assert r1.split.value == "train" and r1.answer == "IT IS RED. IT IS BIG."
    assert [(r1.answer[s.start : s.end], s.relation) for s in r1.labels.spans] == [
        ("RED", "conflict")
    ]
    assert records["hi-rt2"].split.value == "val"  # RAGTruth test -> our val
    assert records["hi-rt3"].labels.response.value == "faithful"
    assert records["hi-rt4"].labels.response.value == "refusal"
    assert [p.text for p in r1.retrieved] == ["SKY IS BLUE. GRASS IS GREEN."]
    s = json.loads((tmp / "run.json").read_text("utf-8"))["per_language"]["hi"]
    assert s["skipped: response contains the markers"] == 1 and s["selected"] == 4
    assert s["kept (train, hallucinated)"] == 1 and s["spans kept"] == 2
    # rt1 (2 spans), rt2 (1 span), rt3, rt4 (none): every selected response was kept
    assert sum(v["selected"] for v in s["by_spans"].values()) == s["selected"] == 4
    assert all(v["kept"] == v["selected"] for v in s["by_spans"].values())


def test_by_spans_shows_which_responses_lose_their_markers():
    rows = [rt(str(i), "x.", [("x", "baseless")] * i) for i in range(5)]
    got = trt.by_spans(rows, kept_ids={"0", "1", "3"})
    assert got == {
        "0": {"selected": 1, "kept": 1},
        "1": {"selected": 1, "kept": 1},
        "2": {"selected": 1, "kept": 0},
        "3+": {"selected": 2, "kept": 1},
    }


def test_run_keeps_settings_per_language(env, monkeypatch):
    """A later run for one language must not relabel the languages of an earlier run."""
    tmp, _ = env
    earlier = {"style": "curly", "max_responses": 7, "per_language": {"mr": {"style": "curly"}}}
    (tmp / "run.json").write_text(json.dumps(earlier), "utf-8")
    cfg = trt.load_config()
    cfg["style"] = "square"
    monkeypatch.setattr(trt, "load_config", lambda: cfg)
    assert trt.main(["run", "--langs", "hi"]) == 0
    s = json.loads((tmp / "run.json").read_text("utf-8"))
    assert not {"style", "max_responses", "translator"} & set(s)
    assert s["per_language"]["mr"] == {"style": "curly"}
    hi = s["per_language"]["hi"]
    assert hi["style"] == "square" and hi["max_responses"] == cfg["max_responses"]
    assert hi["translator"]["revision"] == cfg["translator"]["revision"]
    one_of_two = {"responses": 2, "hallucinated": 1, "share": 0.5}
    assert hi["prevalence"] == {
        "test": {"available": one_of_two, "selected": one_of_two},
        "train": {"available": one_of_two, "selected": one_of_two},
    }


def test_prevalence_shows_the_cap_over_sampling():
    rows = [rt(str(i), "x.", [("x", "baseless")] if i < 2 else ()) for i in range(10)]
    p = trt.prevalence(rows, trt.select(rows, 4, seed=13))["train"]
    assert p["available"] == {"responses": 10, "hallucinated": 2, "share": 0.2}
    assert p["selected"] == {"responses": 4, "hallucinated": 2, "share": 0.5}


def test_run_drops_responses_with_a_cut_translation(env, monkeypatch):
    tmp, _ = env
    long_passage = RTResponse(
        "8", "9", "train", "good", "m", "Why?", ("A long passage.",), "It is fine.", ()
    )
    rows = [ROWS[0], rt("7", "It is long.", [("long", "baseless")]), long_passage]
    monkeypatch.setattr(trt, "responses", lambda cfg: rows)
    cfg = trt.load_config()
    cfg["style"] = "curly"
    monkeypatch.setattr(trt, "load_config", lambda: cfg)
    assert trt.main(["run", "--langs", "hi"]) == 0
    assert [r.id for r in read_jsonl(tmp / "out" / "hi.jsonl")] == ["hi-rt1"]
    s = json.loads((tmp / "run.json").read_text("utf-8"))["per_language"]["hi"]
    assert s[f"dropped: {trt.CAPPED}"] == 2


def test_run_writes_the_summary_after_each_language(env, monkeypatch):
    tmp, fake = env
    fake.fail = {"mr"}
    cfg = trt.load_config()
    cfg["style"] = "curly"
    monkeypatch.setattr(trt, "load_config", lambda: cfg)
    with pytest.raises(RuntimeError):
        trt.main(["run", "--langs", "hi", "mr"])
    s = json.loads((tmp / "run.json").read_text("utf-8"))["per_language"]
    assert set(s) == {"hi"} and (tmp / "out" / "hi.jsonl").exists()


def test_select_caps_with_hallucinated_first():
    rows = [rt(str(i), "x.", [("x", "baseless")] if i < 3 else ()) for i in range(10)]
    chosen = trt.select(rows, 4, seed=13)
    assert len(chosen) == 4 and sum(bool(r.spans) for r in chosen) == 2
    assert [int(r.response_id) for r in chosen] == sorted(int(r.response_id) for r in chosen)
    assert trt.select(rows, None, 13) == rows and trt.select(rows, 3, 13) == trt.select(rows, 3, 13)
    few_other = rows[:3] + rows[3:4]  # 3 hallucinated, 1 other, cap 3 -> fill with hallucinated
    assert sum(bool(r.spans) for r in trt.select(few_other, 3, 13)) >= 2


def test_unknown_languages_are_refused():
    with pytest.raises(SystemExit):
        trt.main(["pilot", "--langs", "xx"])


def test_repeated_languages_are_refused():
    all_nine = list(trt.load_languages())
    with pytest.raises(SystemExit):
        trt.main(["pilot", "--langs", all_nine[0], *all_nine])
