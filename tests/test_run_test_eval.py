"""T71 / D-078: the one test run. No real model or test answer is used here."""

import importlib.util
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from indichallu.data.schema import Record, Split, write_jsonl
from indichallu.detection.aggregate import Thresholds
from indichallu.eval import final
from indichallu.eval.detection import response_level_metrics
from indichallu.eval.spans import span_metrics

ROOT = Path(__file__).resolve().parents[1]


def script(name, folder="scripts"):
    spec = importlib.util.spec_from_file_location(name, ROOT / folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rte = script("run_test_eval")
rve = rte.rve
TH = {"entail": 0.5, "contradict": 0.5, "overlap": 0.0}
ONLY = ("ours_c2", "ours", "b1_sentence_nli")  # the systems a stand-in NLI model can run
WITHOUT = {s: "needs a real model" for s in final.SYSTEMS if s not in ONLY}
TREES = {"src/indichallu/detection": "aaa"}
CLEAN = {"commit": "c1", "branch": "main", "dirty": False, "changed_outputs": []}


class EvenNumbersEntailed:
    def predict(self, pairs):
        return np.array([[0.9, 0.05, 0.05] if "2" in b else [0.2, 0.7, 0.1] for _, b in pairs])


def answer(i, split="test", source="injected", response=None):
    wrong = i % 2 == 1
    passage = f"गाँव में {100 + i} लोग रहते हैं।"
    text = f"गाँव में {500 + i} लोग रहते हैं।" if wrong else passage
    at = text.index("5") if wrong else 0
    response = response or ("hallucinated" if wrong else "faithful")
    spans = [{"start": at, "end": at + 3, "type": "NUMERICAL"}]
    generator = {"model": "m", "revision": "r", "decoding": {"temperature": 0, "max_new_tokens": 9}}
    return Record.model_validate(
        {
            "id": f"hi-{split[0]}{i}",
            "lang": "hi",
            "split": split,
            "source": source,
            "question": f"कितने {i // 2}?",
            "retrieved": [
                {"passage_id": f"hi-p{i}", "text": passage, "score": 1, "rank": 1, "is_gold": True}
            ],
            "generator": generator if source == "natural" else None,
            "answer": text,
            "labels": {
                "response": response,
                "spans": spans if response == "hallucinated" else [],
            },
        }
    )


def sampled_ids(records):
    return [{"item_id": r.id} for r in records]


def config():
    return rve.load_detection_config("m1")


def models():
    emb, nli = rve.load_embedder_config("bge-m3"), config()["nli"]
    return {
        "embedder": {"id": emb.model_id, "revision": emb.revision, "config": "bge-m3"},
        "nli": {"id": nli["model_id"], "revision": nli["revision"]},
        "b2": {"id": "not run here", "revision": "r"},
    }


def val_summary(systems, pilot="typed", **changes):
    det = config()
    base = {
        "label": "val",
        "pilot": pilot,
        "run_id": "r-val",
        "git_commit": "c0",
        "dirty": False,
        "protocol": {"name": "m1", "refusals": "separate"},
        "dataset": {"lang": "hi", "revision": "d1"},
        "setup": {
            "config": {
                "seed": 13,
                "context_passages": 3,
                "k": 10,
                "embedder": "bge-m3",
                "detection": "m1",
            },
            "detection_configs": {"detection": det},
            "models": models(),
            "trees": TREES,
        },
        "detection_val": systems,
    }
    return {**base, **changes}


@pytest.fixture
def world(monkeypatch, tmp_path):
    """The script with stand-ins for data and models, and a val result to freeze."""
    m1, test = tmp_path / "m1", tmp_path / "test"
    m1.mkdir()
    for name, value in {
        "M1": m1,
        "FREEZE": m1 / "test_freeze.json",
        "LEDGER": m1 / "test_ledger",
        "OUT": test,
        "ANNOTATIONS": tmp_path,
        "GOLD_LANGS": ("hi",),
    }.items():
        monkeypatch.setattr(rte, name, value)
    monkeypatch.setattr(final, "intervals", partial(final.intervals, n_boot=20))  # fast
    monkeypatch.setattr(final, "tree_hashes", lambda *_: dict(TREES))
    monkeypatch.setattr(rte, "git_info", lambda *_: dict(CLEAN))
    original = rve.start_run

    def start_run(config, name, require_clean=False):
        return original(config, name=name, results_root=tmp_path / "runs")

    monkeypatch.setattr(rve, "start_run", start_run)
    data = SimpleNamespace(lang="hi", passages=[], questions=[])
    monkeypatch.setattr(rve, "load_pinned_dataset", lambda: SimpleNamespace(revision="d1"))
    monkeypatch.setattr(rve, "verified_local_path", lambda *_: None)
    monkeypatch.setattr(rve, "load_indicqa", lambda *_: data)
    monkeypatch.setattr(rve, "split_dataset", lambda _: None)
    monkeypatch.setattr(rve, "load_nli", lambda _: EvenNumbersEntailed())
    monkeypatch.setattr(rve, "nli_record", lambda *_: {"model_id": "nli"})
    asked = []
    metrics = {"recall@3": 0.5, "ndcg@3": 0.5, "mrr": 0.5}
    block = {"per_language": {"hi": metrics}, "pooled": metrics}

    def retrieve(_ds, _split, which, *_):
        asked.append(which)
        return [], [], block

    def build_pilot(*_, splits, **__):
        return [answer(i, splits[0].value) for i in range(80)], {}

    monkeypatch.setattr(rve, "retrieve", retrieve)
    monkeypatch.setattr(rve, "build_pilot", build_pilot)

    # the val numbers, made the way run_val_eval.py makes them
    records = [answer(i, "val") for i in range(80)]
    det = config()
    c2 = rve.Detector.from_config(det, "hi", nli=EvenNumbersEntailed(), refusals="separate")
    plain = {k: v for k, v in det.items() if k != "typed"}
    b1 = rve.Detector.from_config(
        plain, "hi", nli=EvenNumbersEntailed(), claim_fn=rve.b1_claims, refusals="separate"
    )
    scored = [c2.detect(r) for r in records]
    by_name = {
        "ours_c2": scored,
        "ours": [rve.strip_typed(r, Thresholds(**TH)) for r in scored],
        "b1_sentence_nli": [b1.detect(r) for r in records],
    }
    systems = {
        name: {
            "in_sample": {
                "thresholds": TH,
                **rve.metrics([rve.redecide(r, Thresholds(**TH)) for r in rs]),
            }
        }
        for name, rs in by_name.items()
    }
    rte.dump(m1 / "val_hi.json", val_summary(systems))
    rte.dump(m1 / "val_hi_entity.json", val_summary(systems, pilot="entity"))
    sampled = [answer(i, source="natural") for i in range(40)]
    key = {"items": sampled_ids(sampled), "items_sha256": final.gold_fingerprint(sampled)}
    rte.dump(tmp_path / "gold-hi-key.json", key)
    freeze = ["freeze", "--gold-from", "typed", "--langs", "hi", "--without"]
    freeze += [f"{k}={v}" for k, v in WITHOUT.items()]
    return SimpleNamespace(m1=m1, test=test, tmp=tmp_path, asked=asked, freeze=freeze)


def ledger_of(world, key="typed-hi"):
    return json.loads((world.m1 / "test_ledger" / f"{key}.json").read_text(encoding="utf-8"))


def run(*args, lang="hi", which="typed"):
    return rte.main(["run", "--lang", lang, "--set", which, *args])


def test_freeze_rehearse_run_once_and_pool(world, capsys):
    assert rte.main(world.freeze) == 0
    frozen = json.loads((world.m1 / "test_freeze.json").read_text(encoding="utf-8"))
    entry = frozen["sets"]["typed"]["languages"]["hi"]
    assert entry["systems"]["ours_c2"] == {"tuned": True, "thresholds": TH}
    assert frozen["without"] == WITHOUT

    assert run("--rehearse") == 0
    assert world.asked == [Split.VAL]  # a rehearsal never reads a test question
    assert not world.test.exists() and not (world.m1 / "test_ledger").exists()
    assert "ours_c2: same" in capsys.readouterr().out

    assert run("--final") == 0
    assert world.asked == [Split.VAL, Split.TEST]
    printed = capsys.readouterr().out
    result = json.loads((world.test / "typed_hi.json").read_text(encoding="utf-8"))
    assert result["split"] == "test" and result["records"] == 80
    f1 = result["systems"]["ours_c2"]["intervals"]["f1"]
    assert f1["value"] == result["systems"]["ours_c2"]["response"]["pooled"]["f1"]
    assert "0." not in printed  # no test number on the screen
    assert set(ledger_of(world)) == {
        "state",
        "earlier",
        "run_id",
        "git_commit",
        "freeze_sha256",
        "result_sha256",
        "finished_at",
    }

    assert run("--final") == 2 and "used once" in capsys.readouterr().err
    assert rte.main(world.freeze) == 2  # the decisions are closed as well

    assert rte.main(["pool", "--set", "typed", "--runs", str(world.tmp / "runs")]) == 0
    folder = world.test / "objective05"
    detector = json.loads((folder / "detector_typed_ours_c2.json").read_text(encoding="utf-8"))
    retrieval = json.loads((folder / "retrieval_typed.json").read_text(encoding="utf-8"))
    figures = script("retrieval_vs_halluc", "analysis")
    rates = {
        **{k: detector[k] for k in ("split", "embedder", "run_id", "git_commit", "ci")},
        "source": "natural",
        "condition": "natural",
        "per_language": {
            "hi": {
                "labelled_by": "x",
                "generators": {
                    "g": {
                        "generated": 40,
                        "refusals": 0,
                        "dropped": 0,
                        "faithful": 20,
                        "hallucinated": 20,
                    }
                },
                "ci": {"hallucination_rate": [0.4, 0.6], "refusal_rate": [0.0, 0.1]},
            }
        },
    }
    (row,) = figures.combine(retrieval, rates, detector, ["hi"])  # T75 can read the files
    assert row["n_detector"] == 80 and row["recall@3"] == 0.5


def test_a_result_that_is_not_the_one_in_the_ledger_is_not_pooled(world, capsys):
    rte.main(world.freeze)
    run("--final")
    path = world.test / "typed_hi.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"records": 80', '"records": 81'))
    assert rte.main(["pool", "--set", "typed", "--runs", str(world.tmp / "runs")]) == 2
    assert "not the result in the ledger" in capsys.readouterr().err


def test_a_reserved_run_blocks_a_second_one_until_restarted(world, monkeypatch, capsys):
    rte.main(world.freeze)
    seen = []

    def die(*_, **__):
        seen.append(ledger_of(world)["state"])  # reserved before the test answers are made
        raise RuntimeError("session ended")

    with monkeypatch.context() as m:
        m.setattr(rve, "build_pilot", die)
        with pytest.raises(RuntimeError, match="session ended"):
            run("--final")
    assert seen == ["started"]
    assert run("--final") == 2 and "use --restart" in capsys.readouterr().err
    assert rte.main(world.freeze) == 2  # a started run closes the decisions
    first = ledger_of(world)["run_id"]
    assert run("--final", "--restart", "the session ended") == 0
    entry = ledger_of(world)
    assert entry["state"] == "finished"
    assert entry["earlier"] == [{"run_id": first, "restarted_because": "the session ended"}]
    assert run("--final", "--restart", "again") == 2  # never after a result
    args = SimpleNamespace(set="typed", lang="hi", restart="x")
    dead = {"state": "started", "run_id": first, "freeze_sha256": "f", "earlier": []}
    with pytest.raises(rte.Refused, match="started by another run"):  # two first runs together
        rte.reserve(args, "r2", "f", None)
    with pytest.raises(rte.Refused, match="changed since the check"):
        rte.reserve(args, "r2", "f", dead)
    with pytest.raises(rte.Refused, match="changed since the check"):  # finished meanwhile
        rte.reserve(args, "r2", "f", entry)
    assert ledger_of(world) == entry
    rte.dump(world.m1 / "test_ledger" / "typed-hi.json", dead)  # two restarts together: the
    with pytest.raises(rte.Refused, match="started by another run"):  # first one claimed it
        rte.reserve(args, "r2", "f", dead)


@pytest.mark.parametrize("restart", [False, True])
def test_a_run_reserved_or_finished_after_the_check_is_left_alone(
    world, monkeypatch, capsys, restart
):
    rte.main(world.freeze)
    path = world.m1 / "test_ledger" / "typed-hi.json"
    live = {"state": "started", "run_id": "live", "freeze_sha256": "f", "earlier": []}
    if restart:
        rte.dump(path, live)
    original = rve.start_run

    def other_run_first(*args, **kwargs):  # after check_start, before reserve
        rte.dump(path, {**live, "state": "finished"} if restart else live)
        return original(*args, **kwargs)

    monkeypatch.setattr(rve, "start_run", other_run_first)
    assert run("--final", *(["--restart", "x"] if restart else [])) == 2
    message = "changed since the check" if restart else "started by another run"
    assert message in capsys.readouterr().err
    assert ledger_of(world)["run_id"] == "live" and world.asked == []


def test_a_run_that_was_replaced_does_not_save_its_result(world, monkeypatch, capsys):
    rte.main(world.freeze)
    build = rve.build_pilot

    def replaced_meanwhile(*args, **kwargs):
        path = world.m1 / "test_ledger" / "typed-hi.json"
        rte.dump(path, {**ledger_of(world), "run_id": "another"})
        return build(*args, **kwargs)

    monkeypatch.setattr(rve, "build_pilot", replaced_meanwhile)
    assert run("--final") == 2 and "restarted by another run" in capsys.readouterr().err
    assert not (world.test / "typed_hi.json").exists()


def test_the_entity_set_is_rehearsed_and_run(world, monkeypatch):
    """The real entity config: IndicNER builds the set and checks the claims (Claude on #172)."""
    det = rve.load_detection_config("m1_entity")

    class NoNames:
        def predict(self, texts):
            return [[] for _ in texts]

    monkeypatch.setattr(rve, "load_ner", lambda _: NoNames())
    monkeypatch.setattr(rve, "candidate_sentences", lambda *_, **__: [])
    monkeypatch.setattr(rve, "entity_injector", lambda *_: None)
    path = world.m1 / "val_hi_entity.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    setup = summary["setup"]
    setup["config"]["detection"] = "m1_entity"
    setup["detection_configs"]["detection"] = det
    setup["models"]["nli"] = {"id": det["nli"]["model_id"], "revision": det["nli"]["revision"]}
    setup["models"]["ner"] = {"id": det["ner"]["model_id"], "revision": det["ner"]["revision"]}
    records = [answer(i, "val") for i in range(80)]
    c2 = rve.Detector.from_config(
        det, "hi", nli=EvenNumbersEntailed(), refusals="separate", ner=NoNames()
    )
    decided = [rve.redecide(c2.detect(r), Thresholds(**TH)) for r in records]
    summary["detection_val"]["ours_c2"]["in_sample"] = {"thresholds": TH, **rve.metrics(decided)}
    rte.dump(path, summary)
    assert rte.main(world.freeze) == 0
    assert run("--rehearse", which="entity") == 0
    assert run("--final", which="entity") == 0
    result = json.loads((world.test / "entity_hi.json").read_text(encoding="utf-8"))
    assert set(result["models"]) == {"embedder", "nli", "ner"}


def test_one_borderline_answer_passes_the_rehearsal_and_more_do_not():
    def block(f1, n):
        return {"pooled": {"n": n, "f1": f1, "tp": 1}, "per_language": {"hi": {"n": n, "f1": f1}}}

    check = partial(final.rate_check, tolerance=0.005, borderline=2)
    assert check(block(0.70, 10), block(0.63, 10))["passed"]
    assert not check(block(0.70, 100), block(0.63, 100))["passed"]
    assert not check(block(None, 10), block(0.63, 10))["passed"]
    assert check(block(0.70, 1000), block(0.704, 1000))["difference"] == pytest.approx(0.004)


def test_a_saved_result_is_entered_without_scoring_again(world, monkeypatch):
    rte.main(world.freeze)
    with monkeypatch.context() as m:
        m.setattr(rte, "complete", lambda *_: (_ for _ in ()).throw(RuntimeError("died")))
        with pytest.raises(RuntimeError, match="died"):
            run("--final")
    assert ledger_of(world)["state"] == "started" and world.asked == [Split.TEST]
    assert run("--final") == 0
    assert ledger_of(world)["state"] == "finished" and world.asked == [Split.TEST]
    assert rte.main(["pool", "--set", "typed", "--runs", str(world.tmp / "runs")]) == 0


def test_only_the_drawn_gold_sample_is_scored(world, capsys):
    rte.main(world.freeze)
    path = world.tmp / "gold.jsonl"
    write_jsonl([answer(i, source="natural") for i in range(39)], path)
    assert run("--final", "--gold", str(path), which="gold") == 2
    assert "not the drawn sample of 40" in capsys.readouterr().err
    assert not (world.m1 / "test_ledger").exists()


def test_a_changed_protocol_or_missing_ner_is_refused(world, monkeypatch, capsys):
    rte.main(world.freeze)
    changed = json.loads((world.m1 / "test_freeze.json").read_text(encoding="utf-8"))
    changed["sets"]["typed"]["setup"]["refusals"] = "claims"
    rte.dump(world.m1 / "test_freeze.json", changed)
    assert run("--final") == 2 and "setup: refusals" in capsys.readouterr().err
    changed["sets"]["typed"]["setup"]["refusals"] = "separate"
    det = changed["sets"]["typed"]["setup"]["detection_configs"]["detection"]
    det["typed"]["verifiers"] = ["entity"]
    rte.dump(world.m1 / "test_freeze.json", changed)
    monkeypatch.setattr(rve, "load_detection_config", lambda _: det)
    assert run("--final") == 2 and "did not record it" in capsys.readouterr().err
    assert world.asked == []


def test_a_changed_error_type_fails_the_rehearsal(world, capsys):
    path = world.m1 / "val_hi.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    types = summary["detection_val"]["ours_c2"]["in_sample"]["spans_by_type"]
    types["NUMERICAL"], types["TEMPORAL"] = types["TEMPORAL"], types["NUMERICAL"]
    rte.dump(path, summary)
    rte.main(world.freeze)
    assert run("--rehearse") == 2
    assert "spans_by_type" in capsys.readouterr().out


def test_gold_answers_are_scored_with_the_synthetic_thresholds(world, monkeypatch, capsys):
    rte.main(world.freeze)
    gold = [answer(i, source="natural") for i in range(40)]
    gold[4] = answer(4, source="natural", response="refusal")
    path = world.tmp / "gold.jsonl"
    write_jsonl(gold, path)
    # a file that the annotators' saves do not give is refused before the run is reserved
    assert run("--final", "--gold", str(path), which="gold") == 2
    assert "not up to date" in capsys.readouterr().err
    assert not (world.m1 / "test_ledger").exists() and world.asked == []
    monkeypatch.setattr(rte.build_gold, "check_current", lambda *_: None)
    assert run("--final", "--gold", str(path), which="gold") == 0
    result = json.loads((world.test / "gold_hi.json").read_text(encoding="utf-8"))
    assert {s["response"]["pooled"]["n"] for s in result["systems"].values()} == {39}
    assert result["refusals"]["missed"] == 1 and result["source"] == "natural"
    assert result["flag_everything"]["pooled"]["n"] == 39


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dirty": True}, "uncommitted changes"),
        ({"changed_outputs": ["results/m1/test_freeze.json"]}, "not committed"),
    ],
)
def test_the_final_run_needs_committed_code_and_a_committed_freeze(
    world, monkeypatch, capsys, change, message
):
    rte.main(world.freeze)
    monkeypatch.setattr(rte, "git_info", lambda *_: {**CLEAN, **change})
    assert run("--final") == 2
    assert message in capsys.readouterr().err and world.asked == []


def test_changed_code_needs_a_passed_rehearsal_of_the_same_commit(world, monkeypatch, capsys):
    rte.main(world.freeze)
    monkeypatch.setattr(final, "tree_hashes", lambda *_: {"src/indichallu/detection": "bbb"})
    assert run("--final") == 2 and "rehearse first" in capsys.readouterr().err
    assert run("--rehearse") == 0
    (folder,) = (world.tmp / "runs").glob("*rehearsal*")
    monkeypatch.setattr(rte, "git_info", lambda *_: {**CLEAN, "commit": "c2"})
    assert run("--final", "--rehearsal", str(folder)) == 2
    assert "does not cover this run: git_commit" in capsys.readouterr().err
    monkeypatch.setattr(rte, "git_info", lambda *_: dict(CLEAN))
    assert run("--final", "--rehearsal", str(folder)) == 0


def test_a_rehearsal_with_other_numbers_fails(world, monkeypatch, capsys):
    rte.main(world.freeze)

    class EntailAll:
        def predict(self, pairs):
            return np.array([[0.9, 0.05, 0.05] for _ in pairs])

    monkeypatch.setattr(rve, "load_nli", lambda _: EntailAll())
    assert run("--rehearse") == 2
    assert "does not give the val numbers" in capsys.readouterr().err


def test_a_changed_config_or_dataset_is_refused(world, monkeypatch, capsys):
    rte.main(world.freeze)
    monkeypatch.setattr(rve, "load_pinned_dataset", lambda: SimpleNamespace(revision="d2"))
    monkeypatch.setattr(rve, "load_detection_config", lambda _: {"other": 1})
    assert run("--final") == 2
    assert "detection_configs, dataset_revision" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dirty": True}, "uncommitted"),
        ({"label": "SMOKE RUN on 20"}, "smoke"),
        ({"protocol": {"name": "m0"}}, "protocol m1"),
        ({"setup": None}, "older than D-078"),
        ({"pilot": "entity"}, "not the typed val set"),
        ({"detection_val": {}}, "no result for"),
    ],
)
def test_freeze_refuses_a_val_result_it_cannot_rely_on(world, capsys, changes, message):
    path = world.m1 / "val_hi.json"
    rte.dump(path, {**json.loads(path.read_text(encoding="utf-8")), **changes})
    assert rte.main(world.freeze) == 2
    assert message in capsys.readouterr().err


def test_every_system_is_required_unless_a_reason_is_given(world, capsys):
    assert rte.main(world.freeze[:5]) == 2  # without --without
    assert "ours_c3" in capsys.readouterr().err
    assert rte.main([*world.freeze[:6], "ours_c3="]) == 2
    assert "no reason" in capsys.readouterr().err


def test_a_system_without_a_runner_stops_before_the_test_questions(world, capsys):
    path = world.m1 / "val_hi.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["detection_val"]["ours_c3"] = summary["detection_val"]["ours"]
    rte.dump(path, summary)
    entity = world.m1 / "val_hi_entity.json"
    rte.dump(entity, {**summary, "pilot": "entity"})
    args = [a for a in world.freeze if not a.startswith("ours_c3")]
    assert rte.main(args) == 0
    assert run("--final") == 2
    assert "no runner for ['ours_c3']" in capsys.readouterr().err and world.asked == []


def test_a_wrongly_found_refusal_stays_in_the_gold_score():
    records = [answer(1), answer(2), answer(3, response="refusal")]
    records[0] = records[0].model_copy(update={"refusal": True})
    kept = final.gold_scored(records)
    assert [r.id for r in kept] == ["hi-t1", "hi-t2"]
    assert response_level_metrics(kept)["fn"] == 1  # a hallucinated answer it did not judge
    counts = final.refusal_agreement(records)
    assert counts == {
        "n": 3,
        "labelled_refusals": 1,
        "found": 0,
        "missed": 1,
        "wrongly_taken_for_refusals": 1,
    }
    with pytest.raises(ValueError, match="no label"):
        final.gold_scored([answer(1).model_copy(update={"labels": None})])


def test_intervals_are_of_the_reported_metrics():
    det = rve.Detector(EvenNumbersEntailed(), "hi", Thresholds(0.5, 0.5), typed=("numeric",))
    records = [det.detect(answer(i)) for i in range(60)]
    got = final.intervals(records, seed=13, n_boot=200)
    expected = {**response_level_metrics(records), **span_metrics(records)}
    for name in final.CI_METRICS:
        assert got[name]["value"] == pytest.approx(expected[name])
        low, high = got[name]["ci"]
        assert low <= got[name]["value"] <= high
        assert got[name]["groups"] == 30  # two answers per question
    faithful = final.intervals([r for r in records if not r.labels.spans], 13, n_boot=20)
    assert faithful["auroc"] is None  # one class only


def test_paired_differences_use_the_same_questions_for_both():
    det = rve.Detector(EvenNumbersEntailed(), "hi", Thresholds(0.5, 0.5), typed=("numeric",))
    good = [det.detect(answer(i)) for i in range(60)]
    bad = [rve.strip_typed(r, Thresholds(0.0, 1.0)) for r in good]  # calls nothing wrong
    got = final.paired_differences(good, bad, seed=13, n_boot=200)
    m, k = response_level_metrics(good), response_level_metrics(bad)
    assert got["f1"]["value"] == pytest.approx(m["f1"] - k["f1"])
    assert got["f1"]["ci"][0] <= got["f1"]["value"] <= got["f1"]["ci"][1]
    assert (got["f1"]["a"], got["f1"]["b"]) == pytest.approx((m["f1"], k["f1"]))
    same = final.paired_differences(good, good, seed=13, n_boot=50)
    assert same["f1"]["ci"] == [0.0, 0.0] and not any(same["left_out"].values())
    fewer = final.paired_differences(good[2:], good, seed=13, n_boot=20)
    assert (fewer["n"], fewer["f1"]["value"]) == (58, 0.0)
    assert fewer["left_out"] == {"only_a": 0, "only_b": 2}
    other = good[0].model_copy(update={"answer": good[0].answer + "।"})
    with pytest.raises(ValueError, match="different answers"):
        final.paired_differences([other], good, seed=13)


def test_compare_systems_reads_only_finished_runs(world, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "run_test_eval", rte)  # with the world's folders
    cs = script("compare_systems")
    monkeypatch.setattr(final, "paired_differences", partial(final.paired_differences, n_boot=20))
    args = ["--set", "typed", "--system", "ours_c2", "--runs", str(world.tmp / "runs")]
    rte.main(world.freeze)
    assert cs.main(args) == 2 and "no file" in capsys.readouterr().err
    run("--final")
    capsys.readouterr()
    assert cs.main(args) == 0
    assert "0." not in capsys.readouterr().out  # no test number on the screen
    out = json.loads((world.test / "compare_typed_ours_c2.json").read_text(encoding="utf-8"))
    assert set(out["against"]) == {"ours", "b1_sentence_nli"}
    assert out["git_commit"] and "dirty" in out
    stored = json.loads((world.test / "typed_hi.json").read_text(encoding="utf-8"))["systems"]
    f1 = {k: v["response"]["pooled"]["f1"] for k, v in stored.items()}
    got = out["against"]["b1_sentence_nli"]["pooled"]["f1"]["value"]
    assert got == pytest.approx(f1["ours_c2"] - f1["b1_sentence_nli"])
    assert out["run_git_commits"] == ["c1"] and "b5_projection" not in out

    real = rte.finished

    def with_projection(which):  # B5 needs a real model, so another system stands in for it
        found = real(which)
        found["hi"]["systems"]["b1_sentence_nli"]["projection"] = {"unaligned": 3}
        return found

    monkeypatch.setattr(rte, "finished", with_projection)
    monkeypatch.setattr(cs, "B5", "b1_sentence_nli")
    projection = cs.compare("typed", "ours_c2", world.tmp / "runs")["b5_projection"]
    assert projection["per_language"] == {"hi": {"unaligned": 3}}


def test_the_real_paths_exist_and_the_results_are_ignored():
    for path in final.DECIDING_PATHS:
        assert (ROOT / path).exists(), path
    assert "results/test/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert partial(rve.load_protocol, "final")().refusals == rve.load_protocol("m1").refusals
