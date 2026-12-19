"""T50 / D-032: the M1 val evaluation script (folds, cross-validation, ours vs ours + C2)."""

import importlib.util
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from indichallu.data.schema import Record, Split, Verdict
from indichallu.detection.aggregate import Thresholds
from indichallu.detection.detector import Detector

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rve", ROOT / "scripts" / "run_val_eval.py")
rve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rve)


class EntailAll:
    def predict(self, pairs):
        return np.array([[0.9, 0.05, 0.05] for _ in pairs])


def rec(i, answer, passage, hallucinated_span=None):
    labels = (
        {"response": "faithful", "spans": []}
        if hallucinated_span is None
        else {
            "response": "hallucinated",
            "spans": [{**hallucinated_span, "type": "NUMERICAL"}],
        }
    )
    return Record.model_validate(
        {
            "id": f"hi-q{i:06d}",
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "कितने?",
            "retrieved": [
                {
                    "passage_id": f"hi-p{i}",
                    "text": passage,
                    "score": 0.9,
                    "rank": 1,
                    "is_gold": True,
                }
            ],
            "answer": answer,
            "labels": labels,
        }
    )


def pilot(n=12):
    out = []
    for i in range(n):
        passage = f"गाँव में {100 + i} लोग रहते हैं।"
        if i % 2:  # injected: the number changed
            answer = f"गाँव में {500 + i} लोग रहते हैं।"
            span = {"start": answer.index("5"), "end": answer.index("5") + 3}
            out.append(rec(i, answer, passage, span))
        else:
            out.append(rec(i, passage, passage))
    return out


def scored(records):
    det = Detector(EntailAll(), "hi", Thresholds(0.5, 0.5), typed=("numeric",), refusals="separate")
    return [det.detect(r) for r in records]


def test_folds_are_stable_and_keep_a_passage_in_one_fold():
    a, b = rec(1, "x", "y"), rec(2, "x", "y")
    b2 = Record.model_validate({**b.model_dump(), "retrieved": a.model_dump()["retrieved"]})
    assert rve.fold_of(a, 5) == rve.fold_of(b2, 5)  # same gold passage, same fold
    assert [rve.fold_of(r, 5) for r in pilot()] == [rve.fold_of(r, 5) for r in pilot()]
    assert all(0 <= rve.fold_of(r, 3) < 3 for r in pilot())


def test_cross_validation_decides_every_record_once_in_order():
    recs = scored(pilot())
    out, folds = rve.cross_validated(recs, 3, "macro_response_f1")
    assert [r.id for r in out] == [r.id for r in recs]
    assert sum(f["n_held_out"] for f in folds) == len(recs)
    with pytest.raises(ValueError, match="k >= 2"):
        rve.cross_validated(recs, 1, "macro_response_f1")


def test_ours_is_the_c2_run_without_its_typed_results():
    (c2,) = scored([pilot()[1]])  # a changed number that NLI entails
    assert c2.claims[0].verdict is Verdict.UNSUPPORTED and c2.claims[0].typed_spans
    plain = rve.strip_typed(c2, Thresholds(0.5, 0.5))
    assert plain.claims[0].verdict is Verdict.SUPPORTED
    assert not plain.claims[0].typed_spans and plain.claims[0].typed_checks.numeric is None
    assert plain.claims[0].passage_scores == c2.claims[0].passage_scores


def test_evaluate_reports_in_sample_and_cross_validated_metrics():
    c2 = scored(pilot())
    ours = [rve.strip_typed(r, Thresholds(0.5, 0.5)) for r in c2]
    res_c2 = rve.evaluate(c2, "macro_response_f1", 3)
    res_ours = rve.evaluate(ours, "macro_response_f1", 3)
    for res in (res_c2, res_ours):
        assert set(res) >= {"in_sample", "cross_validated", "_decided"}
        assert res["cross_validated"]["k"] == 3
        assert "hi" in res["cross_validated"]["response"]["per_language"]
    # with NLI entailing everything, only the typed verifier can find the changed numbers
    assert res_c2["cross_validated"]["response"]["pooled"]["recall"] == 1.0
    assert res_c2["cross_validated"]["spans"]["pooled"]["span_f1"] == 1.0  # token-level spans


def test_flag_everything_reference():
    out = rve.flag_everything(pilot(4))
    assert out == {"n": 4, "positives": 2, "f1": pytest.approx(2 * 0.5 / 1.5)}


def test_the_script_needs_a_config_with_typed_verifiers():
    with pytest.raises(SystemExit):
        rve.main(["--detection", "m0"])


def test_retrieval_cutoffs_never_exceed_the_retrieval_depth():
    """Codex on #39: --k 3 used to ask retrieval_metrics for recall@10 and abort."""
    assert rve.report_cutoffs(10) == (1, 3, 5, 10)
    assert rve.report_cutoffs(3) == (1, 3)
    assert rve.report_cutoffs(7) == (1, 3, 5, 7)
    assert rve.report_cutoffs(20) == (1, 3, 5, 10, 20)


def test_retrieval_deeper_than_the_corpus_does_not_abort():
    """Codex on #39: with --k above the corpus size the hit lists are shorter than k."""
    from indichallu.eval.retrieval import Query, retrieval_metrics

    hits = [Query((True, False, False), n_relevant=1), Query((False, True, False), n_relevant=1)]
    out = retrieval_metrics(hits, ks=rve.report_cutoffs(20), corpus_size=3)
    assert out["recall@1"] == 0.5 and out["recall@3"] == 1.0


def test_unanswerable_questions_are_excluded_but_reported_separately(monkeypatch, tmp_path):
    passages = [rec(1, "x", "x").retrieved[0], rec(2, "y", "y").retrieved[0]]
    questions = [
        SimpleNamespace(qa_id="a", question="A?", gold_passage_id="hi-p1", answerable=True),
        SimpleNamespace(qa_id="b", question="B?", gold_passage_id="hi-p2", answerable=True),
        SimpleNamespace(qa_id="c", question="C?", gold_passage_id="hi-p2", answerable=False),
    ]
    retriever = Mock()
    miss = [passages[0].model_copy(update={"is_gold": False})]
    retriever.retrieve.return_value = [passages[:1], miss, miss]
    monkeypatch.setattr(rve.Retriever, "build", Mock(return_value=retriever))
    data = SimpleNamespace(lang="hi", passages=passages, questions=questions)
    split = SimpleNamespace(of_passage=lambda _: Split.VAL)
    monkeypatch.setattr(rve, "load_indicqa", lambda *_: data)
    monkeypatch.setattr(rve, "verified_local_path", lambda *_: None)
    monkeypatch.setattr(rve, "split_dataset", lambda _: split)
    monkeypatch.setattr(rve, "build_pilot", lambda *_args, **_kwargs: (pilot(), {}))
    monkeypatch.setattr(rve, "load_nli", lambda _: EntailAll())
    monkeypatch.setattr(rve, "start_run", partial(rve.start_run, results_root=tmp_path / "runs"))
    monkeypatch.setattr(rve, "SUMMARY_DIR", tmp_path)

    assert rve.main(["--k", "1"]) == 0
    retriever.retrieve.assert_called_once_with(
        ["A?", "B?", "C?"], k=1, gold_passage_ids=["hi-p1", "hi-p2", "hi-p2"]
    )

    summary = json.loads((tmp_path / "val_hi.json").read_text(encoding="utf-8"))
    retrieval = summary["retrieval_val"]
    hi = retrieval["per_language"]["hi"]
    assert (hi["n_queries"], hi["n_excluded"], hi["recall@1"]) == (2, 1, 0.5)
    assert retrieval["pooled"] == hi
    every = retrieval["all_questions"]["per_language"]["hi"]
    assert (every["n_queries"], every["n_excluded"], every["recall@1"]) == (
        3,
        0,
        pytest.approx(1 / 3),
    )
    assert retrieval["all_questions"]["pooled"] == every


def test_every_in_scope_language_and_only_those():
    """T54 (D-046): injection knows every language's months (Codex on #39 kept it to Hindi
    until then); a code outside configs/languages.yaml is still refused."""
    assert set(rve.LANGUAGES) == {"hi", "bn", "ta", "te", "mr", "kn", "ml", "gu", "pa"}
    with pytest.raises(SystemExit):
        rve.main(["--lang", "or"])


def test_labels_name_the_language_and_mark_languages_not_yet_enabled():
    # Hindi's labels are those of the committed results, word for word
    assert rve.label("typed", "hi") == (
        "val — synthetic Hindi data (injected errors), M1 protocol (D-028, D-032)"
    )
    assert rve.label("entity", "hi").startswith("val — synthetic Hindi entity/location errors")
    for code, language in rve.LANGUAGES.items():
        text = rve.label("typed", code)
        assert language.name in text and text.endswith("provisional") != language.enabled


def test_refusal_metrics_only_when_the_protocol_scores_refusals():
    """Codex on #39: under refusals: claims (m0) Record.refusal is unset; report None."""
    c2 = scored(pilot(4))  # detected with refusals="separate"
    assert rve.refusal_summary(c2, "separate")["n"] == 4
    plain = Detector(EntailAll(), "hi", Thresholds(0.5, 0.5), refusals="claims")
    assert rve.refusal_summary([plain.detect(r) for r in pilot(4)], "claims") is None


def test_untyped_systems_keep_only_the_all_span_row():
    """Codex on #45: B2 predicts no types, so its per-type span F1 is undefined, not 0."""
    m = {
        "response": {},
        "spans": {},
        "spans_by_type": {"ALL": {"span_f1": 0.3}, "NUMERICAL": {"span_f1": 0.0}},
    }
    assert rve.untyped(m)["spans_by_type"] == {"ALL": {"span_f1": 0.3}}
    assert rve.untyped(m)["response"] == {}


def test_evaluate_fixes_the_guard_threshold_in_every_fold():
    res = rve.evaluate(guarded_pilot()[0], "macro_response_f1", 3, overlap=0.3)
    assert res["in_sample"]["thresholds"]["overlap"] == 0.3
    assert {f["thresholds"]["overlap"] for f in res["cross_validated"]["folds"]} == {0.3}


def guarded_pilot():
    from indichallu.detection.overlap import IdfTable
    from indichallu.eval.offtopic import offtopic_records

    records = pilot(20)
    idf = IdfTable.from_texts(r.retrieved[0].text for r in records)
    det = Detector(
        EntailAll(),
        "hi",
        Thresholds(0.5, 0.5),
        typed=("numeric",),
        refusals="separate",
        overlap_idf=idf,
    )
    off, _ = offtopic_records(records, seed=0)
    return [det.detect(r) for r in records], [det.detect(r) for r in off], idf


def test_cv_chooses_the_guard_threshold_from_training_folds_only(monkeypatch):
    scored_pilot, off, idf = guarded_pilot()
    calls = []
    real = rve.choose_overlap

    def spy(offtopic, records):
        calls.append((list(offtopic), {r.id for r in records}))
        return real(offtopic, records)

    monkeypatch.setattr(rve, "choose_overlap", spy)
    res = rve.evaluate(scored_pilot, "macro_response_f1", 3, offtopic=off, guard=rve.Guard(idf, 0))
    in_sample, *per_fold = calls
    assert len(in_sample[1]) == len(scored_pilot)  # in-sample: all of val
    assert len(per_fold) == len(res["cross_validated"]["folds"])
    passages = {r.id: {p.passage_id for p in r.retrieved} for r in scored_pilot}
    for (pairs, train_ids), fold in zip(per_fold, res["cross_validated"]["folds"], strict=True):
        held = {r.id for r in scored_pilot if rve.fold_of(r, 3) == fold["fold"]}
        held_passages = set().union(*(passages[i] for i in held))
        assert not train_ids & held  # no held-out pilot record
        assert pairs and {rve.source_id(o) for o in pairs} <= train_ids  # nor its copy
        for o in pairs:  # nor a held-out passage as off-topic evidence (CodeRabbit on #58)
            assert not {p.passage_id for p in o.retrieved} & held_passages
            assert all(c.evidence_overlap is not None for c in o.claims)
        assert fold["guard"] == "chosen"


def test_a_fold_that_cannot_calibrate_the_guard_turns_it_off():
    scored_pilot, _, idf = guarded_pilot()
    assert rve.fold_overlap(scored_pilot[:1], rve.Guard(idf, 0)) == (
        0.0,
        "off: no off-topic pair or no faithful answer in the training folds",
    )


def test_the_guard_needs_its_off_topic_records_and_its_calibration():
    scored_pilot, off, idf = guarded_pilot()
    with pytest.raises(ValueError, match="calibration"):
        rve.evaluate(scored_pilot, "macro_response_f1", 3, offtopic=off)


def test_offtopic_report_is_per_language_and_pooled_in_sample_and_cv():
    scored_pilot, off, idf = guarded_pilot()
    res = rve.evaluate(scored_pilot, "macro_response_f1", 3, offtopic=off, guard=rve.Guard(idf, 0))
    report, cv = rve.offtopic_report(off, scored_pilot, res, 3)
    for mode in ("in_sample", "cross_validated"):
        assert set(report[mode]) >= {"per_language", "pooled", "macro", "worst"}
        assert report[mode]["per_language"]["hi"]["n"] == len(off)
    # the passages share their words, so the guard flags off-topic copies only through overlap
    assert report["cross_validated"]["pooled"]["n"] == len(cv) == len(off)


def fake_main(monkeypatch, tmp_path, events, records):
    """``main`` with stand-ins for the data and the models; ``events`` gets the order in
    which the embedder is released and the NLI model is loaded."""
    retriever = Mock()
    retriever.retrieve.return_value = [records[0].retrieved]
    retriever.release.side_effect = lambda: events.append("embedder released")
    monkeypatch.setattr(rve.Retriever, "build", Mock(return_value=retriever))
    question = SimpleNamespace(qa_id="a", question="A?", gold_passage_id="hi-p0", answerable=True)
    data = SimpleNamespace(lang="hi", passages=records[0].retrieved, questions=[question])
    monkeypatch.setattr(rve, "load_indicqa", lambda *_: data)
    monkeypatch.setattr(rve, "verified_local_path", lambda *_: None)
    monkeypatch.setattr(
        rve, "split_dataset", lambda _: SimpleNamespace(of_passage=lambda _: Split.VAL)
    )
    monkeypatch.setattr(rve, "build_pilot", lambda *_args, **_kwargs: (records, {}))
    monkeypatch.setattr(rve, "load_nli", lambda _: events.append("nli loaded") or EntailAll())
    monkeypatch.setattr(rve, "start_run", partial(rve.start_run, results_root=tmp_path / "runs"))
    monkeypatch.setattr(rve, "SUMMARY_DIR", tmp_path / "m1")
    # the threshold search is slow and tested above; these tests are about main()'s order
    scores = {"response": {"pooled": {"f1": 0, "auroc": 0}}, "spans": {"pooled": {"span_f1": 0}}}
    done = {"in_sample": {"thresholds": {}, **scores}, "cross_validated": scores}
    empty = {"in_sample": [], "cross_validated": []}
    monkeypatch.setattr(rve, "evaluate", lambda *_a, **_k: {**done, "_decided": empty})


def test_the_embedder_is_released_before_any_other_model_loads(monkeypatch, tmp_path):
    events = []
    fake_main(monkeypatch, tmp_path, events, pilot())
    assert rve.main(["--k", "1"]) == 0
    assert events == ["embedder released", "nli loaded"]  # D-060: it held 2 GB on the T4


def test_a_smoke_run_never_touches_the_committed_results(monkeypatch, tmp_path):
    fake_main(monkeypatch, tmp_path, [], pilot(30))
    assert rve.main(["--k", "1", "--smoke", "10"]) == 0
    assert not (tmp_path / "m1").exists()
    (path,) = (tmp_path / "runs").glob("*-m1-val-smoke-*/summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["pilot_records"] == 10
    assert summary["label"].startswith("SMOKE RUN on 10 records, not a result")
    # the content of the config that ran, for scripts/pool_val.py (D-065)
    meta = json.loads((path.parent / "meta.json").read_text(encoding="utf-8"))
    assert meta["detection_configs"] == {"detection": rve.load_detection_config("m1")}


def test_b4_records_the_backend_setting_before_it_frees_the_generator(monkeypatch, tmp_path):
    """The B4 summary reads the backend's attention setting (D-057): it has to be read before
    the generator is freed, or the run dies after scoring (review of #144)."""
    fake_main(monkeypatch, tmp_path, [], pilot(30))
    freed = []

    class Forcer:
        def __init__(self, backend, k=10):
            self.backend = backend

        def tokens(self, prompt, answer):
            return []

        def __del__(self):
            freed.append(True)

    monkeypatch.setattr(rve, "make_backend", lambda _cfg: SimpleNamespace(sdpa_repeat_kv=True))
    monkeypatch.setattr(rve, "TeacherForcer", Forcer)
    monkeypatch.setattr(rve, "claim_scores", lambda _ans, spans, *_a, **_k: [{} for _ in spans])
    monkeypatch.setattr(rve, "b4_tune", lambda *_a, **_k: (0.5, []))
    monkeypatch.setattr(rve, "b4_decide", lambda r, *_a, **_k: r)
    monkeypatch.setattr(rve, "b4_cross_validated", lambda *_a, **_k: ([], []))
    scores = {"response": {"pooled": {"f1": 0, "auroc": 0}}, "spans": {"pooled": {"span_f1": 0}}}
    monkeypatch.setattr(rve, "metrics", lambda _decided: scores)
    monkeypatch.setattr(rve, "untyped", lambda m: m)
    assert rve.main(["--k", "1", "--smoke", "10", "--b4", "b4_uncertainty"]) == 0
    assert freed  # the forcer was deleted, and the summary was still written
    (path,) = (tmp_path / "runs").glob("*-m1-val-smoke-*/summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["detection_val"]["b4_ccp"]["scoring"]["sdpa_repeat_kv"] is True


def test_a_smoke_run_needs_enough_records_for_the_folds():
    with pytest.raises(SystemExit):
        rve.main(["--smoke", "4"])


def test_smoke_records_have_the_longest_evidence_one_question_per_passage():
    def pair(i, length, question="q"):
        r = rec(i, "x", "क" * length).model_copy(update={"question": question})
        tag = f"{r.id}-{question}"
        return [r.model_copy(update={"id": f"{tag}-{kind}"}) for kind in "fh"]

    records = pair(1, 10) + pair(2, 50) + pair(2, 50, "other") + pair(3, 30) + pair(4, 40)
    got = [r.id for r in rve.smoke_set(records, 4)]
    # passage 2 once, not twice, then passage 4; both records of each question; pilot order
    assert got == ["hi-q000002-other-f", "hi-q000002-other-h", "hi-q000004-q-f", "hi-q000004-q-h"]
    assert rve.smoke_set(records, 99) == [r for r in records if "q000002-q" not in r.id]


def test_speed_summarises_timed_records_only():
    assert rve.speed([2.0, 4.0], [100, None]) == {
        "records_timed": 2,
        "mean_seconds": 3.0,
        "max_seconds": 4.0,
        "max_prompt_tokens": 100,
    }
    assert rve.speed([])["mean_seconds"] is None
