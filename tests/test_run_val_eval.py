"""T50 / D-032: the M1 val evaluation script (folds, cross-validation, ours vs ours + C2)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from indichallu.data.schema import Record, Verdict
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


def test_only_hindi_until_injection_is_language_aware():
    """Codex on #39: the pilot injector knows Hindi month names only (Phase B, T54)."""
    with pytest.raises(SystemExit):
        rve.main(["--lang", "bn"])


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
