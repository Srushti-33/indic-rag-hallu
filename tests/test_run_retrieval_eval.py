"""T55 / D-040: the retrieval-only embedder comparison over all languages."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from indichallu.data.loaders.indicqa import IndicQA, Passage, QAPair
from indichallu.data.schema import Split
from indichallu.eval.fairness import summarize_languages
from indichallu.retrieval.embed import Embedder

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rre", ROOT / "scripts" / "run_retrieval_eval.py")
rre = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rre)

TOPICS = ["alpha", "beta", "gamma", "delta", "eps"]


class TopicEncoder:
    """One-hot on the first topic word a text contains: a question retrieves the passages
    of its topic first."""

    def encode(self, texts, batch_size):
        out = np.zeros((len(texts), 1024), dtype=np.float32)
        for i, t in enumerate(texts):
            j = next((k for k, w in enumerate(TOPICS) if w in t), len(TOPICS))
            out[i, j] = 1.0
            out[i, 1000 + i % 10] = 0.01  # breaks ties between texts without a topic
        return out


def corpus(lang, question_topics, unanswerable=()):
    """Five passages (one per topic) and one question per entry: (asked topic, gold topic);
    questions whose index is in ``unanswerable`` are unanswerable."""
    passages = [Passage(f"{lang}-p{t}", lang, t, f"{t} text") for t in TOPICS]
    questions = [
        QAPair(
            qa_id=f"{lang}-q{i}",
            lang=lang,
            question=f"{asked} ?",
            gold_passage_id=f"{lang}-p{gold}",
            category="x",
            answerable=i not in unanswerable,
            answer_status="ok",
            answer_text=None,
            answer_start=None,
            answer_end=None,
            given_answer_start=None,
        )
        for i, (asked, gold) in enumerate(question_topics)
    ]
    return IndicQA(lang, passages, questions)


class FakeSplit:
    """Passages for "eps" are train; the rest val."""

    def of_passage(self, pid):
        return Split.TRAIN if pid.endswith("eps") else Split.VAL


@pytest.fixture
def fake_data(monkeypatch):
    data = {
        # hi: both val questions find their passage at rank 1; the train question is ignored
        "hi": corpus("hi", [("alpha", "alpha"), ("beta", "beta"), ("eps", "eps")]),
        # ta: one val question asks about the wrong topic, so its gold is not at rank 1
        "ta": corpus("ta", [("gamma", "gamma"), ("alpha", "delta")]),
        # te: the unanswerable question misses its passage; it counts only in all_questions
        "te": corpus("te", [("beta", "beta"), ("alpha", "gamma")], unanswerable={1}),
    }
    monkeypatch.setattr(rre, "verified_local_path", lambda dataset, lang: lang)
    monkeypatch.setattr(rre, "load_indicqa", lambda path, lang: data[lang])
    monkeypatch.setattr(rre, "split_dataset", lambda ds: FakeSplit())
    return data


def factory(cfg):
    return Embedder(cfg, TopicEncoder())


def test_evaluate_embedder_scores_val_questions_per_language_and_pooled(fake_data):
    r = rre.evaluate_embedder("bge-m3", ["hi", "ta"], k=3, embedder_factory=factory, dataset=1)
    hi, ta = r["per_language"]["hi"], r["per_language"]["ta"]
    assert hi["n_queries"] == 2 and hi["recall@1"] == 1.0  # the train question is not scored
    assert ta["n_queries"] == 2 and ta["recall@1"] == 0.5
    assert r["pooled"]["n_queries"] == 4 and r["pooled"]["recall@1"] == 0.75
    assert r["macro"]["recall@1"] == 0.75 and r["worst"]["recall@1"] == {"lang": "ta", "value": 0.5}
    assert hi["corpus_passages"] == 5 and set(r["seconds_per_language"]) == {"hi", "ta"}
    assert r["model_id"] == "BAAI/bge-m3" and len(r["revision"]) == 40


def test_unanswerable_questions_are_excluded_but_reported_separately(fake_data):
    """PLAN data plan; CodeRabbit on #63."""
    r = rre.evaluate_embedder("bge-m3", ["te"], k=3, embedder_factory=factory, dataset=1)
    te = r["per_language"]["te"]
    assert (te["n_queries"], te["n_excluded"], te["recall@1"]) == (1, 1, 1.0)
    every = r["all_questions"]["per_language"]["te"]
    assert (every["n_queries"], every["n_excluded"], every["recall@1"]) == (2, 0, 0.5)
    assert r["all_questions"]["macro"]["recall@1"] == 0.5


def result(r3, worst3, mrr):
    return {
        "macro": {"recall@3": r3, "mrr": mrr},
        "worst": {"recall@3": {"lang": "ta", "value": worst3}},
    }


def test_d040_rule_prefers_macro_recall_at_3_then_worst_language_then_mrr():
    assert rre.choose({"a": result(0.8, 0.5, 0.5), "b": result(0.9, 0.1, 0.1)}) == "b"
    assert rre.choose({"a": result(0.9, 0.5, 0.1), "b": result(0.9, 0.6, 0.0)}) == "b"
    assert rre.choose({"a": result(0.9, 0.6, 0.2), "b": result(0.9, 0.6, 0.3)}) == "b"
    assert rre.choose({"a": result(0.9, 0.6, 0.3), "b": result(0.9, 0.6, 0.3)}) == "a"


def test_d040_exact_tie_goes_to_bge_m3_in_any_order():
    tie = result(0.9, 0.6, 0.3)
    assert rre.choose({"me5-large": tie, "bge-m3": tie}) == "bge-m3"
    assert rre.choose({"bge-m3": tie, "me5-large": tie}) == "bge-m3"


def test_d040_refuses_results_without_recall_at_3():
    missing = {"macro": {"mrr": 0.5}, "worst": {}}
    with pytest.raises(ValueError, match="Recall@3"):
        rre.choose({"bge-m3": missing, "me5-large": result(0.9, 0.6, 0.3)})


def test_report_cutoffs_never_exceed_k():
    assert rre.report_cutoffs(10) == (1, 3, 5, 10)
    assert rre.report_cutoffs(4) == (1, 3, 4)


def test_summarize_languages_adds_macro_and_worst():
    out = summarize_languages(
        {"ta": {"recall@3": 0.4, "n_queries": 5}, "hi": {"recall@3": 0.8, "n_queries": 7}},
        {"recall@3": 0.63, "n_queries": 12},
    )
    assert list(out["per_language"]) == ["hi", "ta"]
    assert out["macro"]["recall@3"] == pytest.approx(0.6) and "n_queries" not in out["macro"]
    assert out["worst"]["recall@3"] == {"lang": "ta", "value": 0.4}


def test_main_rejects_unknown_languages_and_repeated_embedders():
    with pytest.raises(SystemExit):
        rre.main(["--langs", "xx"])
    with pytest.raises(SystemExit):
        rre.main(["--embedders", "bge-m3", "bge-m3"])
    with pytest.raises(SystemExit):
        rre.main(["--langs", "hi", "hi", "ta"])  # would count Hindi twice when pooled
    for k in ("1", "2"):
        with pytest.raises(SystemExit):
            rre.main(["--k", k])
