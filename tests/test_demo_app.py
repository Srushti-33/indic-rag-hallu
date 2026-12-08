"""The demo builds the detector exactly as the M1 evaluation does (no model download)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_app():
    sys.path.insert(0, str(ROOT / "demo"))
    spec = importlib.util.spec_from_file_location("demo_app", ROOT / "demo" / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    return app


class EntailAll:
    def predict(self, pairs):
        return np.array([[0.9, 0.05, 0.05] for _ in pairs])


def test_demo_detector_uses_m1_typed_checks_and_refusal_mode():
    """Codex on #40: refusals must be their own outcome in the live demo, as in D-029."""
    app = load_app()
    det = app.make_detector(nli=EntailAll())
    assert det.refusals == "separate"
    assert det.typed == ("numeric", "temporal")


def test_checked_examples_load_and_render():
    app = load_app()
    assert len(app.CHECKED) == len(app.LABELS) >= 1
    summary, answer, claims, passages = app.show(app.CHECKED[0]["record"])
    assert "Hallucination found" in summary or "supported" in summary
    assert "<mark" in answer and "<table" in claims and "retrieval score" in passages


class FakeRetriever:
    def retrieve(self, queries, k):
        from indichallu.data.schema import RetrievedPassage

        passage = RetrievedPassage(
            passage_id="p1",
            text="यह योजना राज्य सरकार द्वारा चलाई जाती है।",
            score=0.9,
            rank=1,
            is_gold=True,
        )
        return [[passage] for _ in queries]


def stub_pipeline(app, monkeypatch):
    calls = []

    def fake():
        calls.append(1)
        return FakeRetriever(), app.make_detector(nli=EntailAll())

    monkeypatch.setattr(app, "pipeline", fake)
    return calls


def test_check_fills_the_page_in_stages(monkeypatch):
    """Passages first, then the answer, then the verdicts: the page is never blank while the
    slow stages run, and the final yield carries the per-stage timing."""
    app = load_app()
    stub_pipeline(app, monkeypatch)
    stages = list(
        app.check("यह योजना कौन चलाता है?", "यह योजना राज्य सरकार द्वारा चलाई जाती है।", False)
    )
    assert len(stages) == 4
    assert "retrieval score" not in stages[0][3]  # nothing retrieved yet
    assert "retrieval score" in stages[1][3] and stages[1][2] == ""  # passages, no verdicts
    assert "राज्य सरकार" in stages[2][1] and stages[2][2] == ""  # answer, still no verdicts
    summary, answer, claims, passages = stages[3]
    assert "Took" in summary and "retrieve" in summary and "generate" not in summary
    assert "<table" in claims and "retrieval score" in passages


def test_check_generates_the_answer_when_asked(monkeypatch):
    from indichallu.generation.backends import Generation

    app = load_app()
    stub_pipeline(app, monkeypatch)

    class FakeGenerator:
        def __init__(self, cfg):
            pass

        def generate(self, prompt):
            return Generation(text="यह योजना राज्य सरकार द्वारा चलाई जाती है।", raw=""), False

    monkeypatch.setattr(app, "Generator", FakeGenerator)
    stages = list(app.check("यह योजना कौन चलाता है?", "", True))
    assert "generate" in stages[-1][0]  # the generation time is reported
    assert "<table" in stages[-1][2]


def test_check_rejects_an_empty_question_and_an_empty_answer(monkeypatch):
    import gradio as gr
    import pytest

    app = load_app()
    stub_pipeline(app, monkeypatch)
    with pytest.raises(gr.Error):
        list(app.check("  ", "उत्तर", False))
    with pytest.raises(gr.Error):
        list(app.check("प्रश्न?", "  ", False))


def test_preload_builds_the_pipeline_once(monkeypatch):
    app = load_app()
    calls = stub_pipeline(app, monkeypatch)
    assert app.preload() >= 0
    assert calls == [1]
