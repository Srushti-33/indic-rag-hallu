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
