"""Test figure generation from the retrieval and guard summaries."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
make_figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_figures)
make_figure = make_figures.make_figure
make_guard_figure = make_figures.make_guard_figure


def test_make_figure_creates_png_and_preserves_json_order(tmp_path):
    summary = {
        "chosen": "embedder-b",
        "languages": ["hi", "bn"],
        "embedders": {
            "embedder-a": {
                "per_language": {
                    "hi": {"recall@3": 0.70},
                    "bn": {"recall@3": 0.80},
                },
                "macro": {"recall@3": 0.75},
            },
            "embedder-b": {
                "per_language": {
                    "hi": {"recall@3": 0.90},
                    "bn": {"recall@3": 0.85},
                },
                "macro": {"recall@3": 0.875},
            },
        },
    }

    summary_path = tmp_path / "retrieval_val.json"
    output_path = tmp_path / "retrieval_by_language.png"

    summary_path.write_text(
        json.dumps(summary),
        encoding="utf-8",
    )

    data = make_figure(summary_path, output_path)

    # Check that the PNG was generated.
    assert output_path.exists()
    assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # Check that language order follows the JSON.
    assert data["language_codes"] == ["hi", "bn"]

    # Check that embedder order follows the JSON.
    assert data["embedders"] == ["embedder-a", "embedder-b"]

    # Check that plotted values follow the JSON language order.
    assert data["recall_at_3"]["embedder-a"] == [0.70, 0.80]
    assert data["recall_at_3"]["embedder-b"] == [0.90, 0.85]

    # Check macro averages and selected embedder.
    assert data["macro_recall_at_3"]["embedder-a"] == 0.75
    assert data["macro_recall_at_3"]["embedder-b"] == 0.875
    assert data["chosen"] == "embedder-b"


def test_rerunning_gives_the_same_file(tmp_path):
    """Fixed size, DPI and metadata: the committed PNG can be checked by regenerating it."""
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    make_figure(make_figures.SUMMARY, a)
    make_figure(make_figures.SUMMARY, b)
    assert a.read_bytes() == b.read_bytes()


def test_make_guard_figure_creates_png_and_preserves_values(tmp_path):
    summary = {
        "pooled": {
            "chosen_overlap": 0.4,
            "table": [
                {
                    "overlap": 0.2,
                    "offtopic_flagged": 0.60,
                    "proxy_faithful_flagged": 0.01,
                },
                {
                    "overlap": 0.4,
                    "offtopic_flagged": 0.85,
                    "proxy_faithful_flagged": 0.03,
                },
                {
                    "overlap": 0.6,
                    "offtopic_flagged": 0.95,
                    "proxy_faithful_flagged": 0.12,
                },
            ],
        },
    }

    summary_path = tmp_path / "guard_natural.json"
    output_path = tmp_path / "guard_threshold.png"

    summary_path.write_text(
        json.dumps(summary),
        encoding="utf-8",
    )

    data = make_guard_figure(summary_path, output_path)

    assert output_path.exists()
    assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    assert data["overlap"] == [0.2, 0.4, 0.6]
    assert data["offtopic_flagged"] == [0.60, 0.85, 0.95]
    assert data["proxy_faithful_flagged"] == [0.01, 0.03, 0.12]
    assert data["chosen_overlap"] == 0.4

    second_output = tmp_path / "guard_threshold_again.png"
    make_guard_figure(summary_path, second_output)
    assert output_path.read_bytes() == second_output.read_bytes()


def test_make_guard_figure_handles_unavailable_threshold(tmp_path):
    summary = {
        "pooled": {
            "chosen_overlap": None,
            "table": [
                {
                    "overlap": 0.2,
                    "offtopic_flagged": 0.60,
                    "proxy_faithful_flagged": None,
                },
                {
                    "overlap": 0.4,
                    "offtopic_flagged": 0.85,
                    "proxy_faithful_flagged": None,
                },
            ],
        },
    }

    summary_path = tmp_path / "guard_natural.json"
    output_path = tmp_path / "guard_threshold.png"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    data = make_guard_figure(summary_path, output_path)

    assert output_path.exists()
    assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert data["chosen_overlap"] is None
    assert data["overlap"] == [0.2, 0.4]
    assert data["offtopic_flagged"] == [0.60, 0.85]
    assert data["proxy_faithful_flagged"] == [None, None]
