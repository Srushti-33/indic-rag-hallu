"""Generate the retrieval Recall@3 and evidence-overlap guard figures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from indichallu.languages import load_languages

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "m1" / "retrieval_val.json"
OUTPUT = ROOT / "docs" / "figures" / "retrieval_by_language.png"
GUARD_SUMMARY = ROOT / "results" / "m1" / "guard_natural.json"
GUARD_OUTPUT = ROOT / "docs" / "figures" / "guard_threshold.png"

DPI = 150
FIGURE_SIZE = (10, 5.5)
METRIC = "recall@3"


def load_figure_data(summary: dict) -> dict:
    """Extract chart values while preserving the JSON language and embedder order."""
    languages = load_languages()
    language_codes = summary["languages"]
    embedders = list(summary["embedders"])

    return {
        "language_codes": language_codes,
        "language_names": [languages[code].name for code in language_codes],
        "embedders": embedders,
        "recall_at_3": {
            name: [
                summary["embedders"][name]["per_language"][code][METRIC] for code in language_codes
            ]
            for name in embedders
        },
        "macro_recall_at_3": {
            name: summary["embedders"][name]["macro"][METRIC] for name in embedders
        },
        "chosen": summary["chosen"],
    }


def make_figure(
    summary_path: Path = SUMMARY,
    output_path: Path = OUTPUT,
) -> dict:
    """Create the grouped Recall@3 bar chart and return the plotted data."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    data = load_figure_data(summary)

    language_names = data["language_names"]
    embedders = data["embedders"]

    positions = list(range(len(language_names)))
    bar_width = 0.8 / len(embedders)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    for index, embedder in enumerate(embedders):
        offset = (index - (len(embedders) - 1) / 2) * bar_width

        bars = ax.bar(
            [position + offset for position in positions],
            data["recall_at_3"][embedder],
            width=bar_width,
            label=(f"{embedder} (chosen)" if embedder == data["chosen"] else embedder),
        )

        bar_color = bars.patches[0].get_facecolor()

        ax.axhline(
            data["macro_recall_at_3"][embedder],
            color=bar_color,
            linestyle="--",
            linewidth=1.5,
            label=f"{embedder} macro",
        )

    ax.set_xlabel("Languages", labelpad=10)
    ax.set_ylabel("Recall@3")
    ax.set_title("Retrieval Recall@3 by Language")
    ax.set_xticks(positions)
    ax.set_xticklabels(language_names)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    # below the axes: inside, it covered the highest bars (Gujarati)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        dpi=DPI,
        metadata={"Software": "Indic-Rag-Hallu"},
    )
    plt.close(fig)

    return data


def load_guard_figure_data(summary: dict) -> dict:
    """Extract the pooled guard threshold measurements."""
    pooled = summary["pooled"]
    table = pooled["table"]

    return {
        "overlap": [row["overlap"] for row in table],
        "offtopic_flagged": [row["offtopic_flagged"] for row in table],
        "proxy_faithful_flagged": [row["proxy_faithful_flagged"] for row in table],
        "chosen_overlap": pooled["chosen_overlap"],
    }


def make_guard_figure(
    summary_path: Path = GUARD_SUMMARY,
    output_path: Path = GUARD_OUTPUT,
) -> dict:
    """Create the guard threshold trade-off chart and return the plotted data."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    data = load_guard_figure_data(summary)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.plot(
        data["overlap"],
        data["offtopic_flagged"],
        color="tab:blue",
        linestyle="-",
        marker="o",
        label="Off-topic flagged (higher is better)",
    )

    ax.plot(
        data["overlap"],
        data["proxy_faithful_flagged"],
        color="tab:orange",
        linestyle="-.",
        marker="s",
        label="Proxy-faithful flagged (lower is better)",
    )

    chosen_overlap = data["chosen_overlap"]

    if chosen_overlap is not None:
        ax.axvline(
            chosen_overlap,
            color="black",
            linestyle="--",
            label=f"Chosen threshold ({chosen_overlap:g})",
        )
    else:
        ax.text(
            0.98,
            0.98,
            "Chosen threshold unavailable",
            transform=ax.transAxes,
            ha="right",
            va="top",
        )

    ax.set_xlabel("Overlap threshold")
    ax.set_ylabel("Fraction of answers flagged")
    ax.set_title("Evidence-overlap guard threshold trade-off")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        dpi=DPI,
        metadata={"Software": "Indic-Rag-Hallu"},
    )
    plt.close(fig)

    return data


def main() -> None:
    make_figure()
    print(f"Figure generated: {OUTPUT.relative_to(ROOT)}")

    make_guard_figure()
    print(f"Figure generated: {GUARD_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
