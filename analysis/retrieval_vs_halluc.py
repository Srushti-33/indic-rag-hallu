"""Objective 05 (T75): retrieval quality and resource level vs hallucination rate and
detector quality, one point per language.

    python analysis/retrieval_vs_halluc.py --retrieval results/.../retrieval_test.json \\
        --rates results/.../rates.json --detector results/.../detector.json --out <folder>

Reads the files named, all under ``results/`` and, for the resource class (Joshi et al.
2020, D-055) and the list of languages, ``configs/languages.yaml``. No model runs. Writes to
``--out``:

* ``objective05_hallucination.png``: hallucination rate and refusal rate against Recall@3,
  nDCG@3, MRR and the resource class;
* ``objective05_detector.png``: the detector's AUROC and balanced accuracy against the same;
* ``objective05.json``: every plotted value with its interval, the counts and rates of each
  generator, dropped answers included, Kendall's tau-b of every panel, and the run id and
  content hash of each input.

``--out`` has no default because test-set results stay private until the preprint (D-068).

Input files
-----------
``--retrieval`` is the summary of ``run_retrieval_eval.py`` (as
``results/m1/retrieval_val.json``). ``--rates`` and ``--detector`` start with the same fields;
other keys are ignored::

    {
      "split": "test",            // must be the same in all three files
      "run_id": "...", "git_commit": "...", "dirty": false,
      "embedder": "bge-m3",       // the retriever behind the answers; a key of the
                                  // retrieval summary's "embedders"
      "source": "natural",        // rates: must be "natural"; detector: what it was
                                  // evaluated on, shown in the figure's title
      "ci": {"level": 0.95, "groups": "question"},  // of every interval below; no other value
      "condition": "natural",     // rates only: the C4 condition (D-054), must be "natural"
      "system": "ours_c3",        // detector only
      "per_language": {"hi": {...}, ...}
    }

A language in ``--rates``. The five counts are answers, and the last four must add up to
``generated``; ``dropped`` are answers left without a label (as in ``label_natural.py``)::

    {
      "labelled_by": "...",       // must be the same in every language
      "generators": {             // the same generators in every language
        "<name>": {"generated": .., "refusals": .., "dropped": .., "faithful": ..,
                   "hallucinated": ..}
      },
      "ci": {"hallucination_rate": [low, high], "refusal_rate": [low, high]}
    }

A language in ``--detector``, the output of ``response_level_metrics`` plus the intervals::

    {"n": .., "auroc": .., "balanced_accuracy": ..,
     "ci": {"auroc": [low, high], "balanced_accuracy": [low, high]}}

For one generator the hallucination rate is ``hallucinated / (faithful + hallucinated)``, so
refusals (D-029) and dropped answers are not in it, and the refusal rate is ``refusals /
generated``. A language's rate is the mean over generators with equal weight, so a generator
that refuses less does not count more. The rates must come from natural generator outputs: in
an injected set the share of hallucinated answers is fixed by construction.

The intervals are **required**. They come from ``eval.intervals.group_bootstrap`` with the
question as the group, since several generators answer one question; for the rates, the
metric is the equal-weight mean above. They cannot be computed here, from counts alone. An
interval that does not contain its value is refused. Every language needs at least
``MIN_ANSWERS`` labelled answers per generator, and as many answers for the detector.

A missing file, field, language or value stops the script; nothing is filled in.

Reading the figures: languages of one resource class are drawn side by side around it.
The retrieval metrics cover **all** answerable questions of the split,
while the answers behind the rates may come from a sample of questions, unanswerable ones
included. With nine languages at most, tau-b is a description of the plotted points: no
p-value is computed and no claim rests on it (D-055, D-056).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau

from indichallu.languages import load_languages

# @3: the generators see three passages (context_passages, D-054)
RETRIEVAL = {"recall@3": "Recall@3", "ndcg@3": "nDCG@3", "mrr": "MRR"}
X_AXES = {**RETRIEVAL, "resource_level": "Resource class (Joshi et al. 2020)"}
RATES = {"hallucination_rate": "Hallucination rate", "refusal_rate": "Refusal rate"}
# neither depends on the share of hallucinated answers, which may differ between languages
DETECTOR = {"auroc": "AUROC", "balanced_accuracy": "Balanced accuracy"}
MIN_LANGUAGES = 3  # below this a rank correlation says nothing (as in D-056)
MIN_ANSWERS = 30  # below this one answer moves a rate by more than about 3 points
OUTCOMES = ("faithful", "hallucinated", "refusals", "dropped")  # of a generated answer
CI = {"level": 0.95, "groups": "question"}
SCOPE = (
    "retrieval metrics cover all answerable questions of the split; the answers behind the "
    "rates may come from a sample of questions, unanswerable ones included"
)

DPI = 300
COLOR = "#0072B2"  # one series: languages are told apart by their labels, not by colour
# where a label may go around its point, in points; the first free place is taken
OFFSETS = [
    (r * dx, r * dy)
    for r in (8, 14, 21)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
]


def read_input(path: Path, what: str) -> dict:
    if not path.is_file():
        raise ValueError(f"{what}: no file {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{what}: {path} is not a JSON object")
    if field(data, "dirty", what) is not False:
        raise ValueError(f"{what}: the run had uncommitted changes")
    return data


def field(data: dict, key: str, what: str):
    if not isinstance(data, dict):
        raise ValueError(f"{what}: expected a JSON object with {key!r}, found {data!r}")
    if data.get(key) in (None, "", [], {}):
        raise ValueError(f"{what}: missing {key!r}")
    return data[key]


def language_row(block: dict, lang: str, what: str) -> dict:
    if not isinstance(block, dict):
        raise ValueError(f"{what}: expected a JSON object by name, found {block!r}")
    if lang not in block:
        raise ValueError(f"{what}: no results for {lang!r} (has {sorted(block)})")
    if not isinstance(block[lang], dict):
        raise ValueError(f"{what}: the entry of {lang!r} is not a JSON object")
    return block[lang]


def share(row: dict, key: str, lang: str, what: str) -> float:
    """A metric in [0, 1]; undefined (null) or missing is an error, not a gap in the plot."""
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
        raise ValueError(f"{what}: {lang} has {key} = {value!r}, need a number from 0 to 1")
    return float(value)


def interval(row: dict, key: str, value: float, lang: str, what: str) -> list[float]:
    """The 95% interval of a plotted value, as [low, high]."""
    ci = field(row, "ci", f"{what}: {lang}")
    pair = ci.get(key) if isinstance(ci, dict) else None
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError(f"{what}: {lang} has no interval [low, high] for {key}")
    low, high = (share({key: v}, key, lang, f"{what} interval") for v in pair)
    if not low - 1e-9 <= value <= high + 1e-9:
        raise ValueError(f"{what}: {lang} has {key} = {value}, outside its interval {pair}")
    return [low, high]


def enough(n: object, lang: str, what: str) -> int:
    if type(n) is not int or n < MIN_ANSWERS:
        raise ValueError(f"{what}: {lang} has n = {n!r} answers, need at least {MIN_ANSWERS}")
    return n


def language_rates(row: dict, lang: str) -> dict:
    """Counts and rates per generator, and their equal-weight mean."""
    generators = field(row, "generators", f"rates: {lang}")
    if not isinstance(generators, dict):
        raise ValueError(f"rates: {lang} needs counts for each generator")
    out, exact = {}, {key: [] for key in RATES}
    for name in sorted(generators):
        where = f"{lang}, {name}"
        given = language_row(generators, name, f"rates: {lang}")
        c = {k: given.get(k) for k in ("generated", *OUTCOMES)}
        if any(type(v) is not int or v < 0 for v in c.values()):
            raise ValueError(f"rates: {where} needs whole numbers, has {c}")
        if sum(c[k] for k in OUTCOMES) != c["generated"]:
            raise ValueError(f"rates: {where}: {' + '.join(OUTCOMES)} is not generated: {c}")
        labelled = enough(c["faithful"] + c["hallucinated"], where, "rates")
        rates = {
            "hallucination_rate": Fraction(c["hallucinated"], labelled),
            "refusal_rate": Fraction(c["refusals"], c["generated"]),
        }
        out[name] = {**c, "labelled": labelled, **{k: float(v) for k, v in rates.items()}}
        for key, value in rates.items():
            exact[key].append(value)
    return {
        **{f"n_{k}": sum(g[k] for g in out.values()) for k in ("generated", "labelled", "dropped")},
        # exact fractions: equal rates stay tied for tau-b
        **{key: float(sum(values) / len(values)) for key, values in exact.items()},
        "generators": out,
    }


def same_everywhere(values: dict[str, object], name: str) -> None:
    first, *rest = values
    for lang in rest:
        if values[lang] != values[first]:
            raise ValueError(
                f"rates: {name} differs: {first} has {values[first]!r}, {lang} {values[lang]!r}"
            )


def combine(retrieval: dict, rates: dict, detector: dict, languages: Sequence[str]) -> list[dict]:
    """One row per language with every plotted value; raises if the inputs do not describe
    the same split and retriever, or lack anything."""
    for key in ("source", "condition"):
        if field(rates, key, "rates") != "natural":
            raise ValueError(f"rates: {key} is {rates[key]!r}, must be 'natural'")
    for what, data in (("rates", rates), ("detector", detector)):
        if field(data, "ci", what) != CI:
            raise ValueError(f"{what}: ci is {data['ci']!r}, must be {CI}")
    for key in ("system", "source"):
        field(detector, key, "detector")
    split, embedder = field(rates, "split", "rates"), field(rates, "embedder", "rates")
    for what, data in (("retrieval", retrieval), ("detector", detector)):
        if field(data, "split", what) != split:
            raise ValueError(f"{what} is on split {data['split']!r}, rates on {split!r}")
    if field(detector, "embedder", "detector") != embedder:
        raise ValueError(f"detector used {detector['embedder']!r}, rates {embedder!r}")
    embedders = field(retrieval, "embedders", "retrieval")
    if not isinstance(embedders, dict):
        raise ValueError(f"retrieval: embedders is not a JSON object: {embedders!r}")
    if not isinstance(embedder, str) or embedder not in embedders:
        raise ValueError(f"retrieval: no embedder {embedder!r} (has {sorted(embedders)})")
    blocks = {
        "retrieval": field(embedders[embedder], "per_language", "retrieval"),
        "rates": field(rates, "per_language", "rates"),
        "detector": field(detector, "per_language", "detector"),
    }
    config = load_languages()
    if unknown := [lang for lang in languages if lang not in config]:
        raise ValueError(f"not in configs/languages.yaml: {unknown}")
    if len(set(languages)) != len(languages):
        raise ValueError(f"a language is named twice: {list(languages)}")
    rows = []
    for lang in languages:
        found = {what: language_row(block, lang, what) for what, block in blocks.items()}
        outcomes = {
            **language_rates(found["rates"], lang),
            "n_detector": enough(found["detector"].get("n"), lang, "detector"),
            **{m: share(found["detector"], m, lang, "detector") for m in DETECTOR},
        }
        rows.append(
            {
                "lang": lang,
                "resource_level": config[lang].resource_level,
                **{m: share(found["retrieval"], m, lang, "retrieval") for m in RETRIEVAL},
                "labelled_by": field(found["rates"], "labelled_by", f"rates: {lang}"),
                **outcomes,
                "ci": {
                    m: interval(found[what], m, outcomes[m], lang, what)
                    for what, names in (("rates", RATES), ("detector", DETECTOR))
                    for m in names
                },
            }
        )
    same_everywhere({row["lang"]: row["labelled_by"] for row in rows}, "labelled_by")
    same_everywhere({row["lang"]: list(row["generators"]) for row in rows}, "generators")
    return rows


def tau_b(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Kendall's tau-b, which corrects for ties. None below three points, or if either side
    is constant (undefined)."""
    if len(x) < MIN_LANGUAGES or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(kendalltau(x, y, variant="b").statistic)


def correlations(rows: list[dict]) -> dict[str, dict[str, float | None]]:
    return {
        y: {x: tau_b([r[x] for r in rows], [r[y] for r in rows]) for x in X_AXES}
        for y in (*RATES, *DETECTOR)
    }


def label_points(
    ax,
    xs: Sequence[float],
    ys: Sequence[float],
    labels: Sequence[str],
    intervals: Sequence[Sequence[float]],
) -> None:
    """Write each label next to its point, at the first place that hits no point, error bar or
    earlier label and is clearly nearest to its own point (the least crowded place if none is
    free). A label that ends up nearer to another point gets a thin line to its own. Languages
    share a resource class, so labels at a fixed offset would overprint.
    Call it after the layout is final."""
    renderer = ax.figure.canvas.get_renderer()
    points = ax.transData.transform(np.column_stack([xs, ys]))
    bars = [
        ax.transData.transform([(x, y) for y in ci]) for x, ci in zip(xs, intervals, strict=True)
    ]
    radius = 4 * ax.figure.dpi / 72
    frame = ax.get_window_extent(renderer)
    taken = []
    for i, (x, y, text) in enumerate(zip(xs, ys, labels, strict=True)):
        note = ax.annotate(
            text,
            (x, y),
            xytext=OFFSETS[0],
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8,
        )
        best = None
        for offset in OFFSETS:
            note.set_position(offset)
            box = note.get_window_extent(renderer)
            near = box.padded(radius)
            hits = sum(near.contains(*p) for p in points) + sum(box.overlaps(b) for b in taken)
            hits += sum(
                box.x0 <= low[0] <= box.x1 and low[1] <= box.y1 and high[1] >= box.y0
                for low, high in bars
            )
            # gap from the label's edge to every point: another point less than twice as far
            # as its own would make it read as that point's label (points that coincide aside)
            corners = np.array([[box.x0, box.y0], [box.x1, box.y1]])
            gap = np.hypot(*np.maximum(corners[0] - points, points - corners[1]).clip(0).T)
            apart = np.hypot(*(points - points[i]).T)
            misread = bool((gap[apart > 1e-6] < gap[i]).any())
            hits += misread or bool((gap[apart > radius] < 2 * gap[i]).any())
            hits += not (frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1))
            if best is None or hits < best[0]:
                best = (hits, offset, misread)
            if hits == 0:
                break
        note.set_position(best[1])
        if best[2]:
            # from the edge of the label nearest to the point, so that it does not cross the text
            box = note.get_window_extent(renderer)
            edge = np.clip(points[i], (box.x0, box.y0), (box.x1, box.y1))
            start = (edge - points[i]) * 72 / ax.figure.dpi
            line = {"arrowstyle": "-", "color": "0.5", "linewidth": 0.6, "shrinkA": 0, "shrinkB": 0}
            ax.annotate(
                "", (x, y), tuple(start), textcoords="offset points", arrowprops=line, zorder=2
            )
        taken.append(note.get_window_extent(renderer))


def describe_languages(rows: list[dict]) -> str:
    omitted = omitted_languages(rows)
    return f"{len(rows)} languages" + (f" (omitted: {', '.join(omitted)})" if omitted else "")


def omitted_languages(rows: list[dict]) -> list[str]:
    return [lang for lang in load_languages() if lang not in {r["lang"] for r in rows}]


def n_range(rows: list[dict], key: str) -> str:
    low, high = min(r[key] for r in rows), max(r[key] for r in rows)
    return str(low) if low == high else f"{low} to {high}"


def x_positions(rows: list[dict], x: str) -> list[float]:
    """Where to draw each language. Those that share a resource class stand side by side
    around it, or their intervals would hide each other; tau-b uses the class itself."""
    if x != "resource_level":
        return [r[x] for r in rows]
    levels = [r[x] for r in rows]
    return [
        level + 0.18 * (levels[:i].count(level) - (levels.count(level) - 1) / 2)
        for i, level in enumerate(levels)
    ]


def make_figure(rows: list[dict], outcomes: dict[str, str], title: str, path: Path) -> None:
    """Scatter plots, one row per outcome and one column per predictor."""
    taus = correlations(rows)
    fig, axes = plt.subplots(
        len(outcomes),
        len(X_AXES),
        figsize=(11, 0.9 + 2.7 * len(outcomes)),
        sharex="col",
        sharey="row",
        squeeze=False,
        layout="constrained",
    )
    for row, (y, y_name) in zip(axes, outcomes.items(), strict=True):
        for ax, (x, x_name) in zip(row, X_AXES.items(), strict=True):
            low, high = np.array([r["ci"][y] for r in rows]).T
            values = np.array([r[y] for r in rows])
            ax.errorbar(
                x_positions(rows, x),
                values,
                yerr=np.clip([values - low, high - values], 0, None),
                fmt="none",
                ecolor=COLOR,
                elinewidth=1,
                alpha=0.45,
            )
            ax.scatter(
                x_positions(rows, x),
                [r[y] for r in rows],
                s=34,
                color=COLOR,
                edgecolors="white",
                zorder=3,
            )
            tau = taus[y][x]
            ax.set_title(
                "tau-b undefined" if tau is None else f"tau-b = {tau:.2f}", fontsize=9, loc="left"
            )
            ax.margins(0.18)
            ax.grid(linestyle=":", alpha=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            if x == "resource_level":
                ax.set_xticks(sorted({r[x] for r in rows}))
            if ax in axes[-1]:
                ax.set_xlabel(x_name)
        row[0].set_ylabel(y_name)
    fig.suptitle(
        f"{title}\nBars: 95% intervals. {describe_languages(rows)}; "
        "tau-b is descriptive, not a significance test",
        fontsize=10,
    )
    fig.canvas.draw()  # fixes the layout, so that label positions can be measured
    fig.set_layout_engine("none")
    for row, y in zip(axes, outcomes, strict=True):
        for ax, x in zip(row, X_AXES, strict=True):
            label_points(
                ax,
                x_positions(rows, x),
                [r[y] for r in rows],
                [r["lang"] for r in rows],
                [r["ci"][y] for r in rows],
            )
    fig.savefig(path, dpi=DPI, metadata={"Software": "Indic-Rag-Hallu"})
    plt.close(fig)


def provenance(data: dict, what: str) -> dict:
    text = json.dumps(data, ensure_ascii=False, sort_keys=True)
    keys = ("label", "source", "condition", "system")
    return {
        **{k: field(data, k, what) for k in ("run_id", "git_commit")},
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),  # as make_tables.py
        **{k: data[k] for k in keys if k in data},
    }


def run(
    retrieval: Path, rates: Path, detector: Path, out: Path, languages: Sequence[str] | None = None
) -> dict:
    """Check everything, then write the two figures and ``objective05.json``."""
    paths = {"retrieval": retrieval, "rates": rates, "detector": detector}
    data = {what: read_input(path, what) for what, path in paths.items()}
    rows = combine(**data, languages=languages or list(load_languages()))
    result = {
        "split": data["rates"]["split"],
        "embedder": data["rates"]["embedder"],
        "inputs": {what: provenance(d, what) for what, d in data.items()},
        "labelled_by": rows[0]["labelled_by"],
        "generators": list(rows[0]["generators"]),
        "scope": SCOPE,
        "ci": CI,
        "omitted_languages": omitted_languages(rows),
        "languages": rows,
        "kendall_tau_b": {
            "n": len(rows),
            "descriptive": True,
            "values": correlations(rows),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    make_figure(
        rows,
        RATES,
        f"Natural answers, labelled by {result['labelled_by']} ({result['split']} split); per "
        f"language {n_range(rows, 'n_generated')} generated, "
        f"{n_range(rows, 'n_labelled')} labelled",
        out / "objective05_hallucination.png",
    )
    make_figure(
        rows,
        DETECTOR,
        f"Response-level detection by {data['detector']['system']} on "
        f"{data['detector']['source']} data ({result['split']} split), "
        f"{n_range(rows, 'n_detector')} answers per language",
        out / "objective05_detector.png",
    )
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    (out / "objective05.json").write_text(text, encoding="utf-8", newline="\n")
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--retrieval", type=Path, required=True)
    p.add_argument("--rates", type=Path, required=True)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="test results: a private folder")
    p.add_argument(
        "--languages", nargs="+", help="only these (default: all in configs/languages.yaml)"
    )
    args = p.parse_args(argv)
    try:
        run(args.retrieval, args.rates, args.detector, args.out, args.languages)
    except ValueError as err:
        print(f"retrieval_vs_halluc: {err}", file=sys.stderr)
        return 2
    print(f"wrote objective05 figures and objective05.json to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
