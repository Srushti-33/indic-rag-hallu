"""The one test run (PLAN T71, DECISIONS D-078): what is frozen before it, and how it is reported.

* :func:`freeze` copies every decision from the val summaries (``run_val_eval.py``): the
  thresholds tuned on **all** of val, the configs, the models and the git trees of the code
  that decides. The test run reads the frozen file and tunes nothing.
* :func:`differences` says what changed since: a test run must use the frozen setup.
* :func:`gold_scored` fixes which answers count on the human gold set: the annotators decide
  what a refusal is, so every system is scored on the same answers.
* :func:`intervals` gives the main metrics their 95% intervals, resampled by question.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from indichallu.data.schema import Record, ResponseLabel, record_to_json
from indichallu.eval.detection import binary_metrics, response_prediction
from indichallu.eval.intervals import CONFIG_PATH, group_bootstrap
from indichallu.eval.spans import _chars, _token_set, gold_spans, predicted_spans
from indichallu.runs import REPO_ROOT, _git

SETS = ("typed", "entity", "gold")  # the two synthetic sets, and the human-labelled answers
SYSTEMS = (
    "ours_c2",
    "ours_c2_guard",
    "ours",
    "ours_c3",
    "b1_sentence_nli",
    "b2_lettucedetect",
    "b3_judge",
    "b4_max_token_entropy",
    "b4_ccp",
    "b5_translate_test",
)
# Everything that turns a question into a verdict or a verdict into a number. A change after val
# needs a passed rehearsal.
DECIDING_PATHS = (
    "configs/data",
    "configs/dates",
    "configs/detection",
    "configs/eval",
    "configs/generation",
    "configs/languages.yaml",
    "configs/numbers",
    "configs/refusals.yaml",
    "configs/retrieval",
    "envs/indictrans2.txt",
    "scripts/it2_translate.py",
    "scripts/run_test_eval.py",
    "scripts/run_val_eval.py",
    "scripts/setup_translate_env.sh",
    "src/indichallu/data",
    "src/indichallu/detection",
    "src/indichallu/eval",
    "src/indichallu/generation",
    "src/indichallu/languages.py",
    "src/indichallu/retrieval",
    "src/indichallu/text",
    "src/indichallu/translation.py",
)
CI_METRICS = ("f1", "balanced_accuracy", "auroc", "span_f1", "token_iou", "exact_f1")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_hashes(repo: Path = REPO_ROOT) -> dict[str, str]:
    """The git object of each deciding path at HEAD: equal hashes mean equal content."""
    tracked = {p: _git(repo, "ls-tree", "HEAD", "--", p).split() for p in DECIDING_PATHS}
    return {p: fields[2] for p, fields in tracked.items() if fields}


# --- freezing --------------------------------------------------------------------------


def frozen_system(system: Mapping[str, Any]) -> dict[str, Any]:
    """How a system decides on test: the thresholds tuned on all of val, or none to tune."""
    if "zero_shot" in system:
        return {"tuned": False, "threshold": system["zero_shot"].get("threshold")}
    block = system["in_sample"]
    key = "thresholds" if "thresholds" in block else "threshold"
    return {"tuned": True, key: block[key]}


def check_summary(summary: Mapping[str, Any], lang: str, pilot: str, name: str) -> None:
    wrong = []
    if summary.get("dirty") is not False:
        wrong.append("made with uncommitted changes")
    if summary.get("protocol", {}).get("name") != "m1":
        wrong.append("not under protocol m1")
    if summary.get("label", "").startswith("SMOKE"):
        wrong.append("a smoke run")
    if summary.get("dataset", {}).get("lang") != lang or summary.get("pilot") != pilot:
        wrong.append(f"not the {pilot} val set of {lang}")
    if not summary.get("setup"):
        wrong.append("older than D-078 (no setup): run it again")
    if wrong:
        raise ValueError(f"{name}: {'; '.join(wrong)}")


def shared_setup(summary: Mapping[str, Any]) -> dict[str, Any]:
    """What must be the same in every language for the results to be pooled (as D-065)."""
    setup = summary["setup"]
    return {
        **{k: setup["config"][k] for k in ("seed", "context_passages", "k", "embedder")},
        "config_names": {k: setup["config"][k] for k in setup["detection_configs"]},
        "detection_configs": setup["detection_configs"],
        "models": setup["models"],
        "dataset_revision": summary["dataset"]["revision"],
        "refusals": summary["protocol"]["refusals"],
    }


def freeze(
    folder: Path,
    langs: Sequence[str],
    gold_langs: Sequence[str],
    gold_from: str,
    without: Mapping[str, str],
) -> dict[str, Any]:
    """The frozen file's content. ``gold_from`` names the synthetic val set whose thresholds
    and detection config the natural answers get. A system may be missing only if ``without``
    gives the reason, which is stored."""
    if unknown := sorted(set(without) - set(SYSTEMS)):
        raise ValueError(f"not a system: {unknown}")
    if empty := sorted(name for name, why in without.items() if not why.strip()):
        raise ValueError(f"no reason given for leaving out {empty}")
    required = [s for s in SYSTEMS if s not in without]
    plan = {
        "typed": ("typed", langs),
        "entity": ("entity", langs),
        "gold": (gold_from, gold_langs),
    }
    sets: dict[str, Any] = {}
    for name, (pilot, wanted) in plan.items():
        sets[name] = {"val_set": pilot, "languages": {}}
        for lang in wanted:
            path = folder / (f"val_{lang}.json" if pilot == "typed" else f"val_{lang}_{pilot}.json")
            if not path.is_file():
                raise ValueError(f"{name}: no val result {path.name}; every language needs one")
            summary = json.loads(path.read_text(encoding="utf-8"))
            check_summary(summary, lang, pilot, path.name)
            found = summary["detection_val"]
            if missing := [s for s in required if s not in found]:
                raise ValueError(f"{path.name}: no result for {missing}")
            shared = shared_setup(summary)
            if sets[name].setdefault("setup", shared) != shared:
                other = sets[name]["setup"]
                fields = [k for k in shared if shared[k] != other[k]]
                raise ValueError(
                    f"{path.name}: {', '.join(fields)} differ from the other languages"
                )
            sets[name]["languages"][lang] = {
                "val_file": path.name,
                "val_sha256": sha256_file(path),
                "val_run_id": summary["run_id"],
                "val_commit": summary["git_commit"],
                "trees": summary["setup"]["trees"],
                "systems": {s: frozen_system(found[s]) for s in required},
            }
    return {"decision": "D-078", "protocol": "final", "without": dict(without), "sets": sets}


def differences(frozen: Mapping[str, Any], lang: str, now: Mapping[str, Any]) -> list[str]:
    """Settings of ``now`` (as :func:`shared_setup`, without the models, which are compared after
    they load) that are not the frozen ones. The code is compared by :func:`changed_trees`."""
    setup = frozen["setup"]
    if lang not in frozen["languages"]:
        return [f"no frozen decision for {lang}"]
    return [k for k, v in now.items() if setup[k] != v]


def changed_trees(frozen: Mapping[str, Any], lang: str, now: Mapping[str, str]) -> list[str]:
    old = frozen["languages"][lang]["trees"]
    return sorted(p for p in {*old, *now} if old.get(p) != now.get(p))


# --- scoring ---------------------------------------------------------------------------


def gold_scored(records: Sequence[Record]) -> list[Record]:
    """The gold answers every system is scored on: all but those the annotators labelled a
    refusal. An answer that a system wrongly took for a refusal stays in and counts as
    "nothing hallucinated"; leaving it out would let a system drop answers it cannot judge."""
    if unlabelled := [r.id for r in records if r.labels is None]:
        raise ValueError(f"{len(unlabelled)} gold answers have no label, e.g. {unlabelled[:3]}")
    return [
        r.model_copy(update={"refusal": None})
        for r in records
        if r.labels.response is not ResponseLabel.REFUSAL
    ]


def refusal_agreement(records: Sequence[Record]) -> dict[str, int]:
    """The detector's refusals against the annotators' on the gold set."""
    pairs = [(r.labels.response is ResponseLabel.REFUSAL, bool(r.refusal)) for r in records]
    return {
        "n": len(pairs),
        "labelled_refusals": sum(g for g, _ in pairs),
        "found": sum(g and p for g, p in pairs),
        "missed": sum(g and not p for g, p in pairs),
        "wrongly_taken_for_refusals": sum(p and not g for g, p in pairs),
    }


def _counts(r: Record) -> tuple:
    """One answer's part of every metric with an interval, so that resampling is cheap."""
    predicted, score = response_prediction(r)
    g, p = gold_spans(r), predicted_spans(r)
    gc, pc = _chars(g), _chars(p)
    gt, pt = _token_set(r.answer, gc), _token_set(r.answer, pc)
    exact = sum(min(g.count(s), p.count(s)) for s in set(g))
    return (
        r.labels.response is ResponseLabel.HALLUCINATED,
        predicted,
        score,
        (2 * len(gc & pc), len(gc) + len(pc)),
        (len(gt & pt), len(gt | pt)),
        (2 * exact, len(g) + len(p)),
    )


def _response(metric: str) -> Callable[[Sequence[tuple]], float | None]:
    def value(rows: Sequence[tuple]) -> float | None:
        scores = [r[2] for r in rows] if metric == "auroc" else None
        return binary_metrics([r[0] for r in rows], [r[1] for r in rows], scores)[metric]

    return value


def _ratio(i: int) -> Callable[[Sequence[tuple]], float | None]:
    def value(rows: Sequence[tuple]) -> float | None:
        below = sum(r[i][1] for r in rows)
        return sum(r[i][0] for r in rows) / below if below else None

    return value


_METRIC_FNS = {
    **{m: _response(m) for m in ("f1", "balanced_accuracy", "auroc")},
    **{m: _ratio(i) for i, m in enumerate(("span_f1", "token_iou", "exact_f1"), start=3)},
}


def rate_check(now: Any, old: Any, tolerance: float, borderline: float) -> dict[str, Any]:
    """Whether every rate of ``now`` is that of ``old``, up to rounding on another GPU: within
    ``tolerance``, or ``borderline / size`` if that is more, where size is the block's answers or
    gold spans. In a small group one borderline answer moves a rate far. Counts are not compared;
    a rate that is defined on one side only is a difference."""
    worst = {"passed": True, "difference": 0.0, "where": ""}

    def walk(a: Any, b: Any, size: int, path: str) -> None:
        nonlocal worst
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            size = a.get("n") or a.get("gold_spans") or size
            for k in sorted({*a, *b}):
                walk(a.get(k), b.get(k), size, f"{path}/{k}")
            return
        if a == b or (isinstance(a, int) and isinstance(b, int)):
            return
        both = isinstance(a, float) and isinstance(b, float)
        gap = abs(a - b) if both else None
        ok = both and gap <= max(tolerance, borderline / size)
        if (ok, -(gap or 0)) < (worst["passed"], -(worst["difference"] or 0)):
            worst = {"passed": ok, "difference": gap, "where": path}

    pooled = now.get("pooled", {}) if isinstance(now, Mapping) else {}
    walk(now, old, pooled.get("n") or pooled.get("gold_spans") or 1, "")
    return worst


def gold_fingerprint(records: Sequence[Record]) -> str:
    """``items_sha256`` of the key file of ``scripts/sample_gold.py``, from the labelled answers:
    equal only if they are exactly the sampled answers, with nothing but labels added."""
    bare = (r.model_copy(update={"labels": None, "sample_id": None}) for r in records)
    lines = [record_to_json(r) + "\n" for r in sorted(bare, key=lambda r: r.id)]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def intervals(records: Sequence[Record], seed: int, n_boot: int | None = None) -> dict[str, Any]:
    """Every ``CI_METRICS`` value with its 95% interval. Questions are resampled, because the
    answers to one question are not independent. ``[low, high]`` is None if undefined.
    ``n_boot`` comes from ``configs/eval/intervals.yaml`` and is stored with each interval."""
    if not records:
        return {m: None for m in CI_METRICS}
    n_boot = n_boot or yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["n_boot"]
    rows = [_counts(r) for r in records]
    groups = [(r.lang, r.question) for r in records]
    out = {}
    for m in CI_METRICS:
        fn = _METRIC_FNS[m]
        if fn(rows) is None:
            out[m] = None
            continue
        res = group_bootstrap(rows, groups, fn, n_boot=n_boot, seed=seed)
        out[m] = {k: res[k] for k in ("value", "ci", "level", "n", "groups")}
        out[m]["n_boot"] = n_boot
    return out


def paired_differences(
    a: Sequence[Record], b: Sequence[Record], seed: int, n_boot: int | None = None
) -> dict[str, Any]:
    """``a`` minus ``b`` for every ``CI_METRICS`` value, on the answers both systems judged.
    Each draw takes the same questions for both, so what makes a question hard for both does
    not widen the interval. ``a`` and ``b`` next to a difference are the two values on these
    shared answers; ``left_out`` counts the answers that only one of them judged."""
    n_boot = n_boot or yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["n_boot"]
    in_a, in_b = ({r.id: r for r in rs} for rs in (a, b))
    if len(in_a) != len(a) or len(in_b) != len(b):
        raise ValueError("an answer is in one system's records twice")
    both = [i for i in in_a if i in in_b]
    for i in both:
        if (in_a[i].answer, in_a[i].labels) != (in_b[i].answer, in_b[i].labels):
            raise ValueError(f"{i}: the two systems judged different answers or labels")
    left_out = {"only_a": len(in_a) - len(both), "only_b": len(in_b) - len(both)}
    out: dict[str, Any] = {"n": len(both), "left_out": left_out}
    rows = [(_counts(in_a[i]), _counts(in_b[i])) for i in both]
    groups = [(in_a[i].lang, in_a[i].question) for i in both]
    for m in CI_METRICS:
        fn = _METRIC_FNS[m]

        def difference(pairs: Sequence[tuple], fn: Callable = fn) -> float | None:
            x, y = fn([p[0] for p in pairs]), fn([p[1] for p in pairs])
            return None if x is None or y is None else x - y

        if not rows or difference(rows) is None:
            out[m] = None
            continue
        res = group_bootstrap(rows, groups, difference, n_boot=n_boot, seed=seed)
        out[m] = {k: res[k] for k in ("value", "ci", "level", "groups", "n_boot")}
        out[m] |= {"a": fn([p[0] for p in rows]), "b": fn([p[1] for p in rows])}
    return out


def largest_difference(a: Any, b: Any, path: str = "") -> tuple[float, str]:
    """The largest absolute difference between two metric blocks of the same shape, and where."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a) != set(b):
            return float("inf"), f"{path}: {sorted(set(a) ^ set(b))}"
        return max((largest_difference(a[k], b[k], f"{path}/{k}") for k in a), default=(0.0, path))
    numbers = all(isinstance(x, int | float) and not isinstance(x, bool) for x in (a, b))
    if numbers:
        return abs(a - b), path
    return (0.0 if a == b else float("inf")), path
