"""T62 judge probe: a person checks a sample of the B3 judge's labels (PLAN T62, D-072).

    python scripts/t62_probe.py sample --labelled results/runs/<t62-probe label run>
    python -m indichallu.annotate.app --items data/annotations/t62-probe-hi.jsonl --annotator a1
    python scripts/t62_probe.py score --saves data/annotations/t62-probe-hi.a1.jsonl

``sample`` draws answers the judge called hallucinated and answers it called faithful
(``configs/annotation/t62_probe.yaml``; refusals are labelled without the judge and are left
out). The items are blind: they carry no judge label, generator, condition or gold mark. The
key, with the judge's labels, is for ``score``; the checker must not open it, or the label
run, before saving every item.

``score`` compares the person's response labels with the judge's and applies the pass mark
fixed in the config. A person's ``refusal`` counts as "not hallucinated". Writes counts and
rates only (no text) to ``results/m1/t62_probe_hi.json``.

An item flagged without a label stops ``score``. A second Hindi speaker decides it, blind as
well; the checker saves that label on the item (the last save counts) and runs ``score``
again (D-072).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sample_gold import OUT_DIR, blind_copy, rank, write  # noqa: E402

from indichallu.annotate import core  # noqa: E402
from indichallu.data.download import REPO_ROOT  # noqa: E402
from indichallu.data.schema import Record, read_jsonl, record_to_json  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "annotation" / "t62_probe.yaml"
OUT = REPO_ROOT / "results" / "m1" / "t62_probe_hi.json"
JUDGED = ("hallucinated", "faithful")


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def cell(record_id: str, cfg: dict) -> tuple[str, str]:
    """The generator and condition in a labelled record's id (``<qa>-<gen>-<condition>``)."""
    for g in cfg["generators"]:
        for c in cfg["conditions"]:
            if record_id.endswith(f"-{g}-{c}"):
                return g, c
    raise ValueError(f"{record_id}: not from a probe generator and condition")


def load_label_run(run_dir: Path, cfg: dict) -> tuple[list[Record], dict, dict]:
    """A completed ``label_natural.py`` run over the probe: its records, summary and meta."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    if meta["status"] != "completed":
        raise ValueError(f"{run_dir}: run status {meta['status']!r}, not completed")
    if meta["git"]["dirty"]:
        raise ValueError(f"{run_dir}: run from a working tree with uncommitted changes")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    records = list(read_jsonl(run_dir / "labelled.jsonl"))
    if any(r.lang != cfg["lang"] or r.split != "train" for r in records):
        raise ValueError(f"{run_dir}: the probe is {cfg['lang']} train answers only")
    # dropped answers count as coverage: a cell whose replies were all unreadable was still
    # run, and the pass mark's unreadable limit judges it
    lines = (run_dir / "dropped.jsonl").read_text(encoding="utf-8").splitlines()
    ids = [r.id for r in records] + [json.loads(x)["id"] for x in lines if x]
    questions = {(g, c): set() for g in cfg["generators"] for c in cfg["conditions"]}
    for i in ids:
        g, c = cell(i, cfg)
        questions[g, c].add(i.removesuffix(f"-{g}-{c}"))
    if missing := sorted(k for k, q in questions.items() if not q):
        raise ValueError(f"{run_dir}: no answers for {missing}")
    # the pass mark has an absolute count, so it holds only for the size fixed in D-072
    n = cfg["questions_per_cell"]
    first = next(iter(questions.values()))
    if (
        len(first) != n
        or any(q != first for q in questions.values())
        or len(ids) != n * len(questions)
    ):
        raise ValueError(f"{run_dir}: every cell must have the same {n} questions, once each")
    return records, summary, meta


def draw(records: list[Record], cfg: dict) -> list[Record]:
    """``per_judge_label`` answers of each judge label (all of them if there are fewer), in
    a shuffled order. A short class is not made up from the other."""
    seed = cfg["seed"]
    chosen = []
    for label in JUDGED:
        pool = sorted(
            (r for r in records if r.labels.response == label), key=lambda r: rank(seed, r.id)
        )
        chosen += pool[: cfg["per_judge_label"]]
    return sorted(chosen, key=lambda r: rank(seed, "order", r.id))


def build(run_dir: Path, cfg: dict) -> dict[str, str]:
    """Both output files' name and text."""
    records, summary, meta = load_label_run(run_dir, cfg)
    population = Counter(r.labels.response.value for r in records)
    rows, blind = [], []
    for i, r in enumerate(draw(records, cfg), start=1):
        item_id = f"{cfg['lang']}-t62-{i:02d}"
        generator, condition = cell(r.id, cfg)
        rows.append(
            {
                "item_id": item_id,
                "record_id": r.id,
                "generator": generator,
                "condition": condition,
                "judge": r.labels.response.value,
                "judge_spans": [[s.start, s.end] for s in r.labels.spans],
            }
        )
        blind.append(blind_copy(r).model_copy(update={"id": item_id, "condition": None}))
    key = {
        "task": "T62",
        "decision": "D-072",
        "config": cfg,
        "run_id": meta["run_id"],
        "commit": meta["git"]["commit"],
        "population": dict(sorted(population.items())),
        "judged": summary["judge"]["judged"],
        "dropped": summary["dropped"],
        "items": rows,
    }
    key_text = json.dumps(key, indent=2, ensure_ascii=False) + "\n"
    sample_id = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
    lines = [record_to_json(r.model_copy(update={"sample_id": sample_id})) + "\n" for r in blind]
    name = f"t62-probe-{cfg['lang']}"
    return {f"{name}.jsonl": "".join(lines), f"{name}-key.json": key_text}


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def _rounded(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def check_key(key_text: str, records: dict[str, Record]) -> None:
    """The key must be the one the blind items were written with: item ids repeat between
    samples, so a key from another run would join silently."""
    sample_id = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
    if any(r.sample_id != sample_id for r in records.values()):
        raise ValueError("the key and the item file are from different samples")


def score(key: dict, human: dict[str, Record]) -> dict:
    """The judge against the person, and whether the probe passes. ``human`` holds the
    person's labelled record per item id; every item must be there."""
    missing = [r["item_id"] for r in key["items"] if r["item_id"] not in human]
    if missing:
        raise ValueError(f"{len(missing)} items not labelled, or only flagged: {missing[:5]}")
    counts = {label: Counter() for label in JUDGED}
    both, overlapping = 0, 0
    for row in key["items"]:
        labels = human[row["item_id"]].labels
        said = labels.response == "hallucinated"
        counts[row["judge"]]["checked"] += 1
        counts[row["judge"]]["human_hallucinated"] += said
        if said and row["judge"] == "hallucinated":
            both += 1
            overlapping += any(
                s < h.end and h.start < e for s, e in row["judge_spans"] for h in labels.spans
            )
    hall, faith = counts["hallucinated"], counts["faithful"]
    n_hall = key["population"].get("hallucinated", 0)
    n_faith = key["population"].get("faithful", 0)
    p_hall = _ratio(hall["human_hallucinated"], hall["checked"])
    p_faith = _ratio(faith["checked"] - faith["human_hallucinated"], faith["checked"])
    # hallucinated answers the judge found, and missed, estimated for the whole probe
    found = n_hall * hall["human_hallucinated"] / hall["checked"] if hall["checked"] else 0.0
    lost = n_faith * faith["human_hallucinated"] / faith["checked"] if faith["checked"] else 0.0
    recall = _ratio(found, found + lost)
    unreadable = _ratio(key["dropped"]["no_verdict"] + key["dropped"]["unlocated"], key["judged"])

    bar = key["config"]["pass"]
    checks = {
        "judged_hallucinated": n_hall >= bar["min_judged_hallucinated"],
        "precision_hallucinated": p_hall is not None
        and p_hall >= bar["min_precision_hallucinated"],
        "precision_faithful": p_faith is not None and p_faith >= bar["min_precision_faithful"],
        "recall": recall is not None and recall >= bar["min_recall"],
        "unreadable": unreadable is not None and unreadable <= bar["max_unreadable_fraction"],
    }
    return {
        "task": "T62 judge probe (D-072)",
        "label": "pilot, one person checking, Hindi train answers under degraded retrieval",
        "run_id": key["run_id"],
        "commit": key["commit"],
        "population": key["population"],
        "checked": {label: dict(counts[label]) for label in JUDGED},
        "precision_hallucinated": _rounded(p_hall),
        "precision_faithful": _rounded(p_faith),
        "recall_estimate": _rounded(recall),
        "unreadable_fraction": _rounded(unreadable),
        "span_overlap": {"both_hallucinated": both, "with_overlapping_span": overlapping},
        "pass_mark": bar,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("sample", help="write the blind items and the key")
    a.add_argument("--labelled", type=Path, required=True, help="the label_natural run folder")
    b = sub.add_parser("score", help="compare the saved labels with the judge's")
    b.add_argument("--saves", type=Path, required=True, help="the annotation tool's save file")
    args = p.parse_args(argv)
    cfg = load_config()
    name = f"t62-probe-{cfg['lang']}"
    if args.command == "sample":
        files = build(args.labelled, cfg)
        wrote = write(files, OUT_DIR)  # private folder: the key holds the judge's labels
        key = json.loads(files[f"{name}-key.json"])
        print(f"{'wrote' if wrote else 'unchanged'}: {OUT_DIR}/{name}* ({len(key['items'])} items)")
        return 0
    key_text = (OUT_DIR / f"{name}-key.json").read_text(encoding="utf-8")
    if not args.saves.is_file():
        p.error(f"saves file not found: {args.saves}")
    _, records = core.load_items(OUT_DIR / f"{name}.jsonl")
    OUT.unlink(missing_ok=True)  # a rescore that fails must not leave the old verdict
    core.Store(args.saves)  # validates the file, and repairs a save cut off by a crash
    # one snapshot for the labels, the hash and the counts, if the tool saves meanwhile
    snapshot = args.saves.read_bytes()
    lines = snapshot.decode("utf-8").split("\n")
    history = [core.Annotation.model_validate_json(x) for x in lines if x.strip()]
    saves = {a.item_id: a for a in history}  # the last save of an item counts
    labelled = core.labelled_records(records, saves)
    check_key(key_text, records)
    result = score(json.loads(key_text), {r.id: r for r in labelled})
    # which human labels the result came from: the saves and the key stay private
    result["human_labels"] = {
        "sample_id": hashlib.sha256(key_text.encode("utf-8")).hexdigest(),
        "saves_sha256": hashlib.sha256(snapshot).hexdigest(),
        "annotators": sorted({a.annotator for a in saves.values()}),  # pseudonyms
        # in any save: an item flagged and then decided (D-072) stays counted
        "flagged_items": len({a.item_id for a in history if a.flagged}),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
