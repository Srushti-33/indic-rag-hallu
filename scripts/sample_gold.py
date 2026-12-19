"""T68 gold sample: T56 test answers -> blind item files for annotation (PLAN T68, D-058).

    python scripts/sample_gold.py --lang hi --runs results/runs/<qwen3> <qwen25> <llama31>

The runs are one language's T56 test runs, one per generator, on the same questions under
the natural condition. From them it draws ``per_language`` answers (``configs/annotation/
gold.yaml``), the same number from each generator. Within a generator the draw is
stratified by whether the gold passage was among the passages the generator was shown,
in proportion to how often that happened, so the sample keeps the natural mix of
retrieval successes and failures. Empty answers are left out: there is nothing to label.

Of the sample, ``double_fraction`` (rounded up) is labelled by both annotators, drawn
with the same stratification; the rest is split between the two annotators, so each
labels the same number of items. Every choice is a sha256 ranking of the seed and the
answer's generator and question id: the same runs give the same sample.

Writes to ``data/annotations/`` (git-ignored; private until the release, D-058):

* ``gold-<lang>-set1.jsonl``, ``gold-<lang>-set2.jsonl``: one annotator's items each,
  for ``python -m indichallu.annotate.app --items <file> --annotator a1``. Blind in the
  file itself, not only in the tool: the generator is replaced by a placeholder (the
  decoding is the same for all three), no passage is marked gold, and ``answerable`` is
  unset, since an annotator may open the file;
* ``gold-<lang>.jsonl``: every sampled item, unblinded, for adjudication and the gold
  set (T70): labels are joined to these records, never to the blind copies;
* ``gold-<lang>-key.json``: which run, generator and question each item came from, the
  strata counts, and the config. Written last, so a complete key means a complete batch.

Items get new ids (``<lang>-g001`` ...) in a shuffled order, so neither the id nor the
position says which generator or question an item came from (guidelines §2, D-050).
Every item carries a sample_id, the SHA-256 hash of the key file, which also
contains a hash of the sampled records. The blind and unblinded copies share
this identity. Annotation saves are checked against the sample identity,
answer text and passage texts in retrieval order.

Running it again on the same runs rewrites nothing; different output refuses to
overwrite the files. A new sample is also refused while the annotation tool's
label files for the old one (``gold-<lang>-set1.a1.jsonl`` ...) are still in the
folder, to protect existing annotation work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

from indichallu.data.download import REPO_ROOT
from indichallu.data.schema import GeneratorInfo, Record, read_jsonl, record_to_json

CONFIG = REPO_ROOT / "configs" / "annotation" / "gold.yaml"
OUT_DIR = REPO_ROOT / "data" / "annotations"
BLIND_MODEL = "blind"  # what the annotators' files say instead of the generator


@dataclass(frozen=True)
class Answer:
    generator: str  # the generation config's name, e.g. qwen25_7b
    run_id: str
    record: Record

    @property
    def gold_shown(self) -> bool:
        """Was the gold passage among the passages the generator was shown?"""
        return any(p.is_gold for p in self.record.retrieved)

    @property
    def stratum(self) -> tuple[str, bool]:
        return (self.generator, self.gold_shown)


def load_config(path: Path = CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg["sets"] != 2:
        raise ValueError("double annotation needs exactly two item sets")
    if cfg["per_language"] % len(cfg["generators"]):
        raise ValueError("per_language must split equally over the generators")
    if not 0 < cfg["double_fraction"] <= 1:
        raise ValueError("double_fraction must be in (0, 1]")
    n_double = math.ceil(round(cfg["double_fraction"] * cfg["per_language"], 9))
    if (cfg["per_language"] - n_double) % 2:
        raise ValueError("the single items must split equally between the two annotators")
    return cfg


def load_run(run_dir: Path, lang: str, split: str = "test") -> tuple[list[Answer], dict]:
    """One generator's answers, and the run facts the key records. The gold set is test
    answers; the guideline pilot (``sample_pilot.py``) is val answers."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    if meta["status"] != "completed":
        raise ValueError(f"{run_dir}: run status {meta['status']!r}, not completed")
    if meta["git"]["dirty"]:  # the gold set comes from committed code only (--require-clean)
        raise ValueError(f"{run_dir}: run from a working tree with uncommitted changes")
    if cfg["split"] != split:
        raise ValueError(f"{run_dir}: a {cfg['split']} run; this sample is {split} answers")
    if cfg.get("condition", "natural") != "natural":
        raise ValueError(f"{run_dir}: condition {cfg['condition']!r}; the gold set is natural")
    if cfg["lang"] != lang:
        raise ValueError(f"{run_dir}: language {cfg['lang']!r}, expected {lang!r}")
    records = list(read_jsonl(run_dir / "records.jsonl"))
    ids = [r.id for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{run_dir}: a question is answered twice")
    info = {
        "run_id": meta["run_id"],
        "generator": cfg["generator"],
        "commit": meta["git"]["commit"],
        "dirty": meta["git"]["dirty"],
        "questions": len(records),
    }
    return [Answer(cfg["generator"], meta["run_id"], r) for r in records], info


def check_runs(runs: list[tuple[list[Answer], dict]], generators: list[str]) -> None:
    """One run per configured generator, no other, all on the same questions: a missing
    generator must stop the sample, not hand its share to the others (CodeRabbit, #113)."""
    if not runs:
        raise ValueError("no runs")
    names = [info["generator"] for _, info in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"a generator has more than one run: {names}")
    if sorted(names) != sorted(generators):
        raise ValueError(f"runs from {sorted(names)}; the gold set needs {sorted(generators)}")
    questions = [sorted(a.record.id for a in answers) for answers, _ in runs]
    if any(q != questions[0] for q in questions):
        raise ValueError("the runs answer different questions")


def rank(seed: int, *parts: str) -> str:
    """A fixed pseudo-random order: sha256 of the seed and the parts."""
    return hashlib.sha256(":".join([str(seed), *parts]).encode("utf-8")).hexdigest()


def allocate(total: int, sizes: dict) -> dict:
    """``total`` split over the strata in proportion to their sizes, by largest remainder
    (ties to the stratum that sorts first). No stratum gets more than it has."""
    n = sum(sizes.values())
    if not 0 <= total <= n:
        raise ValueError(f"cannot draw {total} from {n}")
    exact = {k: total * v / n for k, v in sizes.items()} if n else {}
    quota = {k: math.floor(x) for k, x in exact.items()}
    order = sorted(exact, key=lambda k: (-(exact[k] - quota[k]), str(k)))
    for k in order[: total - sum(quota.values())]:
        quota[k] += 1
    return quota


def _draw(pool: list[Answer], total: int, seed: int, lang: str, tag: str) -> list[Answer]:
    """``total`` answers from ``pool``, stratified by (generator, gold shown)."""
    strata: dict[tuple[str, bool], list[Answer]] = {}
    for a in pool:
        strata.setdefault(a.stratum, []).append(a)
    quota = allocate(total, {k: len(v) for k, v in strata.items()})
    out = []
    for k in sorted(strata, key=str):
        ranked = sorted(strata[k], key=lambda a: rank(seed, lang, tag, a.generator, a.record.id))
        out += ranked[: quota[k]]
    return out


def sample(answers: list[Answer], per_language: int, seed: int, lang: str) -> list[Answer]:
    """``per_language`` answers, the same number per generator, each generator's share
    stratified by whether the gold passage was shown."""
    generators = sorted({a.generator for a in answers})
    if per_language % len(generators):
        raise ValueError(f"{per_language} does not split equally over {len(generators)} generators")
    per = per_language // len(generators)
    out = []
    for g in generators:
        pool = [a for a in answers if a.generator == g and a.record.answer.strip()]
        if per > len(pool):
            raise ValueError(f"{g}: {len(pool)} non-empty answers, {per} needed")
        out += _draw(pool, per, seed, lang, "sample")
    return out


def assign(chosen: list[Answer], double_fraction: float, seed: int, lang: str) -> list[dict]:
    """Item ids in a shuffled order, which items both annotators label, and each other
    item's annotator. The single items alternate between the annotators within each
    stratum, taken one stratum after another, so both sets are the same size (to one item)
    and see the same mix of generators and retrieval outcomes (Claude review, #113)."""
    ordered = sorted(chosen, key=lambda a: rank(seed, lang, "order", a.generator, a.record.id))
    n_double = math.ceil(round(double_fraction * len(ordered), 9))
    double = {id(a) for a in _draw(ordered, n_double, seed, lang, "double")}
    position = {id(a): i for i, a in enumerate(ordered)}
    singles = sorted(
        (a for a in ordered if id(a) not in double),
        key=lambda a: (str(a.stratum), position[id(a)]),
    )
    set_of = {id(a): n % 2 + 1 for n, a in enumerate(singles)}
    rows = []
    for i, a in enumerate(ordered, start=1):
        sets = [1, 2] if id(a) in double else [set_of[id(a)]]
        rows.append(
            {
                "item_id": f"{lang}-g{i:03d}",
                "sets": sets,
                "double": id(a) in double,
                "generator": a.generator,
                "run_id": a.run_id,
                "question_id": a.record.id,
                "gold_shown": a.gold_shown,
                "answerable": a.record.answerable,
            }
        )
    return rows


def blind_copy(record: Record) -> Record:
    """The record as an annotator's file holds it: nothing that hints at a label or at
    which generator wrote the answer (guidelines §2, D-050). The decoding is kept; it is
    the same for every generator (D-051)."""
    d = record.generator.decoding
    blind = record.model_copy(
        update={
            "generator": GeneratorInfo(
                model=BLIND_MODEL,
                revision=BLIND_MODEL,
                decoding={"temperature": d.temperature, "max_new_tokens": d.max_new_tokens},
            ),
            "retrieved": [p.model_copy(update={"is_gold": False}) for p in record.retrieved],
            "answerable": None,
            # T56 records carry none of these; cleared so that no detector output can ever
            # reach an annotator's file
            "claims": [],
            "labels": None,
            "refusal": None,
            "response_score": None,
        }
    )
    return Record.model_validate_json(record_to_json(blind))


def _counts(answers: list[Answer] | list[dict], key) -> dict[str, int]:
    c = Counter(key(a) for a in answers)
    return {k: c[k] for k in sorted(c)}


def _stratum_name(generator: str, gold_shown: bool) -> str:
    return f"{generator}/{'gold_shown' if gold_shown else 'gold_not_shown'}"


def build(lang: str, run_dirs: list[Path], cfg: dict) -> dict[str, str]:
    """Every output file's name and text."""
    runs = sorted((load_run(d, lang) for d in run_dirs), key=lambda r: r[1]["generator"])
    check_runs(runs, cfg["generators"])
    answers = [a for got, _ in runs for a in got]
    chosen = sample(answers, cfg["per_language"], cfg["seed"], lang)
    rows = assign(chosen, cfg["double_fraction"], cfg["seed"], lang)
    by_key = {(a.generator, a.record.id): a for a in chosen}
    items = {
        r["item_id"]: by_key[(r["generator"], r["question_id"])].record.model_copy(
            update={"id": r["item_id"]}
        )
        for r in rows
    }
    for rec in items.values():  # the copy skipped validation; the new id must still pass
        Record.model_validate_json(record_to_json(rec))

    def jsonl(ids: list[str], blind: bool) -> str:
        recs = (blind_copy(items[i]) if blind else items[i] for i in ids)
        return "".join(record_to_json(r) + "\n" for r in recs)

    stratum = lambda x: _stratum_name(*x.stratum)  # noqa: E731
    row_stratum = lambda r: _stratum_name(r["generator"], r["gold_shown"])  # noqa: E731
    key = {
        "task": "T68",
        "decision": "D-058",
        "lang": lang,
        "config": cfg,
        "runs": [info for _, info in runs],
        "excluded_empty_answers": sum(not a.record.answer.strip() for a in answers),
        "population": _counts(answers, stratum),
        "sample": _counts(rows, row_stratum),
        "double": _counts([r for r in rows if r["double"]], row_stratum),
        "set_sizes": {f"set{s}": sum(s in r["sets"] for r in rows) for s in (1, 2)},
        "answerable_in_sample": _counts(rows, lambda r: str(r["answerable"])),
        "items": rows,
    }
    key["items_sha256"] = hashlib.sha256(
        jsonl([r["item_id"] for r in rows], blind=False).encode("utf-8")
    ).hexdigest()
    key_text = json.dumps(key, indent=2, ensure_ascii=False) + "\n"
    sample_id = hashlib.sha256(key_text.encode("utf-8")).hexdigest()

    items = {
        item_id: rec.model_copy(update={"sample_id": sample_id}) for item_id, rec in items.items()
    }
    return {
        f"gold-{lang}.jsonl": jsonl([r["item_id"] for r in rows], blind=False),
        f"gold-{lang}-set1.jsonl": jsonl([r["item_id"] for r in rows if 1 in r["sets"]], True),
        f"gold-{lang}-set2.jsonl": jsonl([r["item_id"] for r in rows if 2 in r["sets"]], True),
        f"gold-{lang}-key.json": key_text,
    }  # the key last: write() keeps this order, so a complete key means a complete batch


def write(files: dict[str, str], out_dir: Path) -> bool:
    """Write the files, in order, each through a temporary file and a rename, so none is
    ever half written; False if they were already there, unchanged. Refuses to replace
    different content (saved labels point at these item ids), and refuses a new sample
    while label files from the annotation tool are in the folder."""
    out_dir = Path(out_dir)
    existing = {n: out_dir / n for n in files if (out_dir / n).exists()}
    changed = [n for n, p in existing.items() if p.read_text(encoding="utf-8") != files[n]]
    if changed:
        raise FileExistsError(
            f"{out_dir}: {changed} exist with different content; saved labels refer to their "
            "item ids, so move them away first if a new sample is really intended"
        )
    if len(existing) == len(files):
        return False
    stores = sorted(
        p.name
        for n in files
        if n.endswith(".jsonl")
        for p in out_dir.glob(f"{n[: -len('.jsonl')]}.*.jsonl")
    )
    if stores:
        raise FileExistsError(
            f"{out_dir}: label files {stores} belong to an earlier sample; the tool would "
            "match their saves to the new items, so move them away first"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        tmp = out_dir / f".{name}.tmp"
        try:
            tmp.write_text(text, encoding="utf-8", newline="\n")
            tmp.replace(out_dir / name)
        finally:
            tmp.unlink(missing_ok=True)  # no stale temp file after an interrupted write
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lang", required=True)
    p.add_argument("--runs", nargs="+", type=Path, required=True, help="T56 test run folders")
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.lang not in cfg["langs"]:
        p.error(f"--lang {args.lang}: the gold set covers {cfg['langs']} ({args.config})")
    files = build(args.lang, args.runs, cfg)
    wrote = write(files, args.out)
    key = json.loads(files[f"gold-{args.lang}-key.json"])
    print(f"{'wrote' if wrote else 'unchanged'}: {args.out}/gold-{args.lang}*")
    print("sample:", json.dumps(key["sample"]), "double:", json.dumps(key["double"]))
    print("set sizes:", json.dumps(key["set_sizes"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
