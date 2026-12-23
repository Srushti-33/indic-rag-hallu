"""T70: from the annotators' saves to the gold set, in three steps (PLAN T70, D-079).

    python scripts/build_gold.py adjudicate --lang hi   # who disagrees on what
    python -m indichallu.annotate.app --items data/annotations/gold-hi-adjudication.jsonl \\
        --annotator adj                                 # the final label of those answers
    python scripts/build_gold.py build --lang hi        # the labelled gold file
    python scripts/build_gold.py agreement --langs hi mr

Everything is read from and written to ``data/annotations/`` (gitignored, private until the
release). The names are those of ``sample_gold.py`` and the annotation tool: the two item files
``gold-<lang>-set1.jsonl`` and ``-set2.jsonl``, each with one save file
``gold-<lang>-set<n>.<annotator>.jsonl``.

* ``adjudicate`` needs both annotators to be finished. It writes the answers that need a final
  decision as a blind item file for the annotation tool, and ``gold-<lang>-adjudication.md``
  with the labels and notes given. An answer needs one if the two annotators label it
  differently, or if anyone flagged it. ``gold-<lang>-adjudication.json`` keeps the hashes of the
  save files, so a label changed afterwards is noticed.
* ``build`` writes ``gold-<lang>-labelled.jsonl``: every sampled answer with one label. An
  adjudicated answer has the adjudicator's label, any other the annotators'. It stops while a
  label is missing, because the test run takes only the complete sample (D-078).
* ``agreement`` compares the two annotators on the answers both labelled, **before**
  adjudication (D-052), with 95% intervals that resample questions. It reads the copies of the
  saves that the first ``adjudicate`` put in ``gold-first-pass/<lang>/``, so a label changed
  after that never counts as agreement.

No step replaces a file with different content or writes to a save file. Close the annotation tool
first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from indichallu.annotate import core
from indichallu.annotate.compare import _labels, comparison_markdown, differences
from indichallu.data.download import REPO_ROOT
from indichallu.data.schema import Record, record_to_json
from indichallu.eval.agreement import (
    agreement,
    cohen_kappa,
    krippendorff_alpha_nominal,
    span_units,
)
from indichallu.eval.intervals import group_bootstrap

FOLDER = REPO_ROOT / "data" / "annotations"
LANGS = ("hi", "mr")
SEED = 70
N_BOOT = 2000
FIRST_PASS = "gold-first-pass"  # the saves as they were when adjudicate first ran


@dataclass(frozen=True)
class Side:
    """One annotator's item file and saves."""

    name: str
    items: dict[str, Record]
    saves: dict[str, core.Annotation]
    path: Path
    data: bytes  # the save file, as it was read and checked

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    def labelled(self) -> dict[str, Record]:
        return {r.id: r for r in core.labelled_records(self.items, self.saves)}


def read_saves(path: Path) -> tuple[dict[str, core.Annotation], bytes]:
    """The latest save per item, and exactly the bytes that were read. Unlike ``core.Store``
    this never repairs the file: the annotation tool may still be writing to it."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise ValueError(f"{path.name}: the last save is cut off; reopen it in the annotation tool")
    latest = {}
    for line in data.decode("utf-8").split("\n"):
        if line.strip():
            ann = core.Annotation.model_validate_json(line)
            latest[ann.item_id] = ann
    return latest, data


def load_side(items_path: Path, saves_in: Path | None = None) -> Side:
    """The one save file of an item file; the saves must be one annotator's and complete."""
    _, items = core.load_items(items_path)
    found = sorted((saves_in or items_path.parent).glob(f"{items_path.stem}.*.jsonl"))
    if len(found) != 1:
        names = [p.name for p in found]
        raise ValueError(f"{items_path.name}: needs exactly one save file, found {names}")
    saves, data = read_saves(found[0])
    names = sorted({a.annotator for a in saves.values()})
    if len(names) != 1:
        raise ValueError(f"{found[0].name}: expected one annotator's saves, found {names}")
    if unknown := sorted(set(saves) - set(items)):
        raise ValueError(f"{found[0].name}: not in the item file: {unknown[:5]}")
    if missing := sorted(set(items) - set(saves)):
        raise ValueError(f"{found[0].name}: {len(missing)} answers not saved yet: {missing[:5]}")
    return Side(names[0], items, saves, found[0], data)


def load_sides(folder: Path, lang: str, saves_in: Path | None = None) -> tuple[Side, Side]:
    a, b = (load_side(folder / f"gold-{lang}-set{n}.jsonl", saves_in) for n in (1, 2))
    if a.name == b.name:
        raise ValueError(f"{lang}: both sets were labelled by {a.name!r}")
    return a, b


def to_adjudicate(a: Side, b: Side) -> dict[str, list[str]]:
    """Item id -> why it needs a final decision."""
    la, lb = a.labelled(), b.labelled()
    out: dict[str, list[str]] = {}
    for i in sorted({*a.items, *b.items}):
        why = []
        if i in la and i in lb and differences(la[i], lb[i]):
            why.append("different labels")
        why += [f"flagged by {s.name}" for s in (a, b) if i in s.saves and s.saves[i].flagged]
        if why:
            out[i] = why
    return out


def write_new(files: dict[Path, str]) -> None:
    """Write the files in order. Each is complete in a temporary file before the first gets its
    name, so the last name means that all are there. An existing file must hold the same text."""
    if changed := [
        p.name for p, t in files.items() if p.exists() and p.read_text(encoding="utf-8") != t
    ]:
        raise ValueError(f"{changed} exist with other content; look at them and move them away")
    staged = {p: p.with_name(f".{p.name}.tmp") for p in files if not p.exists()}
    try:
        for path, tmp in staged.items():
            tmp.write_text(files[path], encoding="utf-8", newline="\n")
        for path, tmp in staged.items():
            tmp.replace(path)
    finally:
        for tmp in staged.values():
            tmp.unlink(missing_ok=True)


def jsonl(records) -> str:
    return "".join(record_to_json(r) + "\n" for r in records)


def snapshot(needed: dict[str, list[str]], a: Side, b: Side) -> str:
    """What the decisions are based on: ``build`` refuses if a save file changed since."""
    data = {"saves_sha256": {x.path.name: x.sha256 for x in (a, b)}, "to_adjudicate": needed}
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def unchanged(folder: Path, lang: str, a: Side, b: Side) -> bool | None:
    """Whether the saves are those of the last ``adjudicate``; None if it has not run."""
    path = folder / f"gold-{lang}-adjudication.json"
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8") == snapshot(to_adjudicate(a, b), a, b)


def keep_first_pass(folder: Path, lang: str, a: Side, b: Side) -> None:
    """Copy the checked saves once, both or none: the folder gets its name when it is complete."""
    kept = folder / FIRST_PASS / lang
    if kept.exists():
        return
    staged = kept.with_name(f".{lang}.tmp")
    if staged.exists():  # an earlier try died here, before anybody was shown a disagreement
        shutil.rmtree(staged)
    staged.mkdir(parents=True)
    for side in (a, b):
        (staged / side.path.name).write_bytes(side.data)
    staged.rename(kept)


def adjudication_files(folder: Path, lang: str, a: Side, b: Side) -> dict[Path, str]:
    """The item file comes last: once the tool can open it, the sheet is there as well."""
    needed = to_adjudicate(a, b)
    base = f"gold-{lang}-adjudication"
    files = {folder / f"{base}.json": snapshot(needed, a, b)}
    if not needed:
        return files
    blind = {**a.items, **b.items}
    both = {i: a.items[i] for i in needed if i in a.items and i in b.items}
    saves = tuple({i: s.saves[i] for i in both} for s in (a, b))
    labelled = tuple({i: r for i, r in s.labelled().items() if i in both} for s in (a, b))
    text, _ = comparison_markdown(both, labelled, saves, (a.name, b.name), adjudication=True)
    lines = [text, "# Flagged by the only annotator", ""]
    for side in (a, b):
        given = side.labelled()
        for i in (i for i in needed if i in side.items and i not in both):
            lines += [f"## {i}", "", *_labels(side.name, given.get(i), side.saves[i]), ""]
    files[folder / f"{base}.md"] = "\n".join(lines) + "\n"
    files[folder / f"{base}.jsonl"] = jsonl(blind[i] for i in needed)
    return files


def cmd_adjudicate(folder: Path, lang: str) -> None:
    a, b = load_sides(folder, lang)
    if not unchanged(folder, lang, a, b):
        # decisions made on other labels would still fit the new item file, unseen
        if old := sorted(p.name for p in folder.glob(f"gold-{lang}-adjudication.*.jsonl")):
            raise ValueError(
                f"{lang}: {old} holds decisions on earlier labels; move it away with the other "
                f"gold-{lang}-adjudication files, and decide again"
            )
    keep_first_pass(folder, lang, a, b)
    write_new(adjudication_files(folder, lang, a, b))
    n, total = len(to_adjudicate(a, b)), len({*a.items, *b.items})
    print(f"{lang}: {n} of {total} answers need a final decision")


def final_labels(folder: Path, lang: str) -> tuple[dict[str, core.Annotation], dict]:
    """Every answer's deciding save, and what the build used."""
    a, b = load_sides(folder, lang)
    needed = to_adjudicate(a, b)
    same = unchanged(folder, lang, a, b)
    if same is None:
        raise ValueError(f"{lang}: run adjudicate first")
    if not same:
        raise ValueError(f"{lang}: the annotators' saves changed since adjudicate ran")
    chosen = {**b.saves, **a.saves}  # not adjudicated: both annotators' labels are the same
    used = [a, b]
    if needed:
        c = load_side(folder / f"gold-{lang}-adjudication.jsonl")
        if set(c.items) != set(needed):
            raise ValueError(f"{lang}: the adjudication items are not the disputed answers")
        if c.name in (a.name, b.name):
            raise ValueError(
                f"{lang}: the final decisions need their own pseudonym, not {c.name!r}"
            )
        if open_ := sorted(i for i, x in c.saves.items() if x.labels is None or x.flagged):
            raise ValueError(f"{lang}: {len(open_)} final decisions are still open: {open_[:5]}")
        chosen |= c.saves
        used.append(c)
    versions = sorted({x.guidelines for side in used for x in side.saves.values()})
    reasons = Counter(w.split(" by ")[0] for why in needed.values() for w in why)
    return chosen, {
        "saves_sha256": {x.path.name: x.sha256 for x in used},
        "guidelines": versions,
        "adjudicated": len(needed),
        "adjudicated_because": dict(sorted(reasons.items())),
    }


def labelled_gold(folder: Path, lang: str) -> tuple[str, dict]:
    """The labelled gold file that the saves give now, and its report."""
    chosen, info = final_labels(folder, lang)
    _, full = core.load_items(folder / f"gold-{lang}.jsonl")
    if set(full) != set(chosen):
        raise ValueError(f"{lang}: {len(set(full) ^ set(chosen))} answers are in only one of the "
                         "sample and the annotators' files")  # fmt: skip
    records = sorted(core.labelled_records(full, chosen), key=lambda r: r.id)
    text = jsonl(records)
    report = {
        "decision": "D-079",
        "lang": lang,
        "answers": len(records),
        "labels": dict(sorted(Counter(r.labels.response.value for r in records).items())),
        "span_types": dict(
            sorted(
                Counter(
                    s.type.value if s.type else "UNTYPED" for r in records for s in r.labels.spans
                ).items()
            )
        ),
        **info,
        "labelled_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    return text, report


def check_current(path: Path, lang: str) -> None:
    """Refuse a labelled gold file that the saves next to it do not give (any more). The one test
    run calls this: a rebuild that stops leaves the earlier labelled file where it is."""
    text, _ = labelled_gold(path.parent, lang)
    if path.read_bytes() != text.encode("utf-8"):
        raise ValueError(
            f"{path.name} does not have the labels that the annotators' files give now; "
            "move it and its report away and run build_gold.py build again"
        )


def cmd_build(folder: Path, lang: str) -> None:
    text, report = labelled_gold(folder, lang)
    write_new(
        {
            folder / f"gold-{lang}-labelled.report.json": json.dumps(report, indent=2) + "\n",
            folder / f"gold-{lang}-labelled.jsonl": text,  # last: it never exists without a report
        }
    )
    print(f"{lang}: {report['answers']} labelled answers, {report['adjudicated']} adjudicated")
    if len(report["guidelines"]) > 1:
        print(f"warning: labelled under different guidelines versions: {report['guidelines']}")


# --- agreement ---------------------------------------------------------------------------


def _kappa(pairs) -> float | None:
    return cohen_kappa([a.labels.response for a, _ in pairs], [b.labels.response for _, b in pairs])


def _alpha(pairs) -> float | None:
    return krippendorff_alpha_nominal(span_units(pairs))


def with_intervals(pairs, n_boot: int) -> dict:
    """The two headline numbers with 95% intervals; None if both labelled nothing."""
    if not pairs:
        return {"response_kappa": None, "span_alpha_token": None}
    groups = [(a.lang, a.question) for a, _ in pairs]
    return {
        name: group_bootstrap(pairs, groups, fn, n_boot=n_boot, seed=SEED)
        for name, fn in (("response_kappa", _kappa), ("span_alpha_token", _alpha))
    }


def agreement_report(folder: Path, langs: list[str], n_boot: int = N_BOOT) -> dict:
    left, right, unlabelled, hashes = [], [], {}, {}
    for lang in langs:
        if not (folder / FIRST_PASS / lang).is_dir():
            raise ValueError(f"{lang}: run adjudicate first; it keeps the first labels")
        a, b = load_sides(folder, lang, folder / FIRST_PASS / lang)
        hashes |= {x.path.name: x.sha256 for x in (a, b)}
        double = sorted(set(a.items) & set(b.items))
        la, lb = a.labelled(), b.labelled()
        both = [i for i in double if i in la and i in lb]
        unlabelled[lang] = len(double) - len(both)
        left += [la[i] for i in both]
        right += [lb[i] for i in both]
    pairs = list(zip(left, right, strict=True))
    measures = agreement(left, right)
    for lang in langs:  # a language without one comparable answer is shown, not dropped
        measures["per_language"].setdefault(lang, agreement([], [])["pooled"])
    return {
        "decision": "D-079",
        "label": "agreement of two annotators per language, before adjudication",
        "langs": langs,
        "saves_sha256": hashes,
        "double_without_both_labels": unlabelled,  # flagged without a label: cannot be compared
        "headline": {
            "pooled": with_intervals(pairs, n_boot),
            "per_language": {
                x: with_intervals([p for p in pairs if p[0].lang == x], n_boot) for x in langs
            },
        },
        **measures,
    }


def cmd_agreement(folder: Path, langs: list[str]) -> None:
    report = agreement_report(folder, langs)
    path = folder / f"gold-agreement-{'-'.join(langs)}.json"
    write_new({path: json.dumps(report, ensure_ascii=False, indent=2) + "\n"})
    print(f"wrote {path.name}: {report['pooled']['items_both']} answers labelled by both")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("adjudicate", "build"):
        sub.add_parser(name).add_argument("--lang", required=True, choices=LANGS)
    g = sub.add_parser("agreement")
    g.add_argument("--langs", nargs="+", default=list(LANGS), choices=LANGS)
    args = p.parse_args(argv)
    try:
        if args.command == "agreement":
            cmd_agreement(FOLDER, args.langs)
        else:
            {"adjudicate": cmd_adjudicate, "build": cmd_build}[args.command](FOLDER, args.lang)
    except (OSError, ValueError) as err:
        print(f"build_gold: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
