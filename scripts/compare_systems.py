"""Our system against each baseline on the same test answers (PLAN T74, DECISIONS D-080).

    python scripts/compare_systems.py --set typed --system ours_c2

Reads the finished test runs (``results/test/``, ``results/runs/``) and writes
``results/test/compare_<set>_<system>.json``: for every other system the difference of each
metric (``--system`` minus the other), with a paired 95% interval, per language and pooled.
For B5 it adds how often its flagged English words could not be
placed on the original answer (C6). Nothing is
printed but the file name: test numbers stay private until the release (D-078).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_test_eval as rte  # noqa: E402

from indichallu.eval import final  # noqa: E402
from indichallu.runs import git_info  # noqa: E402

B5 = "b5_translate_test"


def compare(which: str, system: str, runs: Path) -> dict:
    found = rte.finished(which)
    first = next(iter(found.values()))
    if system not in first["systems"]:
        raise rte.Refused(f"no test result of {system}")
    seed = rte.load(rte.FREEZE)["sets"][which]["setup"]["seed"]

    def records(name: str) -> dict[str, list]:
        return {x: rte.stored_records(runs, which, name, s) for x, s in found.items()}

    ours, against = records(system), {}
    for other in first["systems"]:
        if other == system:
            continue
        theirs = records(other)
        pooled = [[r for rs in side.values() for r in rs] for side in (ours, theirs)]
        against[other] = {
            "per_language": {x: final.paired_differences(ours[x], theirs[x], seed) for x in found},
            "pooled": final.paired_differences(*pooled, seed),
        }
    git = git_info(rte.ROOT)  # this script is not one of the frozen, deciding files
    out = {
        "label": f"test — {system} (a) minus each other system (b), {which} set, D-080",
        "git_commit": git["commit"],
        "dirty": git["dirty"],
        "split": "test",
        "source": first["source"],
        "set": which,
        "system": system,
        "languages": list(found),
        "run_id": [s["run_id"] for s in found.values()],
        "run_git_commits": sorted({s["git_commit"] for s in found.values()}),
        "freeze_sha256": first["freeze_sha256"],
        "against": against,
    }
    if B5 in first["systems"]:
        out["b5_projection"] = {
            "answers": "all that B5 ran on, also those left out of the comparison",
            "per_language": {x: s["systems"][B5]["projection"] for x, s in found.items()},
        }
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--set", required=True, choices=final.SETS)
    p.add_argument("--system", required=True, choices=final.SYSTEMS)
    p.add_argument("--runs", type=Path, default=rte.ROOT / "results" / "runs")
    args = p.parse_args(argv)
    try:
        result = compare(args.set, args.system, args.runs)
    except ValueError as err:
        print(f"compare_systems: {err}", file=sys.stderr)
        return 2
    path = rte.OUT / f"compare_{args.set}_{args.system}.json"
    rte.dump(path, result)
    print(f"wrote {path.name}; keep it private")
    return 0


if __name__ == "__main__":
    sys.exit(main())
