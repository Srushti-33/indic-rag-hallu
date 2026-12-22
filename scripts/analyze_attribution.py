"""Attribution of SUPPORTED claims on a val run (see ``indichallu.eval.attribution``).

    python scripts/analyze_attribution.py --run results/runs/<run_id>

Reads the run's stored cross-validated records (no model is loaded) and writes
``results/m1/attribution_val_<lang>.json``. Val only: a test run is refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from indichallu.data.schema import Record, Split
from indichallu.eval.attribution import attribution

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_val_eval import fold_of  # noqa: E402

SYSTEM = "ours_c2"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/m1"))
    args = p.parse_args(argv)
    path = args.run / f"{SYSTEM}.val.cv.jsonl"
    records = [Record.model_validate_json(x) for x in path.read_text("utf-8").splitlines() if x]
    if any(r.split is not Split.VAL for r in records):
        raise SystemExit("val records only")
    langs = sorted({r.lang for r in records})
    if len(langs) != 1:
        raise SystemExit(f"one language per run, found {langs}")
    summary = json.loads((args.run / "summary.json").read_text("utf-8"))
    folds = summary["detection_val"][SYSTEM]["cross_validated"]["folds"]
    entail = {f["fold"]: f["thresholds"]["entail"] for f in folds}
    k = len(folds)
    sizes = {f["fold"]: f["n_held_out"] for f in folds}
    if sizes != {i: sum(fold_of(r, k) == i for r in records) for i in range(k)}:
        raise SystemExit("the records do not split into the run's folds")
    result = {
        "label": "val, synthetic pilot set: faithful answers are verbatim gold-passage sentences",
        "run_id": summary["run_id"],
        "git_commit": summary["git_commit"],
        "system": SYSTEM,
        "lang": langs[0],
        "entail_thresholds_by_fold": [entail[i] for i in range(k)],
        **attribution(records, lambda r: entail[fold_of(r, k)]),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"attribution_val_{langs[0]}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
