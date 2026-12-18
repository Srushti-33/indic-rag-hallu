"""Export an annotator's latest saves as labelled records."""

import argparse
from pathlib import Path

from indichallu.annotate import core
from indichallu.data.schema import write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export annotation saves as labelled JSONL records."
    )
    parser.add_argument("--items", required=True, help="Path to the items JSONL file")
    parser.add_argument("--saves", required=True, help="Path to the annotator's saves")
    parser.add_argument("--out", required=True, help="Output JSONL path inside data/annotations/")

    args = parser.parse_args(argv)

    # Annotation exports stay in data/annotations/, the part of data/ that .gitignore covers
    # (data/ itself is not ignored as a whole): labelled annotations are private until release.
    private_dir = (ROOT / "data" / "annotations").resolve()
    out_path = Path(args.out).resolve()

    if not out_path.is_relative_to(private_dir) or out_path == private_dir:
        parser.error(
            f"output must be a file inside {private_dir}; annotations are private until "
            "release and only that folder is gitignored"
        )

    # Store treats a missing file as "no saves yet"; here it is a wrong path.
    if not Path(args.saves).is_file():
        parser.error(f"saves file not found: {args.saves}")

    try:
        _, records = core.load_items(args.items)
        annotations = core.Store(args.saves).latest
    except (OSError, ValueError) as err:
        parser.error(str(err))

    # data/annotations/ also holds the items, every annotator's append-only saves and their
    # .torn backups, so never replace a file. Checked after Store, which may create a .torn.
    if out_path.exists():
        parser.error(f"output already exists: {out_path}; delete it or choose another name")

    unknown_ids = sorted(set(annotations) - set(records))
    if unknown_ids:
        parser.error(
            "save file references item IDs not found in the items file: " + ", ".join(unknown_ids)
        )

    flagged_without_labels = sum(ann.flagged and ann.labels is None for ann in annotations.values())

    try:
        labelled = core.labelled_records(records, annotations)
    except ValueError as err:
        parser.error(str(err))

    written = write_jsonl(labelled, out_path)

    print(
        f"Wrote {written} labelled records; "
        f"omitted {flagged_without_labels} flagged items without labels."
    )


if __name__ == "__main__":
    main()
