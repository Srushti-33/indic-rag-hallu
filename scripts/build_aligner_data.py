"""Training and validation pairs for the C3 aligner (PLAN T63, DECISIONS D-053).

    python scripts/build_aligner_data.py download        # IndicXNLI train + dev, ~2 GB
    python scripts/build_aligner_data.py build [--langs hi mr]

``build`` writes ``data/processed/aligner/{train,val,xnli_dev}.jsonl`` (gitignored) and
``results/m1/aligner_data.json``: the config, the languages with translated RAGTruth, the
count of pairs per language, source and label (and per kind), why sentences were skipped,
and the SHA-256 of each file, which the training run checks before reading it.

* ``train``: IndicXNLI train (sampled per label), IndicQA train passages, translated
  RAGTruth train; shuffled with the seed.
* ``val``: IndicQA val passages and translated RAGTruth val. Model selection reads only
  this file (D-053).
* ``xnli_dev``: IndicXNLI dev, whole, reported next to the selection metric.

Test passages are never read. Peak memory is about 2 GB: one IndicXNLI train file (about
230 MB of JSON) is parsed at a time. IndicQA files must already be downloaded
(``scripts/download_indicqa.py --all``); RAGTruth languages come from
``scripts/translate_ragtruth.py run``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

from indichallu.data.download import (
    DEFAULT_DATA_ROOT,
    INDICXNLI_CONFIG,
    REPO_ROOT,
    fetch,
    load_pinned_dataset,
    verified_local_path,
)
from indichallu.data.loaders.indicqa import load_indicqa
from indichallu.data.schema import Split, read_jsonl
from indichallu.data.split import split_dataset
from indichallu.data.synth.aligner_pairs import (
    check_groups,
    counts,
    indicqa_pairs,
    load_xnli,
    ragtruth_pairs,
    write_pairs,
    xnli_pairs,
)

CONFIG = REPO_ROOT / "configs" / "aligner" / "data.yaml"
SUMMARY = REPO_ROOT / "results" / "m1" / "aligner_data.json"


def load_config(path: Path = CONFIG) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg.get("xnli_train_per_label"), int) or cfg["xnli_train_per_label"] < 1:
        raise ValueError(f"{path}: xnli_train_per_label must be a positive int")
    return cfg


def download(langs: list[str], data_root: Path) -> None:
    dataset = load_pinned_dataset(INDICXNLI_CONFIG)
    print(f"{dataset.repo}@{dataset.revision[:12]} ({dataset.licence})")
    for split in ("train", "dev"):
        for lang in langs:
            key = f"{split}.{lang}"
            pinned = dataset.files[key]
            dest, new = fetch(
                dataset.url(key),
                dataset.local_path(key, data_root),
                sha256=pinned.sha256,
                size=pinned.size,
            )
            status = "downloaded" if new else "present"
            print(f"  {key}: {dest} ({pinned.size:,} bytes, sha256 ok, {status})")


def build(cfg: dict, langs: list[str], data_root: Path, out_dir: Path, summary: Path) -> dict:
    seed = int(cfg["seed"])
    windows = {"window_sentences": cfg["window_sentences"], "stride": cfg["window_stride"]}
    xnli = load_pinned_dataset(INDICXNLI_CONFIG)
    indicqa = load_pinned_dataset()
    rt_dir = REPO_ROOT / cfg["ragtruth_dir"]
    train, val, dev = [], [], []
    skipped: dict[str, dict[str, dict[str, int]]] = {}
    ragtruth_langs = []
    for lang in langs:
        print(f"{lang}:", flush=True)
        stats: dict[str, Counter] = {}
        ds = load_indicqa(verified_local_path(indicqa, lang, data_root), lang)
        assignment = split_dataset(ds)
        for split, sink in ((Split.TRAIN, train), (Split.VAL, val)):
            pairs, st = indicqa_pairs(
                ds, assignment, split, seed, near_topic_share=cfg["near_topic_share"], **windows
            )
            sink += pairs
            stats[f"indicqa {split.value}"] = st
        rt_path = rt_dir / f"{lang}.jsonl"
        if rt_path.is_file():
            ragtruth_langs.append(lang)
            records = list(read_jsonl(rt_path))
            pairs, st = ragtruth_pairs(records, lang, Split.TRAIN, **windows)
            train += pairs
            stats["ragtruth train"] = st
            # two RAGTruth questions can share a passage: keep its val responses out
            shared = {
                p.text
                for r in records
                if r.split is Split.TRAIN
                for p in r.retrieved
                if p.text.strip()
            }
            pairs, st = ragtruth_pairs(records, lang, Split.VAL, exclude_passages=shared, **windows)
            val += pairs
            stats["ragtruth val"] = st
        rows = load_xnli(verified_local_path(xnli, f"train.{lang}", data_root))
        pairs, st = xnli_pairs(rows, lang, Split.TRAIN, cfg["xnli_train_per_label"], seed)
        train += pairs
        stats["indicxnli train"] = st
        del rows
        rows = load_xnli(verified_local_path(xnli, f"dev.{lang}", data_root))
        pairs, st = xnli_pairs(rows, lang, Split.VAL, None, seed)
        dev += pairs
        stats["indicxnli dev"] = st
        skipped[lang] = {k: dict(sorted(v.items())) for k, v in stats.items()}
        print(f"  train {len(train)}, val {len(val)}, xnli dev {len(dev)}", flush=True)
    check_groups(train, val)
    random.Random(f"{seed}-shuffle").shuffle(train)
    files = {}
    for name, pairs in (("train", train), ("val", val), ("xnli_dev", dev)):
        n, sha = write_pairs(pairs, out_dir / f"{name}.jsonl")
        files[name] = {"path": f"{cfg['out_dir']}/{name}.jsonl", "pairs": n, "sha256": sha}
    result = {
        "task": "T63 aligner data (D-053)",
        "config": {k: cfg[k] for k in sorted(cfg)},
        "langs": langs,
        "ragtruth_langs": ragtruth_langs,
        "sources": {
            "indicxnli": f"{xnli.repo}@{xnli.revision}",
            "indicqa": f"{indicqa.repo}@{indicqa.revision}",
        },
        "files": files,
        "train": counts(train),
        "val": counts(val),
        "xnli_dev": counts(dev),
        "build_stats": skipped,
    }
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["download", "build"])
    parser.add_argument("--langs", nargs="+", help="default: every language of the config")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    langs = args.langs or list(cfg["langs"])
    unknown = sorted(set(langs) - set(cfg["langs"]))
    if unknown:
        parser.error(f"languages not in {args.config}: {unknown}")
    repeated = sorted({lang for lang in langs if langs.count(lang) > 1})
    if repeated:
        parser.error(f"languages given more than once: {repeated}")
    if args.command == "download":
        download(langs, args.data_root)
    else:
        result = build(cfg, langs, args.data_root, REPO_ROOT / cfg["out_dir"], args.summary)
        for name, f in result["files"].items():
            print(f"{name}: {f['pairs']} pairs -> {f['path']}")
        print(f"summary -> {args.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
