"""Fine-tune and select the C3 aligner (PLAN T63, DECISIONS D-053). GPU.

    python scripts/train_aligner.py train --candidates muril-base [--time-steps 200]
    python scripts/train_aligner.py train --candidates all
    python scripts/train_aligner.py reference        # the off-the-shelf aligner, untrained
    python scripts/train_aligner.py select --runs results/runs/<id> [...]
    python scripts/train_aligner.py train --candidates <selected> --c5-arm source-only
    python scripts/train_aligner.py train --candidates <selected> --c5-arm size-matched
    python scripts/train_aligner.py c5-summary --runs results/runs/<id> results/runs/<id>

The pairs come from ``scripts/build_aligner_data.py``; ``--data-dir`` points at them (on
Kaggle, the private dataset they were uploaded to). Each file's SHA-256 must match
``results/m1/aligner_data.json`` before anything is read.

``train`` makes one run folder per candidate (``results/runs/<run_id>/``): the training log,
``metrics.json`` (val and IndicXNLI dev scores per language, source and kind, and the
selection metric) and the probabilities of every val and dev pair. The checkpoint goes to
``--checkpoint-root/<run_id>/``, outside the run folder, so the results zip stays small and
the weights stay private until release (CC BY-NC 4.0, D-053). A run stops on the first
failure; finished candidates keep their folders.

``--time-steps N`` trains N optimizer steps only, saves nothing and scores nothing: it
measures seconds per step, to plan the Kaggle sessions (D-053).

``select`` applies D-053's rule to finished candidate runs (and shows a ``reference`` run
next to them) and writes ``results/m1/aligner_selection.json``.

C5 (PLAN T73, DECISIONS D-056): ``train --c5-arm`` trains the selected candidate, with the
same recipe, on the pairs of one language (``source-only``) or on a sample of every
language's pairs of the same size and make-up (``size-matched``). ``c5-summary`` compares
the two arms per language, with a paired bootstrap interval, and writes
``results/m1/c5_transfer.json``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from indichallu.data.download import REPO_ROOT
from indichallu.data.synth.aligner_pairs import LABELS, read_pairs
from indichallu.detection.align import HFNLIModel, resolve_device
from indichallu.detection.aligner_train import (
    C5_ARMS,
    Candidate,
    Recipe,
    breakdown,
    c5_train_indices,
    check_candidate,
    encode_pairs,
    head_label_ids,
    normalise_pairs,
    paired_gap,
    select,
    selection_score,
    train,
)
from indichallu.languages import load_languages
from indichallu.runs import DEFAULT_RESULTS_ROOT, start_run

CONFIG = REPO_ROOT / "configs" / "aligner" / "train.yaml"
DETECTION = REPO_ROOT / "configs" / "detection" / "m1.yaml"
SELECTION = REPO_ROOT / "results" / "m1" / "aligner_selection.json"
C5_OUT = REPO_ROOT / "results" / "m1" / "c5_transfer.json"
# C5 views (file, source); the first is the primary one (D-056), as D-053's selection metric
C5_VIEWS = (("val", "ragtruth"), ("val", "indicqa"), ("xnli_dev", "indicxnli"))
DATA_FILES = ("train", "val", "xnli_dev")
# run settings every candidate and the reference must share (D-053: one recipe for all)
SHARED = ("seed", "recipe", "normalize", "eval_batch_size", "data", "ragtruth_langs")
EVAL_FILES = ("val", "xnli_dev")


def load_config(path: Path = CONFIG) -> tuple[dict, Recipe, list[Candidate]]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    recipe = Recipe(**cfg["recipe"])
    candidates = [Candidate(**c) for c in cfg["candidates"]]
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: a candidate name is used twice: {names}")
    for c in candidates:
        check_candidate(c, recipe)
    return cfg, recipe, candidates


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified_files(summary_path: Path, data_dir: Path) -> tuple[dict, dict[str, Path]]:
    """The build summary and the path of each pair file, after checking its SHA-256."""
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    paths = {}
    for name in DATA_FILES:
        expected = summary["files"][name]
        path = Path(data_dir) / Path(expected["path"]).name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing (build it, or upload it to Kaggle)")
        if sha256_file(path) != expected["sha256"]:
            raise ValueError(
                f"{path}: SHA-256 differs from {summary_path}; the file is not the committed "
                "build (rebuild it, or commit the new summary)"
            )
        paths[name] = path
    return summary, paths


def run_config(
    cfg: dict, summary: dict, mode: str, candidate: Candidate | None, c5: dict | None = None
) -> dict:
    out = {
        "seed": cfg["seed"],
        "task": "T63 C3 aligner (D-053)",
        "mode": mode,
        "candidate": asdict(candidate) if candidate else None,
        "recipe": cfg["recipe"],
        "normalize": cfg["normalize"],
        "eval_batch_size": cfg["eval_batch_size"],
        "data": {n: {k: summary["files"][n][k] for k in ("pairs", "sha256")} for n in DATA_FILES},
        "ragtruth_langs": summary["ragtruth_langs"],
    }
    if c5 is not None:
        out["c5"] = c5
    return out


def prepare(paths: dict[str, Path], names, ascii_digits: bool) -> dict:
    """Pairs and their normalised (premise, hypothesis), per file."""
    out = {}
    for name in names:
        t0 = time.monotonic()
        pairs = list(read_pairs(paths[name]))
        out[name] = (pairs, normalise_pairs(pairs, ascii_digits))
        print(f"{name}: {len(pairs)} pairs normalised in {time.monotonic() - t0:.0f}s", flush=True)
    return out


def load_model(candidate: Candidate, seed: int):
    """Tokenizer, model, the output index of each of LABELS, and whether the head is new.
    A checkpoint with an NLI head keeps it (labels matched by name); any other backbone
    gets a new 3-way head, initialised under ``seed``."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    rev = candidate.revision
    tok = AutoTokenizer.from_pretrained(candidate.model_id, revision=rev)
    conf = AutoConfig.from_pretrained(candidate.model_id, revision=rev)
    ids = head_label_ids(conf.id2label, conf.num_labels)
    archs = conf.architectures or []
    if ids is None and any(a.endswith("ForSequenceClassification") for a in archs):
        raise ValueError(f"{candidate.model_id}: classifier labels {conf.id2label} are not NLI")
    torch.manual_seed(seed)
    if ids is None:
        model = AutoModelForSequenceClassification.from_pretrained(
            candidate.model_id,
            revision=rev,
            num_labels=len(LABELS),
            id2label=dict(enumerate(LABELS)),
            label2id={lab: i for i, lab in enumerate(LABELS)},
            dtype=torch.float32,
        )
        return tok, model, list(range(len(LABELS))), "new"
    model = AutoModelForSequenceClassification.from_pretrained(
        candidate.model_id, revision=rev, dtype=torch.float32
    )
    return tok, model, ids, "kept"


def evaluate(model_id: str, revision: str | None, cfg: dict, prepared: dict, device, run) -> dict:
    """Scores of ``model_id`` loaded as the detector loads it, on val and IndicXNLI dev, and
    each pair's probabilities in ``<file>_scores.jsonl`` of the run folder."""
    nli = HFNLIModel(
        model_id,
        revision,
        max_length=cfg["recipe"]["max_length"],
        batch_size=cfg["eval_batch_size"],
        device=device,
    )
    out: dict = {"eval_dtype": nli.dtype, "eval_device": nli.device}
    for name in EVAL_FILES:
        pairs, normed = prepared[name]
        t0 = time.monotonic()
        probs = np.asarray(nli.predict(normed), dtype=float)
        out[f"{name}_seconds"] = round(time.monotonic() - t0, 1)
        with run.path(f"{name}_scores.jsonl").open("w", encoding="utf-8") as f:
            for p, row in zip(pairs, probs, strict=True):
                keep = {k: getattr(p, k) for k in ("lang", "source", "kind", "label", "group")}
                f.write(json.dumps({**keep, "probs": [round(float(x), 6) for x in row]}) + "\n")
        out[name] = breakdown(pairs, probs)
    del nli
    _free()
    return out


def _free() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover
        pass


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def c5_subset(cfg: dict, pairs, arm: str) -> tuple[list[int], dict]:
    """The train indices of a C5 arm and what the run config records about them."""
    source_lang = cfg["c5"]["source_lang"]
    idx = c5_train_indices(pairs, arm, source_lang, cfg["seed"])
    langs = Counter(pairs[i].lang for i in idx)
    return idx, {
        "arm": arm,
        "source_lang": source_lang,
        "train_pairs": len(idx),
        "train_langs": dict(sorted(langs.items())),
    }


def check_selected(candidate: Candidate, summary: dict, path: Path) -> None:
    """C5 retrains the candidate D-053 selected, on the pair files it was selected with."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} is missing: C5 runs after the T63 selection (D-056)")
    sel = json.loads(Path(path).read_text(encoding="utf-8"))
    if "data" not in sel or "selected" not in sel:
        raise ValueError(f"{path} is not a T63 selection (no selected candidate or pair files)")
    if sel["selected"] != candidate.name:
        raise ValueError(
            f"C5 trains the selected candidate {sel['selected']!r}, not {candidate.name!r}"
        )
    files = {n: {k: summary["files"][n][k] for k in ("pairs", "sha256")} for n in DATA_FILES}
    if sel["data"] != files:
        raise ValueError(f"{path} was made with other pair files than the committed build")


def train_candidate(candidate, cfg, recipe, summary, prepared, args) -> Path:
    import torch

    timing = args.time_steps is not None
    pairs, normed = prepared["train"]
    c5 = None
    if args.c5_arm:
        idx, c5 = c5_subset(cfg, pairs, args.c5_arm)
        pairs, normed = [pairs[i] for i in idx], [normed[i] for i in idx]
        name, mode = f"t73-c5-{args.c5_arm}-{candidate.name}", "c5"
    else:
        name = f"t63-aligner-{candidate.name}" + ("-timing" if timing else "")
        mode = "timing" if timing else "train"
    with start_run(
        run_config(cfg, summary, mode, candidate, c5),
        name=name,
        results_root=args.results_root,
        require_clean=args.require_clean,
    ) as run:
        run.add_model(
            "backbone", candidate.model_id, revision=candidate.revision, licence=candidate.licence
        )
        tok, model, ids, head = load_model(candidate, cfg["seed"])
        feats, enc_stats = encode_pairs(tok, normed, recipe.max_length)
        labels = [ids[LABELS.index(p.label)] for p in pairs]
        device = resolve_device(args.device, torch.cuda.is_available())
        result = {
            "run_id": run.id,
            "mode": mode,
            "candidate": asdict(candidate),
            "head": head,
            "n_params": sum(p.numel() for p in model.parameters()),
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
            "data": run_config(cfg, summary, mode, candidate)["data"],
            "c5": c5,
            "encoding": enc_stats,
        }
        print(f"{candidate.name}: {result['n_params']:,} parameters, head {head}", flush=True)
        with run.path("train_log.jsonl").open("w", encoding="utf-8") as f:

            def log(row: dict) -> None:
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(
                    f"  step {row['step']}/{row['total_steps']} loss {row['loss']} "
                    f"lr {row['lr']:.2e} {row['elapsed_s']}s",
                    flush=True,
                )

            result["training"] = train(
                model,
                tok,
                feats,
                labels,
                candidate,
                recipe,
                seed=cfg["seed"],
                device=device,
                log=log,
                max_steps=args.time_steps,
            )
        if timing:
            if result["training"]["timing_includes_startup"]:
                print("note: too few steps to leave out CUDA start-up from the timing")
            _write(run.path("timing.json"), result)
            est = result["training"]["estimated_total_seconds"] / 3600
            print(f"{candidate.name}: about {est:.2f} h for the full training", flush=True)
            del model
            _free()
            return run.dir
        ckpt = Path(args.checkpoint_root) / run.id
        model.save_pretrained(ckpt)
        tok.save_pretrained(ckpt)
        del model
        _free()
        result["checkpoint"] = {
            "path": str(ckpt),
            "files": {p.name: sha256_file(p) for p in sorted(ckpt.iterdir()) if p.is_file()},
        }
        result.update(evaluate(str(ckpt), None, cfg, prepared, args.device, run))
        result["selection"] = selection_score(result["val"])
        _write(run.path("metrics.json"), result)
        print(f"{name}: selection metric {result['selection']['value']:.4f}", flush=True)
        return run.dir


def reference(cfg, summary, prepared, args) -> Path:
    """The off-the-shelf aligner of the detector, scored on the same pairs without training."""
    nli_cfg = yaml.safe_load(Path(args.detection_config).read_text(encoding="utf-8"))["nli"]
    with start_run(
        run_config(cfg, summary, "reference", None),
        name="t63-aligner-reference",
        results_root=args.results_root,
        require_clean=args.require_clean,
    ) as run:
        run.add_model("aligner", nli_cfg["model_id"], revision=nli_cfg["revision"])
        result = {
            "run_id": run.id,
            "mode": "reference",
            "model_id": nli_cfg["model_id"],
            "revision": nli_cfg["revision"],
            "data": run_config(cfg, summary, "reference", None)["data"],
        }
        result.update(
            evaluate(nli_cfg["model_id"], nli_cfg["revision"], cfg, prepared, args.device, run)
        )
        result["selection"] = selection_score(result["val"])
        _write(run.path("metrics.json"), result)
        print(f"reference: selection metric {result['selection']['value']:.4f}", flush=True)
        return run.dir


def select_runs(run_dirs: list[Path], out: Path) -> dict:
    """D-053's rule over finished candidate runs; a reference run is shown, never selected.
    Every run must share the recipe, normalisation, seed and pair files; only a candidate's
    own settings (model, learning rate, batch split) may differ. The commits are recorded."""
    candidates, ref, shared = [], None, set()
    for d in run_dirs:
        meta = json.loads((Path(d) / "meta.json").read_text(encoding="utf-8"))
        if meta["status"] != "completed":
            raise ValueError(f"{d}: run status {meta['status']!r}, not completed")
        run_cfg = yaml.safe_load((Path(d) / "config.yaml").read_text(encoding="utf-8"))
        mode = run_cfg["mode"]
        shared.add(json.dumps({k: run_cfg[k] for k in SHARED}, sort_keys=True))
        if mode not in ("train", "reference"):
            raise ValueError(f"{d}: a {mode} run cannot be selected")
        m = json.loads((Path(d) / "metrics.json").read_text(encoding="utf-8"))
        m["commit"] = meta["git"]["commit"]
        if mode == "train":
            candidates.append(m)
        elif ref is not None:
            raise ValueError("more than one reference run")
        else:
            ref = m
    if not candidates:
        raise ValueError("no completed candidate runs among --runs")
    if len(shared) != 1:
        raise ValueError(f"the runs differ in recipe, normalisation, seed or pair files ({SHARED})")
    commits = sorted({m["commit"] for m in candidates + ([ref] if ref else [])})
    rows = [
        {"name": m["candidate"]["name"], "n_params": m["n_params"], "selection": m["selection"]}
        for m in candidates
    ]
    result = {
        "task": "T63 C3 aligner selection (D-053)",
        "data": candidates[0]["data"],
        "commits": commits,
        "same_commit": len(commits) == 1,
    }
    result.update(select(rows))

    def brief(m: dict) -> dict:
        return {
            "run_id": m["run_id"],
            "commit": m["commit"],
            "selection": m["selection"],
            "val_pooled": m["val"]["pooled"],
            "xnli_dev_pooled": m["xnli_dev"]["pooled"],
        }

    result["candidates"] = {
        m["candidate"]["name"]: {
            **brief(m),
            "model_id": m["candidate"]["model_id"],
            "n_params": m["n_params"],
            "train_seconds": m["training"]["train_seconds"],
            "checkpoint_files": m["checkpoint"]["files"],
        }
        for m in candidates
    }
    result["reference"] = {**brief(ref), "model_id": ref["model_id"]} if ref else None
    out.parent.mkdir(parents=True, exist_ok=True)
    _write(out, result)
    return result


def _scores(run_dir: Path, file: str) -> list[dict]:
    path = Path(run_dir) / f"{file}_scores.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def c5_summary(run_dirs: list[Path], cfg: dict, out: Path, languages: Path | None = None) -> dict:
    """D-056: the size-matched arm minus the source-only arm, per language and view, with a
    paired bootstrap interval; and Kendall's tau-b between the gap and the resource level
    over the target languages, as a description (nine languages at most, with ties)."""
    from scipy.stats import kendalltau

    arms, shared, commits = {}, set(), set()
    for d in run_dirs:
        meta = json.loads((Path(d) / "meta.json").read_text(encoding="utf-8"))
        if meta["status"] != "completed":
            raise ValueError(f"{d}: run status {meta['status']!r}, not completed")
        run_cfg = yaml.safe_load((Path(d) / "config.yaml").read_text(encoding="utf-8"))
        if run_cfg["mode"] != "c5":
            raise ValueError(f"{d}: a {run_cfg['mode']} run is not a C5 arm")
        arm = run_cfg["c5"]["arm"]
        if arm in arms:
            raise ValueError(f"two {arm} runs")
        keep = {k: run_cfg[k] for k in (*SHARED, "candidate")}
        keep["source_lang"] = run_cfg["c5"]["source_lang"]
        shared.add(json.dumps(keep, sort_keys=True))
        arms[arm] = (Path(d), run_cfg)
        commits.add(meta["git"]["commit"])
    if set(arms) != set(C5_ARMS):
        raise ValueError(f"C5 needs one run of each arm {C5_ARMS}, got {sorted(arms)}")
    if len(shared) != 1:
        raise ValueError("the C5 arms differ in candidate, recipe, seed, pair files or language")
    (a_dir, a_cfg), (b_dir, b_cfg) = arms["source-only"], arms["size-matched"]
    if a_cfg["c5"]["train_pairs"] != b_cfg["c5"]["train_pairs"]:
        raise ValueError("the C5 arms trained on different numbers of pairs")
    source_lang = a_cfg["c5"]["source_lang"]
    boot = cfg["c5"]
    views: dict = {}
    for file, source in C5_VIEWS:
        a_rows, b_rows = _scores(a_dir, file), _scores(b_dir, file)
        key = ("lang", "source", "kind", "label", "group")
        if [[r[k] for k in key] for r in a_rows] != [[r[k] for k in key] for r in b_rows]:
            raise ValueError(f"the arms scored different {file} pairs")
        by_lang: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(a_rows):
            if r["source"] == source:
                by_lang[r["lang"]].append(i)
        views[f"{file}/{source}"] = {
            lang: paired_gap(
                np.array([a_rows[i]["label"] == LABELS[0] for i in idx]),
                np.array([a_rows[i]["probs"][0] for i in idx]),
                np.array([b_rows[i]["probs"][0] for i in idx]),
                [a_rows[i]["group"] for i in idx],
                n_boot=boot["bootstrap"],
                level=boot["ci_level"],
                seed=f"{cfg['seed']}-c5-{file}-{source}-{lang}",
            )
            for lang, idx in sorted(by_lang.items())
        }
    levels = {
        code: lang.resource_level
        for code, lang in (load_languages(languages) if languages else load_languages()).items()
    }
    primary_key = "/".join(C5_VIEWS[0])
    primary = views[primary_key]
    # the target languages: every language but the source with a gap and a resource level
    targets = [
        lang
        for lang, g in primary.items()
        if lang != source_lang and g["gap"] is not None and levels.get(lang) is not None
    ]
    tau = None
    if len(targets) >= 3:
        res = kendalltau([levels[t] for t in targets], [primary[t]["gap"] for t in targets])
        tau = None if np.isnan(res.statistic) else float(res.statistic)
    result = {
        "task": "T73 C5 cross-lingual transfer (D-056)",
        "candidate": a_cfg["candidate"]["name"],
        "source_lang": source_lang,
        "train_pairs": a_cfg["c5"]["train_pairs"],
        "train_langs": {arm: arms[arm][1]["c5"]["train_langs"] for arm in C5_ARMS},
        "runs": {arm: arms[arm][0].name for arm in C5_ARMS},
        "commits": sorted(commits),
        "same_commit": len(commits) == 1,
        "gap": "AUROC(P(entailment)), size-matched minus source-only",
        "primary": primary_key,
        "macro_gap_targets": (
            float(np.mean([primary[t]["gap"] for t in targets])) if targets else None
        ),
        "targets": targets,
        "resource_level": {t: levels[t] for t in targets},
        "kendall_tau_b_level_vs_gap": {"tau_b": tau, "n": len(targets), "descriptive": True},
        "views": views,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    _write(out, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["train", "reference", "select", "c5-summary"])
    parser.add_argument("--candidates", nargs="+", help="names from the config, or 'all'")
    parser.add_argument("--time-steps", type=int, help="train this many steps, for timing only")
    parser.add_argument("--runs", nargs="+", type=Path, help="run folders, for select")
    parser.add_argument("--c5-arm", choices=C5_ARMS, help="train: a C5 arm (D-056)")
    parser.add_argument("--selection", type=Path, default=SELECTION, help="T63's selection")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--detection-config", type=Path, default=DETECTION)
    parser.add_argument("--data-dir", type=Path, help="default: the build's out_dir")
    parser.add_argument("--checkpoint-root", type=Path, default=REPO_ROOT / "models" / "aligner")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--out", type=Path, help="select or c5-summary: output file")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--require-clean", action="store_true", help="refuse a dirty git tree")
    args = parser.parse_args(argv)
    cfg, recipe, candidates = load_config(args.config)

    if args.command in ("select", "c5-summary") and not args.runs:
        parser.error(f"{args.command} needs --runs")
    if args.command == "select":
        out = args.out or SELECTION
        result = select_runs(args.runs, out)
        for row in result["ranking"]:
            print(f"{row['name']}: {row['value']:.4f} ({row['n_params']:,} parameters)")
        print(f"selected: {result['selected']} -> {out}")
        return 0
    if args.command == "c5-summary":
        out = args.out or C5_OUT
        result = c5_summary(args.runs, cfg, out)
        for lang, g in result["views"][result["primary"]].items():
            ci = "no interval" if g["ci"] is None else f"[{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]"
            gap = "n/a" if g["gap"] is None else f"{g['gap']:+.3f}"
            print(f"{lang}: gap {gap} {ci} (n={g['n']})")
        print(f"-> {out}")
        return 0
    if args.c5_arm and args.command != "train":
        parser.error("--c5-arm is for train")

    by_name = {c.name: c for c in candidates}
    chosen: list[Candidate] = []
    if args.command == "train":
        if not args.candidates:
            parser.error("train needs --candidates")
        names = list(by_name) if args.candidates == ["all"] else args.candidates
        unknown = [n for n in names if n not in by_name]
        if unknown or len(set(names)) != len(names):
            parser.error(f"unknown or repeated candidates {names}; known: {list(by_name)}")
        if args.time_steps is not None and args.time_steps < 1:
            parser.error("--time-steps must be positive")
        if args.c5_arm and (len(names) != 1 or args.time_steps is not None):
            parser.error("--c5-arm trains one candidate (the selected one), without --time-steps")
        chosen = [by_name[n] for n in names]

    summary_path = REPO_ROOT / cfg["data_summary"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    data_dir = args.data_dir or REPO_ROOT / Path(summary["files"]["train"]["path"]).parent
    summary, paths = verified_files(summary_path, data_dir)
    if args.c5_arm:
        check_selected(chosen[0], summary, args.selection)
    if args.command == "reference":
        names = EVAL_FILES
    elif args.time_steps is not None:
        names = ("train",)  # a timing run scores nothing
    else:
        names = DATA_FILES
    prepared = prepare(paths, names, cfg["normalize"]["ascii_digits"])

    if args.command == "reference":
        print(f"-> {reference(cfg, summary, prepared, args)}")
        return 0
    for candidate in chosen:
        print(f"-> {train_candidate(candidate, cfg, recipe, summary, prepared, args)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
