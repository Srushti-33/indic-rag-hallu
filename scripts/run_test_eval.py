"""The one test run of every system (PLAN T71, DECISIONS D-078).

    # 1. after the last val run (T64), once: copy every decision into a file and commit it
    python scripts/run_test_eval.py freeze --gold-from entity
    # 2. on the GPU: the same code on val must give the val numbers again
    python scripts/run_test_eval.py run --lang hi --set typed --rehearse
    # 3. the test run, once per language and set
    python scripts/run_test_eval.py run --lang hi --set typed --final
    python scripts/run_test_eval.py run --lang hi --set gold --gold <labelled.jsonl> --final
    # 4. all languages together, and the input files of the objective 05 figures
    python scripts/run_test_eval.py pool --set typed

``run`` takes no threshold and no model option: everything comes from the committed
``results/m1/test_freeze.json``. It stops if a config, the dataset or the deciding code is not
what val used; changed code is accepted only with ``--rehearsal <run folder>``, a passed
rehearsal of the same language and set at the same commit.

**Once.** ``results/m1/test_ledger/<set>-<lang>.json`` (run id and hashes, no numbers) is made
before the first test answer is read, completed at the end, and committed. While it exists, a
second run is refused. A run that died without a result may be started again with ``--restart
"<reason>"``, which the ledger keeps. One that died after its result was saved is only entered in
the ledger by the next ``run --final``; nothing is scored again.

**Private.** Test numbers go to ``results/test/`` and ``results/runs/``, both gitignored, and are
not printed, until the release.

Sets: ``typed`` and ``entity`` are the synthetic sets of ``run_val_eval.py`` built from test
questions; ``gold`` is the human-labelled natural answers (Hindi, Marathi). Its file is checked
against the annotators' files, which must be in the same folder (D-079).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_gold  # noqa: E402
import run_val_eval as rve  # noqa: E402

from indichallu.data.schema import Record, Source, Split, read_jsonl, write_jsonl  # noqa: E402
from indichallu.detection.aggregate import Thresholds  # noqa: E402
from indichallu.eval import final  # noqa: E402
from indichallu.eval.fairness import by_language, summarize_languages  # noqa: E402
from indichallu.eval.refusals import answered  # noqa: E402
from indichallu.runs import git_info  # noqa: E402

ROOT = rve.REPO_ROOT
M1 = ROOT / "results" / "m1"
FREEZE = M1 / "test_freeze.json"
LEDGER = M1 / "test_ledger"  # one file per set and language, so two sessions never share one
OUT = ROOT / "results" / "test"  # gitignored
ANNOTATIONS = ROOT / "data" / "annotations"  # gitignored
GOLD_LANGS = ("hi", "mr")  # D-037, D-058
NLI_SYSTEMS = ("ours_c2", "ours_c2_guard", "ours", "b1_sentence_nli")
# ours_c3 has no runner yet: it comes with the trained aligner (T63) and its val run (T64)
RUNNABLE = {
    *NLI_SYSTEMS,
    "b2_lettucedetect",
    "b3_judge",
    "b4_max_token_entropy",
    "b4_ccp",
    "b5_translate_test",
}


class Refused(ValueError):
    """The run may not start, or its result may not be used."""


def dump(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    tmp = path.with_name(f".{path.name}.tmp")  # never half written, even if the session dies
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def load(path: Path) -> dict:
    if not path.is_file():
        raise Refused(f"no file {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def entry_path(which: str, lang: str) -> Path:
    return LEDGER / f"{which}-{lang}.json"


def reserve(args, run_id: str, freeze_sha256: str, dead: dict | None) -> None:
    """Claim the language and set before any test answer is scored. Every claim is a file that is
    created exclusively, so of two runs, or two restarts, begun together only one goes on.
    ``dead`` is the entry of the run without a result that ``--restart`` replaces."""
    path = entry_path(args.set, args.lang)
    path.parent.mkdir(parents=True, exist_ok=True)

    def create(target: Path, data: dict) -> None:
        try:
            with target.open("x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        except FileExistsError as e:
            raise Refused(f"{path.stem} was started by another run") from e

    new = {"state": "started", "run_id": run_id, "freeze_sha256": freeze_sha256, "earlier": []}
    if dead is None:
        create(path, new)
        return
    if (
        dead["state"] != "started" or load(path) != dead
    ):  # it finished, or was restarted, since the check
        raise Refused(f"{path.stem} changed since the check: look at it before a restart")
    attempt = {"run_id": dead["run_id"], "restarted_because": args.restart}
    create(
        path.with_name(f"{path.stem}.{dead['run_id']}.json"), {**attempt, "restarted_as": run_id}
    )
    dump(path, {**new, "earlier": [*dead["earlier"], attempt]})


def complete(which: str, lang: str) -> None:
    """Enter the saved result in the ledger; it must be the run that reserved it."""
    path, result = entry_path(which, lang), OUT / f"{which}_{lang}.json"
    entry, summary = load(path), load(result)
    if any(entry[k] != summary[k] for k in ("run_id", "freeze_sha256")):
        raise Refused(f"{result.name} is not the result of the run in the ledger")
    done = {
        "state": "finished",
        "git_commit": summary["git_commit"],
        "result_sha256": final.sha256_file(result),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    dump(path, {**entry, **done})
    print(f"test run done: {entry['run_id']}; commit {path.name}, keep results/test private")


# --- the systems -------------------------------------------------------------------------


def score_systems(
    run, frozen: dict, lang: str, records: list[Record], ds, split, nli=None, ner=None
):
    """Every frozen system's decided records, with the frozen thresholds, and how the
    baselines were run. Answers a system takes for a refusal carry no claims."""
    config = frozen["setup"]["detection_configs"]
    decisions = frozen["languages"][lang]["systems"]
    if unknown := sorted(set(decisions) - RUNNABLE):
        raise Refused(f"no runner for {unknown}")
    seed, context = (frozen["setup"][k] for k in ("seed", "context_passages"))
    refusals = rve.load_protocol("final").refusals
    det = config["detection"]
    out: dict[str, list[Record]] = {}
    info: dict[str, dict] = {}

    translator = None
    if "b5_translate_test" in decisions:  # first: a broken side environment fails at once
        translator = rve.b5_translator(run, config["b5"]["b5"], records, lang, seed)
    idf = None
    if "ours_c2_guard" in decisions:  # IDF from TRAIN passages only (D-038)
        idf = rve.IdfTable.from_texts(
            [x.text for x in ds.passages if split.of_passage(x.passage_id) is Split.TRAIN]
        )
    nli = nli or rve.load_nli(det)
    run.add_model("nli", det["nli"]["model_id"], revision=det["nli"]["revision"])
    if "entity" in det["typed"]["verifiers"]:
        ner = ner or rve.load_ner(det)
        if "ner" not in run.meta["models"]:  # recorded already if it built the entity set
            run.add_model("ner", det["ner"]["model_id"], revision=det["ner"]["revision"])
    c2 = rve.Detector.from_config(det, lang, nli=nli, refusals=refusals, ner=ner, overlap_idf=idf)
    scored = [c2.detect(r) for r in records]
    bare = [r if r.refusal else rve.strip_typed(r, Thresholds(**det["thresholds"])) for r in scored]
    plain = {k: v for k, v in det.items() if k != "typed"}
    b1 = rve.Detector.from_config(plain, lang, nli=nli, claim_fn=rve.b1_claims, refusals=refusals)
    by_name = {"ours_c2": scored, "ours_c2_guard": scored, "ours": bare}
    if "b1_sentence_nli" in decisions:
        by_name["b1_sentence_nli"] = [b1.detect(r) for r in records]
    for name in NLI_SYSTEMS:
        if name in decisions:
            th = Thresholds(**decisions[name]["thresholds"])
            out[name] = [rve.redecide(r, th) for r in by_name[name]]

    if "b2_lettucedetect" in decisions:
        out["b2_lettucedetect"] = rve.run_b2(run, config["b2"]["b2"], records)
    if "b5_translate_test" in decisions:
        decided, stats = rve.run_b5(run, config["b5"]["b5"], translator, records)
        out["b5_translate_test"], info["b5_translate_test"] = (
            decided,
            {"projection": stats.as_dict()},
        )
    b4 = [n for n in decisions if n.startswith("b4_")]
    nli_info = rve.nli_record(det, nli)
    if b4:
        claims, scoring = rve.score_b4(
            run, config["b4"]["b4"], [r for r in bare if not r.refusal], nli, nli_info, context
        )
        for name in b4:
            th, score = decisions[name]["threshold"], name.removeprefix("b4_")
            out[name] = [
                r if r.refusal else rve.b4_decide(r, claims[r.id], score, th) for r in bare
            ]
            info[name] = {"scoring": scoring}
    del nli, c2, b1  # free the GPU for the judge (D-060)
    if "b3_judge" in decisions:
        out["b3_judge"], info["b3_judge"] = rve.run_b3(run, config["b3"]["b3"], records, context)
    return {name: out[name] for name in decisions}, info, scored, nli_info


def system_metrics(name: str, decided: Sequence[Record]) -> dict:
    m = rve.metrics(decided)
    return m if name in NLI_SYSTEMS else rve.untyped(m)


def scored_answers(which: str, decided: Sequence[Record]) -> list[Record]:
    """Gold: the same answers for every system (D-078). Synthetic: as on val (D-029)."""
    return final.gold_scored(decided) if which == "gold" else answered(decided)


# --- the records -------------------------------------------------------------------------


def synthetic(ds, split, which: Split, pilot: str, frozen: dict, ner=None):
    """The synthetic set of ``run_val_eval.py``, from the questions of split ``which``."""
    setup = frozen["setup"]
    cfg = rve.load_embedder_config(setup["embedder"])
    questions, hits, retrieval = rve.retrieve(ds, split, which, cfg, setup["k"])
    top = {q.qa_id: h[: setup["context_passages"]] for q, h in zip(questions, hits, strict=True)}
    kwargs = {}
    if pilot == "entity":
        kwargs = {
            "injector": rve.entity_injector(
                ner, rve.candidate_sentences(ds, split, top, splits=(which,))
            ),
            "nothing_to_inject": "nothing to inject (no name with a replacement)",
        }
    records, stats = rve.build_pilot(ds, split, top, splits=(which,), seed=setup["seed"], **kwargs)
    if any(r.split is not which for r in records):
        raise Refused(f"the {pilot} set holds records outside {which.value}")
    return records, dict(stats), retrieval


def gold_records(path: Path, lang: str) -> list[Record]:
    records = list(read_jsonl(path))
    bad = [
        r.id
        for r in records
        if r.lang != lang or r.split is not Split.TEST or r.source is not Source.NATURAL
    ]
    if not records or bad:
        raise Refused(f"{path.name}: needs natural {lang} test answers only, not {bad[:3]}")
    if len({r.id for r in records}) != len(records):
        raise Refused(f"{path.name}: an answer is in the file twice")
    if extra := [r.id for r in records if r.claims or r.refusal is not None]:
        raise Refused(f"{path.name}: {extra[:3]} already carry predictions")
    final.gold_scored(records)  # every answer has a label
    return records


# --- commands ----------------------------------------------------------------------------


def cmd_freeze(args) -> None:
    if list(LEDGER.glob("*.json")) or list(OUT.glob("*.json")):
        raise Refused("a test run was already started: the decisions cannot change now")
    pairs = [x.partition("=") for x in args.without]
    data = final.freeze(
        M1,
        args.langs or list(rve.LANGUAGES),
        GOLD_LANGS,
        args.gold_from,
        {name: why for name, _, why in pairs},
    )
    data["sets"]["gold"]["sample"] = {}
    for lang in GOLD_LANGS:  # which answers were drawn for the annotators: hashes, no content
        key = load(ANNOTATIONS / f"gold-{lang}-key.json")
        data["sets"]["gold"]["sample"][lang] = {
            "items": len(key["items"]),
            "items_sha256": key["items_sha256"],
        }
    dump(FREEZE, data)
    print(f"wrote {FREEZE}; commit it before the test run")


def check_start(args, freeze: dict, git: dict, trees: dict, now: dict) -> dict:
    """The frozen block of the set, or :class:`Refused`."""
    frozen = freeze["sets"][args.set]
    if diff := final.differences(frozen, args.lang, now):
        raise Refused(f"not the frozen setup: {', '.join(diff)}")
    if unknown := sorted(set(frozen["languages"][args.lang]["systems"]) - RUNNABLE):
        raise Refused(f"no runner for {unknown}")
    det, models = now["detection_configs"]["detection"], frozen["setup"]["models"]
    if "entity" in det["typed"]["verifiers"] and "ner" not in models:
        raise Refused("the config uses IndicNER, but the val run did not record it")
    if args.rehearse:
        return frozen
    if git["dirty"]:
        raise Refused("uncommitted changes")
    if outputs := {"results/m1/test_freeze.json"} & set(git["changed_outputs"]):
        raise Refused(f"not committed: {sorted(outputs)}")
    path, result = entry_path(args.set, args.lang), OUT / f"{args.set}_{args.lang}.json"
    if result.exists() or (path.exists() and load(path)["state"] == "finished"):
        raise Refused(f"{path.stem} already ran: the test split is used once")
    if path.exists() and not args.restart:
        raise Refused(
            f"{path.stem} was started before and has no result: make sure that run is not still "
            "going, then use --restart with the reason"
        )
    if changed := final.changed_trees(frozen, args.lang, trees):
        if not args.rehearsal:
            raise Refused(f"changed since val: {', '.join(changed)}; rehearse first (--rehearsal)")
        done = load(args.rehearsal / "summary.json")
        want = {
            "kind": "rehearsal",
            "passed": True,
            "set": args.set,
            "lang": args.lang,
            "git_commit": git["commit"],
            "dirty": False,
            "freeze_sha256": final.sha256_file(FREEZE),
        }
        if wrong := [k for k, v in want.items() if done.get(k) != v]:
            raise Refused(f"the rehearsal does not cover this run: {', '.join(wrong)}")
    return frozen


def rehearsal_check(frozen: dict, lang: str, decided: dict[str, list[Record]]) -> dict:
    """Each system's metrics on val against the stored val result it was frozen from."""
    entry = frozen["languages"][lang]
    path = M1 / entry["val_file"]
    if final.sha256_file(path) != entry["val_sha256"]:
        raise Refused(f"{path.name} changed since the freeze")
    stored = load(path)["detection_val"]
    text = (final.CONFIG_PATH.parent / "final.yaml").read_text(encoding="utf-8")
    limits = yaml.safe_load(text)["rehearsal"]
    out = {}
    for name, records in decided.items():
        block = stored[name].get("in_sample") or stored[name]["zero_shot"]
        now = system_metrics(name, answered(records))
        old = {k: block[k] for k in now}
        parts = {
            part: final.rate_check(
                now[part], old[part], limits["rate_tolerance"], limits["borderline"]
            )
            for part in now
        }
        same_n = now["response"]["pooled"]["n"] == old["response"]["pooled"]["n"]
        out[name] = {
            "passed": same_n and all(p["passed"] for p in parts.values()),
            "exact": final.largest_difference(now, old)[0] == 0,
            "parts": parts,
        }
    return out


def cmd_run(args) -> None:
    if (args.set == "gold") != (args.gold is not None) and not args.rehearse:
        raise Refused("--set gold needs --gold <labelled answers>, and only that set takes it")
    protocol = rve.load_protocol("final")
    which = Split.VAL if args.rehearse else Split.TEST
    protocol.check_split(which)
    freeze = load(FREEZE)
    if args.set not in freeze["sets"]:
        raise Refused(f"{args.set} is not in the freeze")
    setup = freeze["sets"][args.set]["setup"]
    dataset = rve.load_pinned_dataset()
    now = {
        "detection_configs": {
            k: rve.load_detection_config(n) for k, n in setup["config_names"].items()
        },
        "dataset_revision": dataset.revision,
        "refusals": protocol.refusals,
    }
    git, trees = git_info(ROOT), final.tree_hashes(ROOT)
    waiting = entry_path(args.set, args.lang)
    if args.final and waiting.exists() and (OUT / f"{args.set}_{args.lang}.json").exists():
        if load(waiting)["state"] == "started":  # died between the result and the ledger
            return complete(args.set, args.lang)
    frozen = check_start(args, freeze, git, trees, now)
    dead = load(waiting) if args.final and args.restart and waiting.exists() else None
    if args.set == "gold" and args.final:  # the drawn sample, before anything is scored
        want, records = frozen["sample"][args.lang], gold_records(args.gold, args.lang)
        if final.gold_fingerprint(records) != want["items_sha256"]:
            raise Refused(f"{args.gold.name} is not the drawn sample of {want['items']} answers")
        try:  # labels corrected after the file was built must not miss the only run
            build_gold.check_current(args.gold, args.lang)
        except (OSError, ValueError) as err:
            raise Refused(f"the gold labels are not up to date: {err}") from err
    config = {
        "seed": setup["seed"],
        "set": args.set,
        "lang": args.lang,
        "split": which.value,
        "freeze_sha256": final.sha256_file(FREEZE),
        "gold_sha256": final.sha256_file(args.gold) if args.gold else None,
        "restart": args.restart,  # also keeps the run id apart from the run that died
    }
    kind = "rehearsal" if args.rehearse else "final"
    with rve.start_run(config, name=f"t71-{kind}", require_clean=not args.rehearse) as run:
        run.meta["protocol"], run.meta["trees"] = protocol.record(), trees
        if args.final:
            reserve(args, run.id, config["freeze_sha256"], dead)
        ds = rve.load_indicqa(rve.verified_local_path(dataset, args.lang), args.lang)
        split = rve.split_dataset(ds)
        emb = rve.load_embedder_config(setup["embedder"])
        run.add_model("embedder", emb.model_id, revision=emb.revision, config=setup["embedder"])
        det = setup["detection_configs"]["detection"]
        stats, retrieval, ner = {}, None, None
        if args.rehearse or args.set != "gold":
            pilot = freeze["sets"][args.set]["val_set"]
            if pilot == "entity":
                ner = rve.load_ner(det)
                run.add_model("ner", det["ner"]["model_id"], revision=det["ner"]["revision"])
            records, stats, retrieval = synthetic(ds, split, which, pilot, frozen, ner)
        print(f"{args.set} ({which.value}): {len(records)} answers", flush=True)
        decided, info, scored, nli_info = score_systems(
            run, frozen, args.lang, records, ds, split, ner=ner
        )
        frozen_models = {k: v for k, v in setup["models"].items() if k in run.meta["models"]}
        if run.meta["models"] != frozen_models:
            raise Refused("a model or revision is not the frozen one")
        summary = {
            "kind": kind,
            "set": args.set,
            "lang": args.lang,
            "split": which.value,
            "source": "natural" if args.set == "gold" and not args.rehearse else "injected",
            "run_id": run.id,
            "git_commit": git["commit"],
            "dirty": git["dirty"],
            "freeze_sha256": config["freeze_sha256"],
            "gold_sha256": config["gold_sha256"],
            "protocol": protocol.record(),
            "embedder": setup["embedder"],
            "nli": nli_info,
            "models": run.meta["models"],
            "records": len(records),
            "set_stats": stats,
        }
        for name, rs in decided.items():
            write_jsonl(rs, run.path(f"{name}.{which.value}.jsonl"))
        if args.rehearse:
            checks = rehearsal_check(frozen, args.lang, decided)
            summary |= {"passed": all(c["passed"] for c in checks.values()), "systems": checks}
            dump(run.path("summary.json"), summary)
            for name, c in checks.items():
                print(f"{name}: {'same' if c['exact'] else c}", flush=True)
            if not summary["passed"]:
                raise Refused("the rehearsal does not give the val numbers: do not run the test")
            print(f"rehearsal passed: {run.id}")
            return
        systems = {}
        for name, rs in decided.items():
            answers = scored_answers(args.set, rs)
            systems[name] = {
                **frozen["languages"][args.lang]["systems"][name],
                **system_metrics(name, answers),
                "intervals": final.intervals(answers, setup["seed"]),
                **info.get(name, {}),
            }
        base = final.gold_scored(records) if args.set == "gold" else records
        summary |= {
            "label": f"test — {'human-labelled natural' if args.set == 'gold' else 'synthetic'} "
            f"{rve.LANGUAGES[args.lang].name} answers ({args.set} set), D-078",
            "retrieval": retrieval,
            "flag_everything": by_language(base, rve.flag_everything),
            "refusals": (
                final.refusal_agreement(scored)
                if args.set == "gold"
                else rve.refusal_summary(scored, protocol.refusals)
            ),
            "systems": systems,
            "left_out": freeze["without"],
        }
        dump(run.path("summary.json"), summary)
        if load(waiting)["run_id"] != run.id:  # taken for dead, but it was still going
            raise Refused(f"{waiting.stem} was restarted by another run: this result is not used")
        dump(OUT / f"{args.set}_{args.lang}.json", summary)
        complete(args.set, args.lang)


def finished(which: str) -> dict[str, dict]:
    """Every frozen language's result of a set, if each is the one in the ledger."""
    freeze, found = load(FREEZE), {}
    for lang in freeze["sets"][which]["languages"]:
        path = OUT / f"{which}_{lang}.json"
        summary = load(path)
        entry = load(entry_path(which, lang))
        if entry.get("result_sha256") != final.sha256_file(path):
            raise Refused(f"{path.name} is not the result in the ledger")
        if summary["freeze_sha256"] != final.sha256_file(FREEZE):
            raise Refused(f"{path.name} was made with another freeze")
        found[lang] = summary
    return found


def stored_records(runs: Path, which: str, name: str, summary: dict) -> list[Record]:
    """A system's scored answers, if they still give its stored metrics."""
    rs = scored_answers(which, list(read_jsonl(runs / summary["run_id"] / f"{name}.test.jsonl")))
    again, stored = system_metrics(name, rs), summary["systems"][name]
    if final.largest_difference(again, {k: stored[k] for k in again})[0] > 1e-9:
        raise Refused(f"{name}, {summary['lang']}: the records do not give the stored metrics")
    return rs


def cmd_pool(args) -> None:
    found = finished(args.set)
    langs = list(found)
    seed = load(FREEZE)["sets"][args.set]["setup"]["seed"]
    systems = {}
    for name in found[langs[0]]["systems"]:
        everything = []
        for summary in found.values():
            everything += stored_records(args.runs, args.set, name, summary)
        systems[name] = {
            **system_metrics(name, everything),
            "intervals": {
                "per_language": {x: s["systems"][name]["intervals"] for x, s in found.items()},
                "pooled": final.intervals(everything, seed),
            },
        }
    first = found[langs[0]]
    common = {
        "split": "test",
        "source": first["source"],
        "embedder": first["embedder"],
        "run_id": [s["run_id"] for s in found.values()],
        "git_commit": sorted({s["git_commit"] for s in found.values()}),
        "dirty": False,
        "freeze_sha256": first["freeze_sha256"],
        "languages": langs,
    }
    label = f"test — {args.set} set, {len(langs)} languages, D-078"
    dump(OUT / f"{args.set}_pooled.json", {"label": label, **common, "systems": systems})
    detector = OUT / "objective05"  # the inputs of analysis/retrieval_vs_halluc.py (D-075)
    for name, res in systems.items():
        rows = {}
        for lang, m in res["response"]["per_language"].items():
            ci = res["intervals"]["per_language"][lang]
            rows[lang] = {
                **{k: m[k] for k in ("n", "auroc", "balanced_accuracy")},
                "ci": {k: ci[k] and ci[k]["ci"] for k in ("auroc", "balanced_accuracy")},
            }
        block = {"ci": {"level": 0.95, "groups": "question"}, "system": name, "per_language": rows}
        dump(detector / f"detector_{args.set}_{name}.json", {"label": label, **common, **block})
    if first["retrieval"]:
        per_language = {x: s["retrieval"]["per_language"][x] for x, s in found.items()}
        embedders = {
            first["embedder"]: {
                k: v
                for k, v in summarize_languages(per_language, {}).items()
                if k != "pooled"  # needs every query; not used by the figures
            }
        }
        dump(
            detector / f"retrieval_{args.set}.json",
            {"label": label, **common, "embedders": embedders},
        )
    print(f"wrote {args.set}_pooled.json and the objective 05 inputs to {OUT}; keep them private")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze", help="copy every decision from the val results")
    f.add_argument("--gold-from", required=True, choices=("typed", "entity"))
    f.add_argument("--langs", nargs="+", choices=list(rve.LANGUAGES))
    f.add_argument("--without", nargs="+", default=[], metavar="SYSTEM=REASON")
    r = sub.add_parser("run", help="one language and set")
    r.add_argument("--lang", required=True, choices=list(rve.LANGUAGES))
    r.add_argument("--set", required=True, choices=final.SETS)
    r.add_argument("--gold", type=Path, help="the adjudicated gold answers (private)")
    r.add_argument("--rehearsal", type=Path, help="folder of the passed rehearsal")
    r.add_argument("--restart", metavar="REASON", help="after a run that died without a result")
    how = r.add_mutually_exclusive_group(required=True)
    how.add_argument("--rehearse", action="store_true", help="on val: must repeat the val numbers")
    how.add_argument("--final", action="store_true", help="on test, once")
    o = sub.add_parser("pool", help="all languages of a set together")
    o.add_argument("--set", required=True, choices=final.SETS)
    o.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    args = p.parse_args(argv)
    try:
        {"freeze": cmd_freeze, "run": cmd_run, "pool": cmd_pool}[args.command](args)
    except (ValueError, PermissionError) as err:
        print(f"run_test_eval: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
