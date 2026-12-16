"""Fine-tuning the claim-evidence aligner (contribution C3, PLAN T63, DECISIONS D-053).

Every candidate gets one recipe and the same pairs (:mod:`indichallu.data.synth.aligner_pairs`).
Pairs go through the aligner's normalisation (NFC, IndicNLP, ASCII digits) as at inference,
and only the premise is truncated to fit ``max_length``. Once trained, the checkpoint is
saved, reloaded with the detector's own :class:`~indichallu.detection.align.HFNLIModel` and
scored, so a val score is the score the detector would see.

Selection is fixed in D-053, before any training: the macro over languages of the AUROC of
P(entailment), entailment vs the rest, on the translated-RAGTruth val pairs. Ties at three
decimals go to the model with fewer parameters (:func:`select`).

C5 (PLAN T73, D-056) retrains the selected candidate on one language's pairs and on a
sample of every language's pairs of the same size and make-up (:func:`c5_train_indices`),
and compares the two per language with a paired bootstrap (:func:`paired_gap`).
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from indichallu.data.synth.aligner_pairs import LABELS, NLIPair
from indichallu.text.normalize import normalize

SELECTION_SOURCE = "ragtruth"  # D-053: selection reads the translated-RAGTruth val pairs only
TIE_DECIMALS = 3


@dataclass(frozen=True)
class Recipe:
    """The training recipe of D-053, the same for every candidate."""

    epochs: int = 2
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    effective_batch: int = 32
    max_length: int = 512
    fp16: bool = True
    max_grad_norm: float = 1.0
    length_group: int = 50  # batches are cut from length-sorted groups of this many batches
    log_every: int = 50  # optimizer steps between log lines
    # divergence guard, checked at each log line from this many optimizer steps on
    guard_from_steps: int = 500
    max_nonfinite_share: float = 0.01  # of micro-batch losses
    max_skipped_share: float = 0.05  # of optimizer steps skipped by the fp16 gradient scaler
    timing_skip_steps: int = 10  # first steps left out of seconds per step (CUDA start-up)

    def __post_init__(self) -> None:
        positive = ("epochs", "effective_batch", "length_group", "log_every", "guard_from_steps")
        bad = [f for f in positive if not isinstance(getattr(self, f), int) or getattr(self, f) < 1]
        if bad or self.max_length < 8 or self.max_grad_norm <= 0 or self.timing_skip_steps < 0:
            raise ValueError(f"bad recipe {self}: {bad or 'max_length, max_grad_norm or timing'}")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        for f in ("max_nonfinite_share", "max_skipped_share"):
            if not 0 <= getattr(self, f) < 1:
                raise ValueError(f"{f} must be in [0, 1), got {getattr(self, f)}")


@dataclass(frozen=True)
class Candidate:
    """A backbone to fine-tune. ``batch_size`` x ``grad_accum`` is the recipe's effective
    batch; the split between them only decides memory use on the GPU."""

    name: str
    model_id: str
    revision: str
    licence: str
    lr: float
    batch_size: int
    grad_accum: int

    def __post_init__(self) -> None:
        if not str(self.revision).strip():
            raise ValueError(f"{self.name}: a pinned revision is required")
        if self.lr <= 0 or self.batch_size < 1 or self.grad_accum < 1:
            raise ValueError(f"{self.name}: bad lr or batch settings")


def check_candidate(candidate: Candidate, recipe: Recipe) -> None:
    if candidate.batch_size * candidate.grad_accum != recipe.effective_batch:
        raise ValueError(
            f"{candidate.name}: batch_size {candidate.batch_size} x grad_accum "
            f"{candidate.grad_accum} != effective batch {recipe.effective_batch}"
        )


def head_label_ids(id2label: Mapping[Any, str], num_labels: int) -> list[int] | None:
    """The output index of each of :data:`LABELS` when the checkpoint already has a 3-way
    NLI head, matched by name as :class:`~indichallu.detection.align.HFNLIModel` does;
    ``None`` when it has none, so the backbone gets a new head.

    >>> head_label_ids({0: "contradiction", 1: "entailment", 2: "neutral"}, 3)
    [1, 2, 0]
    >>> head_label_ids({0: "LABEL_0", 1: "LABEL_1"}, 2) is None
    True
    """
    names = {int(i): str(n).lower() for i, n in id2label.items()}
    if num_labels != len(LABELS) or len(names) != len(LABELS):
        return None
    ids = [next((i for i, n in names.items() if n.startswith(lab[:5])), None) for lab in LABELS]
    if None in ids or len(set(ids)) != len(LABELS):
        return None
    return ids


def normalise_pairs(pairs: Sequence[NLIPair], ascii_digits: bool = True) -> list[tuple[str, str]]:
    """(premise, hypothesis) after the aligner's normalisation, in the pair's language.
    Repeated texts (an IndicQA window is used by several pairs) are normalised once."""
    cache: dict[tuple[str, str], str] = {}

    def norm(text: str, lang: str) -> str:
        key = (lang, text)
        if key not in cache:
            cache[key] = normalize(text, lang, ascii_digits=ascii_digits).text
        return cache[key]

    return [(norm(p.premise, p.lang), norm(p.hypothesis, p.lang)) for p in pairs]


def encode_pairs(
    tokenizer, pairs: Sequence[tuple[str, str]], max_length: int, chunk: int = 8192
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    """Token ids of every pair, unpadded. Only the premise is truncated; a hypothesis that
    alone fills ``max_length`` (never seen in the data so far) falls back to truncating
    both sides, and is counted."""
    specials = tokenizer.num_special_tokens_to_add(pair=True)
    feats: list[dict[str, list[int]] | None] = [None] * len(pairs)
    stats: Counter = Counter({"premise truncated": 0, "hypothesis truncated": 0})
    for start in range(0, len(pairs), chunk):
        part = list(range(start, min(start + chunk, len(pairs))))
        prem = tokenizer([pairs[i][0] for i in part], add_special_tokens=False)["input_ids"]
        hyp = tokenizer([pairs[i][1] for i in part], add_special_tokens=False)["input_ids"]
        fits, too_long = [], []
        for i, p, h in zip(part, prem, hyp, strict=True):
            if len(h) + specials >= max_length:
                too_long.append(i)
            else:
                fits.append(i)
                if len(p) + len(h) + specials > max_length:
                    stats["premise truncated"] += 1
        stats["hypothesis truncated"] += len(too_long)
        for idx, strategy in ((fits, "only_first"), (too_long, "longest_first")):
            if not idx:
                continue
            enc = tokenizer(
                [pairs[i][0] for i in idx],
                [pairs[i][1] for i in idx],
                truncation=strategy,
                max_length=max_length,
            )
            for k, i in enumerate(idx):
                feats[i] = {key: enc[key][k] for key in enc}
    stats["pairs"] = len(pairs)
    return feats, dict(stats)  # type: ignore[return-value]


def length_grouped_batches(
    lengths: Sequence[int], batch_size: int, seed: int, epoch: int, group: int = 50
) -> list[list[int]]:
    """Every index once, in batches of similar length (less padding): a seeded shuffle,
    cut into groups of ``group`` batches, each sorted by length and cut into batches, and
    the batches shuffled again. The same (seed, epoch) gives the same batches.

    >>> b = length_grouped_batches([5, 1, 9, 3, 7, 2], 2, seed=13, epoch=0, group=3)
    >>> sorted(i for batch in b for i in batch)
    [0, 1, 2, 3, 4, 5]
    >>> b == length_grouped_batches([5, 1, 9, 3, 7, 2], 2, seed=13, epoch=0, group=3)
    True
    """
    rng = random.Random(f"{seed}-epoch-{epoch}")
    order = list(range(len(lengths)))
    rng.shuffle(order)
    size = batch_size * group
    batches: list[list[int]] = []
    for s in range(0, len(order), size):
        part = sorted(order[s : s + size], key=lambda i: -lengths[i])
        batches += [part[k : k + batch_size] for k in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


def optimizer_steps(n: int, candidate: Candidate, recipe: Recipe) -> int:
    """Optimizer steps over the whole run: every epoch has the same number of batches."""
    per_epoch = len(
        length_grouped_batches([0] * n, candidate.batch_size, 0, 0, recipe.length_group)
    )
    return math.ceil(per_epoch / candidate.grad_accum) * recipe.epochs


def train(
    model,
    tokenizer,
    feats: Sequence[Mapping[str, list[int]]],
    labels: Sequence[int],
    candidate: Candidate,
    recipe: Recipe,
    *,
    seed: int,
    device: str,
    log: Callable[[dict], None],
    max_steps: int | None = None,
) -> dict:
    """Fine-tune ``model`` in place. ``labels`` are the model's own output indices.

    AdamW with weight decay except on biases and norms, linear decay after warm-up,
    gradient clipping, float16 autocast on CUDA. The loss of an optimizer step is the mean
    over its examples, however the micro-batches are sized. A step the fp16 gradient scaler
    skips (inf or NaN gradients) does not advance the schedule, as in the HF Trainer, and is
    counted; the run stops when too many losses are not finite or too many steps are
    skipped. ``max_steps`` stops early, for timing only: such a model is never saved or
    scored."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    lengths = [len(f["input_ids"]) for f in feats]
    total = optimizer_steps(len(feats), candidate, recipe)
    warmup = math.ceil(recipe.warmup_ratio * total)
    no_decay = ("bias", "norm")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {
            "params": [p for n, p in named if not any(k in n.lower() for k in no_decay)],
            "weight_decay": recipe.weight_decay,
        },
        {
            "params": [p for n, p in named if any(k in n.lower() for k in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    opt = torch.optim.AdamW(groups, lr=candidate.lr)
    sched = get_linear_schedule_with_warmup(opt, warmup, total)
    use_amp = recipe.fp16 and torch.device(device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    y = torch.tensor(list(labels), dtype=torch.long)
    model.to(device)
    model.train()

    step, micro, nonfinite, skipped = 0, 0, 0, 0
    window: list = []
    started = time.monotonic()
    step_times: list[float] = []
    for epoch in range(recipe.epochs):
        batches = length_grouped_batches(
            lengths, candidate.batch_size, seed, epoch, recipe.length_group
        )
        for b0 in range(0, len(batches), candidate.grad_accum):
            t0 = time.monotonic()
            accum = batches[b0 : b0 + candidate.grad_accum]
            n_examples = sum(len(b) for b in accum)
            for idx in accum:
                enc = tokenizer.pad([dict(feats[i]) for i in idx], return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(**enc).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), y[idx].to(device))
                scaler.scale(loss * (len(idx) / n_examples)).backward()
                window.append(loss.detach())
                micro += 1
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.max_grad_norm)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if use_amp and scaler.get_scale() < scale:  # the scaler skipped this update
                skipped += 1
            else:
                sched.step()
            step += 1
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize()
            step_times.append(time.monotonic() - t0)
            done = step == total or (max_steps is not None and step >= max_steps)
            if step % recipe.log_every == 0 or done:
                losses = torch.stack(window).float()
                finite = torch.isfinite(losses)
                nonfinite += int((~finite).sum())
                log(
                    {
                        "step": step,
                        "total_steps": total,
                        "epoch": epoch,
                        "loss": float(losses[finite].mean()) if finite.any() else None,
                        "nonfinite_losses": nonfinite,
                        "skipped_steps": skipped,
                        "grad_scale": scaler.get_scale() if use_amp else None,
                        "lr": sched.get_last_lr()[0],
                        "elapsed_s": round(time.monotonic() - started, 1),
                    }
                )
                window = []
                check_divergence(step, micro, nonfinite, skipped, recipe)
            if done and max_steps is not None:
                break
        if max_steps is not None and step >= max_steps:
            break
    counts = {"micro_batches": micro, "nonfinite_losses": nonfinite, "skipped_steps": skipped}
    return _train_stats(step, total, warmup, counts, started, step_times, recipe)


def check_divergence(step: int, micro: int, nonfinite: int, skipped: int, recipe: Recipe) -> None:
    """Stop a run whose losses or fp16 updates have gone bad, once ``guard_from_steps``
    optimizer steps are done (the fp16 scaler skips a few steps at the start by design).

    >>> check_divergence(499, 998, 998, 499, Recipe())  # too early to judge
    >>> check_divergence(500, 1000, 10, 25, Recipe())  # at the limits
    >>> check_divergence(500, 1000, 0, 26, Recipe())
    Traceback (most recent call last):
    RuntimeError: 26 of 500 optimizer steps were skipped by the fp16 gradient scaler
    """
    if step < recipe.guard_from_steps:
        return
    if nonfinite > recipe.max_nonfinite_share * micro:
        raise RuntimeError(f"{nonfinite} of {micro} losses were not finite: training diverged")
    if skipped > recipe.max_skipped_share * step:
        raise RuntimeError(
            f"{skipped} of {step} optimizer steps were skipped by the fp16 gradient scaler"
        )


def _train_stats(step, total, warmup, counts, started, step_times, recipe) -> dict:
    skip = recipe.timing_skip_steps
    steady = len(step_times) > skip
    times = step_times[skip:] if steady else step_times
    per_step = float(np.mean(times)) if times else 0.0
    return {
        "optimizer_steps": step,
        "total_steps": total,
        "warmup_steps": warmup,
        **counts,
        "timing_includes_startup": not steady,
        "train_seconds": round(time.monotonic() - started, 1),
        "seconds_per_step": round(per_step, 4),
        "estimated_total_seconds": round(per_step * total, 1),
    }


# --- scores ------------------------------------------------------------------------------


def _auroc(positive: np.ndarray, score: np.ndarray) -> float | None:
    """AUROC, or None when the group holds one class only."""
    from sklearn.metrics import roc_auc_score

    if positive.all() or not positive.any():
        return None
    return float(roc_auc_score(positive, score))


def scores(pairs: Sequence[NLIPair], probs: np.ndarray) -> dict:
    """AUROC of P(entailment) (entailment vs the rest) and of P(contradiction)
    (contradiction vs the rest), 3-way macro-F1 and accuracy of the argmax."""
    from sklearn.metrics import f1_score

    if len(pairs) != len(probs):
        raise ValueError(f"{len(pairs)} pairs but {len(probs)} rows of probabilities")
    y = np.array([LABELS.index(p.label) for p in pairs], dtype=int)
    pred = probs.argmax(axis=1) if len(probs) else np.zeros(0, dtype=int)
    return {
        "n": len(pairs),
        "labels": {lab: int((y == i).sum()) for i, lab in enumerate(LABELS)},
        "auroc_entail": _auroc(y == 0, probs[:, 0]) if len(y) else None,
        "auroc_contradict": _auroc(y == 2, probs[:, 2]) if len(y) else None,
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "accuracy": float((pred == y).mean()) if len(y) else None,
    }


def breakdown(pairs: Sequence[NLIPair], probs: np.ndarray) -> dict:
    """:func:`scores` pooled, per language, and per source (pooled, per language, per kind)."""
    probs = np.asarray(probs, dtype=float)

    def sub(idx: list[int]) -> dict:
        return scores([pairs[i] for i in idx], probs[idx])

    by_lang: dict[str, list[int]] = defaultdict(list)
    by_source: dict[str, dict[str, dict[str, list[int]]]] = defaultdict(
        lambda: {"lang": defaultdict(list), "kind": defaultdict(list), "all": defaultdict(list)}
    )
    for i, p in enumerate(pairs):
        by_lang[p.lang].append(i)
        by_source[p.source]["lang"][p.lang].append(i)
        by_source[p.source]["kind"][p.kind].append(i)
        by_source[p.source]["all"][""].append(i)
    return {
        "pooled": sub(list(range(len(pairs)))),
        "by_lang": {lang: sub(idx) for lang, idx in sorted(by_lang.items())},
        "by_source": {
            src: {
                "pooled": sub(d["all"][""]),
                "by_lang": {lang: sub(idx) for lang, idx in sorted(d["lang"].items())},
                "by_kind": {kind: sub(idx) for kind, idx in sorted(d["kind"].items())},
            }
            for src, d in sorted(by_source.items())
        },
    }


def selection_score(val: Mapping) -> dict:
    """D-053's selection metric from a val :func:`breakdown`: the macro over languages of
    the AUROC of P(entailment) on the translated-RAGTruth pairs. Every language with such
    pairs counts; the languages are recorded."""
    per_lang = val["by_source"].get(SELECTION_SOURCE, {}).get("by_lang", {})
    if not per_lang:
        raise ValueError(f"no {SELECTION_SOURCE} val pairs: the selection metric is undefined")
    values = {lang: s["auroc_entail"] for lang, s in per_lang.items()}
    missing = sorted(lang for lang, v in values.items() if v is None)
    if missing:
        raise ValueError(f"{SELECTION_SOURCE} val pairs of one label only in {missing}")
    return {
        "metric": f"macro over languages of AUROC(P(entailment)) on {SELECTION_SOURCE} val",
        "langs": sorted(values),
        "per_lang": dict(sorted(values.items())),
        "value": float(np.mean(list(values.values()))),
    }


def select(rows: Sequence[Mapping]) -> dict:
    """Rank candidates by D-053's rule. Each row has ``name``, ``n_params`` and a
    ``selection`` from :func:`selection_score`. Scores equal at three decimals go to the
    model with fewer parameters. All candidates must be scored on the same languages.

    >>> s = lambda v: {"value": v, "langs": ["hi"]}
    >>> select([{"name": "big", "n_params": 9, "selection": s(0.8114)},
    ...         {"name": "small", "n_params": 1, "selection": s(0.8106)}])["selected"]
    'small'
    """
    if not rows:
        raise ValueError("no candidates to select from")
    langs = {tuple(r["selection"]["langs"]) for r in rows}
    if len(langs) != 1:
        raise ValueError(f"candidates were scored on different languages: {sorted(langs)}")
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise ValueError(f"a candidate is listed twice: {names}")
    ranked = sorted(
        rows, key=lambda r: (-round(r["selection"]["value"], TIE_DECIMALS), r["n_params"])
    )
    return {
        "rule": (
            "highest macro AUROC(P(entailment)) on translated-RAGTruth val; equal at "
            f"{TIE_DECIMALS} decimals -> fewer parameters (D-053)"
        ),
        "langs": list(langs.pop()),
        "ranking": [
            {
                "name": r["name"],
                "value": r["selection"]["value"],
                "rounded": round(r["selection"]["value"], TIE_DECIMALS),
                "n_params": r["n_params"],
            }
            for r in ranked
        ],
        "selected": ranked[0]["name"],
        # unrounded, so a near-tie is visible next to the rounded rule
        "margin_over_runner_up": (
            ranked[0]["selection"]["value"] - ranked[1]["selection"]["value"]
            if len(ranked) > 1
            else None
        ),
    }


# --- C5: cross-lingual transfer (PLAN T73, DECISIONS D-056) -----------------------------

C5_ARMS = ("source-only", "size-matched")


def c5_train_indices(pairs: Sequence[NLIPair], arm: str, source_lang: str, seed: int) -> list[int]:
    """The train pairs one C5 arm trains on, as sorted indices into ``pairs``.

    ``source-only``: every pair of ``source_lang``. ``size-matched``: for each (source, kind,
    label), as many pairs as ``source-only`` has, drawn uniformly by a seeded sample from the
    pairs of every language. The two arms then have the same size and the same make-up, and
    differ only in which languages the pairs are in."""
    if arm not in C5_ARMS:
        raise ValueError(f"unknown C5 arm {arm!r}; known: {C5_ARMS}")
    own = [i for i, p in enumerate(pairs) if p.lang == source_lang]
    if not own:
        raise ValueError(f"no train pairs in {source_lang!r}")
    if arm == "source-only":
        return own
    need = Counter((pairs[i].source, pairs[i].kind, pairs[i].label) for i in own)
    pool: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, p in enumerate(pairs):
        if (key := (p.source, p.kind, p.label)) in need:
            pool[key].append(i)
    out: list[int] = []
    for key in sorted(need):
        rng = random.Random(f"{seed}-c5-{'/'.join(key)}")
        out.extend(rng.sample(pool[key], need[key]))
    return sorted(out)


def rank_auroc(positive: np.ndarray, score: np.ndarray) -> float | None:
    """AUROC from average ranks (Mann-Whitney U), as :func:`_auroc` but fast enough to
    bootstrap. None when one class is missing."""
    from scipy.stats import rankdata

    positive = np.asarray(positive, dtype=bool)
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def paired_gap(
    positive: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    groups: Sequence[str],
    n_boot: int,
    level: float,
    seed: str,
) -> dict:
    """AUROC(b) - AUROC(a) on the same pairs, with a percentile interval from a paired
    bootstrap that resamples whole groups (a passage, response or premise), since pairs of
    one group are not independent. A resample with one class only is dropped and counted;
    if more than 1% are dropped, or none is kept, no interval is given."""
    positive = np.asarray(positive, dtype=bool)
    a, b = np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float)
    if not (len(positive) == len(a) == len(b) == len(groups)):
        raise ValueError("labels, scores and groups differ in length")
    auc_a, auc_b = rank_auroc(positive, a), rank_auroc(positive, b)
    out: dict = {
        "n": len(positive),
        "groups": len(set(groups)),
        "a": auc_a,
        "b": auc_b,
        "gap": None if auc_a is None or auc_b is None else auc_b - auc_a,
        "ci": None,
        "ci_level": level,
        "n_boot": n_boot,
        "dropped": 0,
    }
    if out["gap"] is None:
        return out
    members: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    blocks = [np.array(v) for _, v in sorted(members.items())]
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16], 16))
    gaps = []
    for _ in range(n_boot):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        ga, gb = rank_auroc(positive[idx], a[idx]), rank_auroc(positive[idx], b[idx])
        if ga is None or gb is None:
            out["dropped"] += 1
            continue
        gaps.append(gb - ga)
    if gaps and out["dropped"] <= 0.01 * n_boot:  # n_boot=0 gives no interval
        tail = (1 - level) / 2 * 100
        lo, hi = np.percentile(gaps, [tail, 100 - tail])
        out["ci"] = [float(lo), float(hi)]
    return out
