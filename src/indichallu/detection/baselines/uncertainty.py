"""Baseline B4: white-box uncertainty from the generator's own token distribution (PLAN T59,
CLAUDE.md §4.2, DECISIONS D-031).

Two claim-level scores from LM-Polygraph (Fadeeva et al., 2024, arXiv 2403.04696; Vashurin
et al., TACL 2025), re-implemented from its source at commit ``1b24f22`` (MIT) instead of
installing the package, whose ~35 dependencies (spacy, fschat, flask, openai, ...) do not fit
the pinned environment:

* **max token entropy** (``MaxTokenEntropyClaim``): the largest entropy of the generator's
  next-token distribution over the claim's tokens. Divided by the log of the number of
  logits, its maximum, so it lies in [0, 1] (the ranking, hence AUROC, is unchanged);
* **CCP** (``ClaimConditionedProbabilityClaim``, ``nli_context="fact_pref"``): for every
  claim token, the generator's top alternatives are put in its place after the claim prefix
  and compared with the original by NLI in both directions (``_combine_nli``); the token's
  CCP is P(entailing alternatives, the original included) / P(entailing + contradicting
  ones), and the claim's uncertainty is ``1 - prod(token CCP)``.

Differences from LM-Polygraph, all forced by the setting (D-031):

* the answer is **teacher-forced**: one forward pass over prompt + answer gives the
  distribution at every answer token, so B4 also scores answers the generator did not write
  (the injected val pilot). For the generator's own greedy answers (T56) this is exactly the
  generation's distribution; the original token is then always alternative 0;
* the NLI model is the detector's multilingual one, not the English ``deberta-large-mnli``;
* LM-Polygraph skips English stop-words (their CCP is 1). There is no Indic list and the
  project does not use one (D-038), so a token is skipped only when it has no letter or
  digit (whitespace, punctuation) or is part of a character split over several byte-level
  tokens; such tokens and alternatives cannot be compared as text.

A decision is made by one threshold per score, tuned on val under the protocol's objective
with the same grouped folds as every other system (D-032). Predictions are records whose
claims are the flagged claims (UNSUPPORTED, untyped, no evidence attribution, as for B2) and
whose ``response_score`` is the highest claim score.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from indichallu.data.schema import Record, Split
from indichallu.eval.detection import response_level_metrics
from indichallu.eval.fairness import by_language
from indichallu.eval.spans import span_metrics

SCORES = ("max_token_entropy", "ccp")
REPLACEMENT = "\ufffd"  # what a byte-level token that is part of a character decodes to


@dataclass(frozen=True)
class TokenInfo:
    """One answer token under teacher forcing."""

    start: int  # character offsets into the answer
    end: int
    entropy: float  # of the next-token distribution here, divided by ln(number of logits)
    # (text, log-probability): [0] is the answer's own token, then the most likely others
    alternatives: tuple[tuple[str, float], ...]


def comparable(text: str) -> bool:
    """A token text CCP can compare: some letter or digit, and no broken character.

    >>> comparable(" किसान"), comparable("।"), comparable(" "), comparable("\\ufffd")
    (True, False, False, False)
    """
    return REPLACEMENT not in text and any(ch.isalnum() for ch in text)


def claim_tokens(tokens: Sequence[TokenInfo], start: int, end: int) -> list[int]:
    """Indices of the tokens that overlap the claim's character span."""
    return [i for i, t in enumerate(tokens) if t.start < end and t.end > start]


def combine_nli(forward: str, backward: str) -> str:
    """LM-Polygraph's ``_combine_nli``: one class from NLI(x, y) and NLI(y, x).

    >>> combine_nli("entail", "neutral"), combine_nli("entail", "contra")
    ('entail', 'neutral')
    """
    if forward == backward:
        return forward
    if {forward, backward} == {"entail", "contra"}:
        return "neutral"
    for x in ("entail", "contra"):
        if x in (forward, backward):
            return x
    return "neutral"


NLI_CLASSES = ("entail", "neutral", "contra")  # column order of NLIModel.predict


def token_ccp_log(alternatives: Sequence[tuple[str, float]], classes: Sequence[str]) -> float:
    """log CCP of one token: ``classes[j]`` is the combined NLI class of alternative ``j``
    against the original. ``alternatives[0]`` must be the original token (as
    :class:`TeacherForcer` builds them); it always counts as entailing, so ``classes[0]`` is
    ignored."""
    entail = [alternatives[0][1]]
    contra = []
    for (_, logprob), cls in zip(alternatives[1:], classes[1:], strict=True):
        if cls == "entail":
            entail.append(logprob)
        elif cls == "contra":
            contra.append(logprob)
    e = np.logaddexp.reduce(entail)
    return float(e - np.logaddexp.reduce(entail + contra))


@dataclass
class B4Stats:
    """Counts a run records about B4's scoring."""

    records: int = 0
    claims: int = 0
    tokens: int = 0
    skipped_tokens: int = 0  # not comparable: CCP 1 (D-031)
    empty_claims: int = 0  # a claim no token overlaps: both scores 0, never flagged
    nli_pairs: int = 0
    examples: list[dict] = field(default_factory=list)


def claim_scores(
    answer: str,
    claims: Sequence[tuple[int, int]],
    tokens: Sequence[TokenInfo],
    nli_predict: Callable[[Sequence[tuple[str, str]]], np.ndarray],
    stats: B4Stats | None = None,
) -> list[dict[str, float]]:
    """Both B4 scores for every claim ``(start, end)`` of ``answer``.

    The texts NLI compares start at the claim's first token, which may begin before the
    claim (a leading space): the original and every alternative then carry the same whole
    tokens. A claim that no token overlaps cannot be scored; it gets 0 for both scores and
    is counted in ``stats.empty_claims`` instead of stopping a run."""
    stats = stats if stats is not None else B4Stats()
    plans = []  # per claim: (token indices, [(token index, None | (original, texts))])
    pairs: list[tuple[str, str]] = []
    for start, end in claims:
        idx = claim_tokens(tokens, start, end)
        if not idx:
            stats.empty_claims += 1
            plans.append((idx, []))
            continue
        first = min(start, tokens[idx[0]].start)
        plan = []
        for i in idx:
            t = tokens[i]
            stats.tokens += 1
            own = answer[t.start : t.end]
            # A byte-level piece of a character: its answer slice is the whole character
            # (comparable), but the token itself decodes to U+FFFD; the second test skips it.
            if not comparable(own) or not comparable(t.alternatives[0][0]):
                stats.skipped_tokens += 1
                plan.append((i, None))
                continue
            prefix = answer[first : t.start]
            original = prefix + own
            texts = [prefix + alt for alt, _ in t.alternatives[1:]]
            plan.append((i, (original, texts)))
            for alt, text in zip(t.alternatives[1:], texts, strict=True):
                if comparable(alt[0]) and alt[0].strip() != own.strip():
                    pairs += [(original, text), (text, original)]
        plans.append((idx, plan))
    unique = list(dict.fromkeys(pairs))
    stats.nli_pairs += len(unique)
    probs = np.asarray(nli_predict(unique)) if unique else np.zeros((0, 3))
    label = {p: NLI_CLASSES[int(np.argmax(row))] for p, row in zip(unique, probs, strict=True)}

    out = []
    for idx, plan in plans:
        log_ccp = 0.0
        for i, texts in plan:
            if texts is None:
                continue  # CCP 1
            original, cands = texts
            t = tokens[i]
            own = answer[t.start : t.end]
            classes = ["entail"]
            for (alt, _), text in zip(t.alternatives[1:], cands, strict=True):
                if not comparable(alt):
                    classes.append("neutral")  # cannot be compared: left out of both sums
                elif alt.strip() == own.strip():
                    classes.append("entail")  # the same word, spaced differently
                else:
                    classes.append(combine_nli(label[original, text], label[text, original]))
            log_ccp += token_ccp_log(t.alternatives, classes)
        stats.claims += 1
        out.append(
            {
                "max_token_entropy": max((tokens[i].entropy for i in idx), default=0.0),
                "ccp": 1.0 - math.exp(log_ccp),
            }
        )
    stats.records += 1
    return out


def decide(record: Record, scored: Sequence[dict], score: str, threshold: float) -> Record:
    """``record`` with the claims whose ``score`` reaches ``threshold`` as UNSUPPORTED claims
    and the highest claim score as its response score. ``scored`` holds, for every claim of
    the detector's decomposition, ``{"start", "end", "text", <score names>}``."""
    claims = [
        {"text": c["text"], "start": c["start"], "end": c["end"], "verdict": "UNSUPPORTED"}
        for c in scored
        if c[score] >= threshold
    ]
    top = max((c[score] for c in scored), default=0.0)
    return Record.model_validate(
        {**record.model_dump(), "claims": claims, "response_score": min(max(top, 0.0), 1.0)}
    )


def candidate_thresholds(values: Sequence[float], n: int = 19) -> list[float]:
    """The threshold grid: ``n`` evenly spaced quantiles of the claim scores (the entropy
    scale differs from CCP's, so a fixed grid would not fit both).

    >>> candidate_thresholds([0.0, 1.0], n=3)
    [0.25, 0.5, 0.75]
    """
    if not values:
        raise ValueError("no claim scores to choose a threshold from")
    qs = np.quantile(np.asarray(values, dtype=float), np.linspace(0, 1, n + 2)[1:-1])
    return sorted({round(float(q), 6) for q in qs})


def _z(v: float | None) -> float:
    return v or 0.0  # undefined metrics rank lowest


def _rank(row: dict, objective: str) -> tuple[float, ...]:
    """As :func:`detection.tune._rank`, with the higher (more conservative) threshold last."""
    z = _z
    if objective == "span_f1":
        return (z(row["span_f1"]), z(row["response_f1"]), row["threshold"])
    return (
        z(row["macro_response_f1"]),
        z(row["response_f1"]),
        z(row["span_f1"]),
        row["threshold"],
    )


def tune_threshold(
    records: Sequence[Record],
    scored: dict[str, list[dict]],
    score: str,
    objective: str,
    grid: int = 19,
) -> tuple[float, list[dict]]:
    """The best threshold for ``score`` on val records among ``grid`` quantiles of their
    claim scores, and every grid point."""
    if objective not in ("span_f1", "macro_response_f1"):
        raise ValueError(f"unknown objective {objective!r}")
    bad = sorted({r.split.value for r in records if r.split is not Split.VAL})
    if bad:
        raise ValueError(f"thresholds are tuned on the val split only; got {bad}")
    values = [c[score] for r in records for c in scored[r.id]]
    table = []
    for th in candidate_thresholds(values, n=grid):
        decided = [decide(r, scored[r.id], score, th) for r in records]
        table.append(
            {
                "threshold": th,
                "span_f1": span_metrics(decided)["span_f1"],
                "response_f1": response_level_metrics(decided)["f1"],
                "macro_response_f1": by_language(decided, response_level_metrics)["macro"]["f1"],
            }
        )
    best = max(table, key=lambda r: _rank(r, objective))
    return best["threshold"], table


def cross_validated(
    records: Sequence[Record],
    scored: dict[str, list[dict]],
    score: str,
    objective: str,
    k: int,
    fold_of: Callable[[Record, int], int],
    grid: int = 19,
) -> tuple[list[Record], list[dict]]:
    """Each fold decided with the threshold tuned on the other folds (D-032)."""
    out: list[Record] = []
    folds = []
    for f in range(k):
        held = [r for r in records if fold_of(r, k) == f]
        rest = [r for r in records if fold_of(r, k) != f]
        if not held:
            continue
        if not rest:
            raise ValueError(f"fold {f} holds every record; use more folds or more data")
        th, _ = tune_threshold(rest, scored, score, objective, grid)
        out += [decide(r, scored[r.id], score, th) for r in held]
        folds.append({"fold": f, "n_held_out": len(held), "threshold": th})
    order = {r.id: i for i, r in enumerate(records)}
    return sorted(out, key=lambda r: order[r.id]), folds


class TeacherForcer:
    """Next-token distributions of a causal LM at every token of a given answer.

    ``backend`` is an :class:`~indichallu.generation.backends.HFTransformersBackend` (its
    tokenizer, model and chat template). The answer is tokenised on its own with offsets, so
    every token maps to answer characters; the chat prompt is tokenised as the backend does
    when it generates. ``k`` alternatives are kept per position, the answer's own token
    first (LM-Polygraph's ``n_alternatives`` is 10). A model's output layer can be wider
    than its tokenizer (padding rows); those ids are never offered as alternatives.
    """

    def __init__(self, backend, k: int = 10):
        if k < 2:
            raise ValueError("CCP needs at least one alternative besides the token itself")
        self.backend, self.k = backend, k

    def tokens(self, prompt: str, answer: str) -> list[TokenInfo]:
        import torch

        tok, model = self.backend.tokenizer, self.backend.model
        prefix = tok(self.backend.chat_text(prompt), add_special_tokens=False)["input_ids"]
        enc = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        if not ids:
            return []
        n = len(ids)
        input_ids = torch.tensor([list(prefix) + list(ids)], device=model.device)
        with torch.inference_mode():
            # positions len(prefix)-1 .. end-1 predict the answer tokens; only they are kept
            logits = model(input_ids=input_ids, logits_to_keep=n + 1).logits[0, :n].float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite logits: load the generator in another dtype")
        logp = torch.log_softmax(logits, dim=-1)
        entropy = -(logp.exp() * logp).sum(-1) / math.log(logp.shape[-1])
        own = torch.tensor(ids, device=logp.device)
        own_lp = logp.gather(1, own[:, None])[:, 0]
        masked = logp.scatter(1, own[:, None], float("-inf"))  # the original is alts[0]
        if masked.shape[-1] > len(tok):
            masked[:, len(tok) :] = float("-inf")  # padding rows: no token to decode
        top_lp, top_ids = masked.topk(self.k - 1, dim=-1)
        out = []
        for i in range(n):
            alts = [(tok.decode([ids[i]]), float(own_lp[i]))]
            alts += [
                (tok.decode([int(j)]), float(lp))
                for j, lp in zip(top_ids[i].tolist(), top_lp[i].tolist(), strict=True)
            ]
            s, e = offsets[i]
            out.append(TokenInfo(int(s), int(e), float(entropy[i]), tuple(alts)))
        return out
