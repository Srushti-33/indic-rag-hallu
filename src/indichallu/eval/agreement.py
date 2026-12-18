"""Inter-annotator agreement on the gold set (CLAUDE.md §3 row 12, PLAN T70, D-052).

Two annotators' labelled records of the same items (``annotate.core.labelled_records``)
are compared at two levels:

* **Response level:** Cohen's kappa over the response labels (faithful / hallucinated /
  refusal), and over hallucinated vs not, with the observed agreement.
* **Span level:** Krippendorff's alpha (nominal) over units of the answer: tokens
  (``indichallu.text.sentseg.tokens``; a token is hallucinated if any of its characters is
  in a span) and non-space characters. Three labelings: hallucinated or not; the span's
  type (``O`` outside spans, ``UNTYPED`` for a span without a type); and its relation
  (conflict / baseless). Next to alpha, the same span scores the detector gets
  (``eval/spans.py``), with annotator A as reference: character F1, token IoU and
  exact-span F1. Swapping A and B swaps precision and recall but leaves these three
  unchanged.

Alpha is computed for any number of coders with missing values (Krippendorff 2011,
"Computing Krippendorff's Alpha-Reliability"), so the same function serves a third
annotator or adjudication later. A value is ``None`` when it is undefined: no item in
common, or no variation at all (every unit has one label).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence
from itertools import permutations

from indichallu.data.schema import Record, ResponseLabel
from indichallu.eval.spans import _chars, _prf, _token_set
from indichallu.text.sentseg import tokens

OUTSIDE = "O"
UNTYPED = "UNTYPED"


# --- coefficients ----------------------------------------------------------------------


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    """Cohen's kappa of two coders' labels for the same units."""
    if len(a) != len(b):
        raise ValueError("both coders must label the same units")
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[c] * cb[c] for c in ca) / (n * n)
    if expected == 1:  # both coders used one and the same label throughout
        return None
    return (observed - expected) / (1 - expected)


def krippendorff_alpha_nominal(units: Sequence[Sequence[Hashable | None]]) -> float | None:
    """Krippendorff's alpha for nominal data. ``units[u]`` holds every coder's value for
    unit ``u``, ``None`` where a coder gave none; units with fewer than two values are
    not pairable and are skipped."""
    coincidence: Counter = Counter()
    for unit in units:
        values = [v for v in unit if v is not None]
        m = len(values)
        if m < 2:
            continue
        for c, k in permutations(values, 2):
            coincidence[c, k] += 1 / (m - 1)
    totals: Counter = Counter()
    for (c, _), w in coincidence.items():
        totals[c] += w
    n = sum(totals.values())
    if n == 0:
        return None
    disagree_observed = sum(w for (c, k), w in coincidence.items() if c != k)
    disagree_expected = sum(totals[c] * totals[k] for c in totals for k in totals if c != k)
    if disagree_expected == 0:  # one value only: no variation to agree on
        return None
    return 1 - (n - 1) * disagree_observed / disagree_expected


# --- pairing and units -----------------------------------------------------------------


def pair_records(a: Sequence[Record], b: Sequence[Record]) -> list[tuple[Record, Record]]:
    """Items both annotators labelled, in id order. The answers must be identical: offsets
    into different texts cannot be compared. A duplicate id on either side (a bad merge of
    save files) is refused, since it would count one item twice or drop one silently."""
    for side, records in (("A", a), ("B", b)):
        ids = [r.id for r in records]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"annotator {side} has duplicate item ids: {dupes[:5]}")
    by_id = {r.id: r for r in b if r.labels is not None}
    pairs = []
    for ra in sorted((r for r in a if r.labels is not None), key=lambda r: r.id):
        rb = by_id.get(ra.id)
        if rb is None:
            continue
        if ra.sample_id != rb.sample_id:
            raise ValueError(f"{ra.id}: the two annotators labelled different samples")
        if ra.answer != rb.answer:
            raise ValueError(f"{ra.id}: the two annotators labelled different answer texts")
        if tuple(p.text for p in ra.retrieved) != tuple(p.text for p in rb.retrieved):
            raise ValueError(f"{ra.id}: the two annotators labelled different passages")
        pairs.append((ra, rb))
    return pairs


def _char_labels(record: Record, how: str) -> list[str]:
    """One label per character of the answer: OUTSIDE, or the covering span's label. The
    schema (``Labels``, ``Record``) guarantees gold spans do not overlap and end inside
    the answer, so each character has at most one span."""
    out = [OUTSIDE] * len(record.answer)
    for s in record.labels.spans:
        if how == "binary":
            label = "H"
        elif how == "type":
            label = s.type.value if s.type else UNTYPED
        else:  # relation
            label = s.relation or UNTYPED
        out[s.start : s.end] = [label] * (s.end - s.start)
    return out


def span_units(
    pairs: Sequence[tuple[Record, Record]], unit: str = "token", how: str = "binary"
) -> list[list[str]]:
    """Alpha units for a list of record pairs: one [label_a, label_b] per token or per
    non-space character. A token takes the label of its first labelled character (spans
    are whole words, D-050, so a token is either inside one span or outside all)."""
    if unit not in ("token", "char") or how not in ("binary", "type", "relation"):
        raise ValueError(f"unknown unit {unit!r} or labeling {how!r}")
    units = []
    for ra, rb in pairs:
        la, lb = _char_labels(ra, how), _char_labels(rb, how)
        if unit == "char":
            units += [
                [x, y] for ch, x, y in zip(ra.answer, la, lb, strict=True) if not ch.isspace()
            ]
            continue
        for t in tokens(ra.answer):
            units.append([_first_inside(la, t.start, t.end), _first_inside(lb, t.start, t.end)])
    return units


def _first_inside(labels: list[str], start: int, end: int) -> str:
    return next((x for x in labels[start:end] if x != OUTSIDE), OUTSIDE)


# --- the report ------------------------------------------------------------------------


def span_overlap(pairs: Sequence[tuple[Record, Record]]) -> dict[str, float | int | None]:
    """Character F1, token IoU and exact-span F1 between the two annotators' spans."""
    tp = n_a = n_b = inter = union = exact = spans_a = spans_b = 0
    for ra, rb in pairs:
        sa = [(s.start, s.end) for s in ra.labels.spans]
        sb = [(s.start, s.end) for s in rb.labels.spans]
        ca, cb = _chars(sa), _chars(sb)
        tp, n_a, n_b = tp + len(ca & cb), n_a + len(ca), n_b + len(cb)
        ta, tb = _token_set(ra.answer, ca), _token_set(ra.answer, cb)
        inter, union = inter + len(ta & tb), union + len(ta | tb)
        exact += sum((Counter(sa) & Counter(sb)).values())
        spans_a, spans_b = spans_a + len(sa), spans_b + len(sb)
    return {
        "spans_a": spans_a,
        "spans_b": spans_b,
        "char_f1": _prf(tp, n_b, n_a)[2],
        "token_iou": inter / union if union else None,
        "exact_f1": _prf(exact, spans_b, spans_a)[2],
    }


def agreement(a: Sequence[Record], b: Sequence[Record]) -> dict:
    """Everything T70 reports for one pair of annotators, pooled and per language
    (CLAUDE.md §3 row 16: every metric per language AND pooled). Unpaired items are
    counted within their language too."""
    langs = sorted({r.lang for r in [*a, *b]})
    return {
        "pooled": _agreement(a, b),
        "per_language": {
            lang: _agreement([r for r in a if r.lang == lang], [r for r in b if r.lang == lang])
            for lang in langs
        },
    }


def _agreement(a: Sequence[Record], b: Sequence[Record]) -> dict:
    pairs = pair_records(a, b)
    resp_a = [ra.labels.response.value for ra, _ in pairs]
    resp_b = [rb.labels.response.value for _, rb in pairs]
    hallu = ResponseLabel.HALLUCINATED.value
    ids_a = {r.id for r in a if r.labels is not None}
    ids_b = {r.id for r in b if r.labels is not None}
    return {
        "items_both": len(pairs),
        "items_only_a": len(ids_a - ids_b),
        "items_only_b": len(ids_b - ids_a),
        "response": {
            "observed": (
                sum(x == y for x, y in zip(resp_a, resp_b, strict=True)) / len(pairs)
                if pairs
                else None
            ),
            "kappa": cohen_kappa(resp_a, resp_b),
            "kappa_hallucinated_vs_not": cohen_kappa(
                [x == hallu for x in resp_a], [y == hallu for y in resp_b]
            ),
            "confusion": {
                f"{x}|{y}": n
                for (x, y), n in sorted(Counter(zip(resp_a, resp_b, strict=True)).items())
            },
        },
        "spans": {
            "alpha_token": krippendorff_alpha_nominal(span_units(pairs, "token", "binary")),
            "alpha_char": krippendorff_alpha_nominal(span_units(pairs, "char", "binary")),
            "alpha_token_type": krippendorff_alpha_nominal(span_units(pairs, "token", "type")),
            "alpha_token_relation": krippendorff_alpha_nominal(
                span_units(pairs, "token", "relation")
            ),
            **span_overlap(pairs),
        },
    }
