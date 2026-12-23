"""HTML rendering of a checked answer (used by the demo; pure, so it is tested in CI).

* :func:`render_answer`: the ORIGINAL answer with each claim highlighted by verdict
  (SUPPORTED green, UNSUPPORTED red, CONTRADICTED orange) and linked to its evidence
  passage; inside a claim, a value the typed verifiers found unsupported (T48) is
  underlined and tagged with its error type. Text outside claims is shown unhighlighted.
* :func:`render_summary`: one card with the response-level outcome and the claim counts.
* :func:`render_claim_cards`: one card per claim (the demo's Claims view).
* :func:`render_score_matrix`: each claim's NLI scores against every passage (Scores view).
* :func:`render_claims` / :func:`render_claims_table`: the claims table (rows / HTML).
* :func:`render_passages`: the retrieved passages with retrieval score, gold flag, the
  claims each one is the evidence for, and the sentence closest to each such claim.
* :func:`render_pipeline` and :func:`render_legend`: static explanations.

Everything user-supplied is HTML-escaped. Styles are inline, with explicit text and background
colours taken from CSS variables (dark fallbacks) that the demo's themes set; the few class
names are hooks for the demo's page. The text colour is set on every text element (``p``,
``th``, ``td``, ``b`` and the passage ``div``s), not only on the card: Gradio colours those
elements directly, so a colour inherited from the card would be overridden.
"""

from __future__ import annotations

from html import escape

from indichallu.data.schema import Claim, Record, Verdict
from indichallu.text.sentseg import sentences, tokens

COLOURS = {
    Verdict.SUPPORTED: "var(--v-sup-bg,rgba(76,195,138,0.16))",
    Verdict.UNSUPPORTED: "var(--v-uns-bg,rgba(239,107,107,0.18))",
    Verdict.CONTRADICTED: "var(--v-con-bg,rgba(240,160,80,0.18))",
}
BORDERS = {
    Verdict.SUPPORTED: "var(--v-sup,#4cc38a)",
    Verdict.UNSUPPORTED: "var(--v-uns,#ef6b6b)",
    Verdict.CONTRADICTED: "var(--v-con,#f0a050)",
}
TEXT = {  # verdict colour for text on the dark card (lighter than BORDERS)
    Verdict.SUPPORTED: "var(--v-sup-tx,#7fd9ab)",
    Verdict.UNSUPPORTED: "var(--v-uns-tx,#f58a8a)",
    Verdict.CONTRADICTED: "var(--v-con-tx,#f5b878)",
}
MARKS = {
    Verdict.SUPPORTED: "✓",
    Verdict.UNSUPPORTED: "?",
    Verdict.CONTRADICTED: "✗",
}
INK = "var(--ink,#e4e6ea)"  # text on the dark card and on the highlight colours
MUTED = "var(--muted,#9a9ea8)"
TYPED_INK = "var(--v-uns-tx,#f58a8a)"
LINE = "var(--line,#24272c)"
FAINT = "var(--faint,rgba(255,255,255,0.05))"
GOLD = "var(--gold,#e8c547)"
ACCENT = "var(--accent,#8fb0ff)"
RING = "var(--ring,#7fd1a5)"
CARD = (
    f"background:var(--card,#16181c);color:{INK};border:1px solid {LINE};border-radius:12px;"
    "padding:12px 14px;box-shadow:var(--card-shadow,"
    "0 8px 22px rgba(0,0,0,0.45),inset 0 1px 0 rgba(255,255,255,0.04))"
)


def _gauge(frac: float, colour: str, label: str) -> str:
    """A half-circle gauge (SVG) filled to ``frac`` with the percentage and ``label`` under it."""
    pct = max(0.0, min(1.0, frac)) * 100
    arc = 'd="M12 64 A52 52 0 0 1 116 64" pathLength="100" fill="none" stroke-width="5"'
    return (
        '<div style="text-align:center;min-width:170px">'
        '<svg viewBox="0 0 128 76" width="170" height="101" role="img" '
        f'aria-label="{pct:.0f}% {escape(label)}">'
        f'<path {arc} style="stroke:var(--track,#2b2e34)" stroke-linecap="round"/>'
        f'<path {arc} stroke="{colour}" stroke-linecap="round" '
        f'style="filter:drop-shadow(0 0 4px {colour})" '
        f'stroke-dasharray="{pct:.1f} 100"/>'
        f'<text x="64" y="60" text-anchor="middle" font-size="22" font-weight="700" '
        f'fill="{INK}">{pct:.0f}%</text></svg>'
        f'<div style="color:{MUTED};font-size:0.8em;margin-top:-6px">{escape(label)}</div></div>'
    )


def _ring(frac: float | None, colour: str = RING) -> str:
    """A small circular score ring (SVG) with the value in the middle; "–" when unknown."""
    pct = 0.0 if frac is None else max(0.0, min(1.0, frac)) * 100
    text = "–" if frac is None else f"{frac:.2f}"
    return (
        '<svg viewBox="0 0 48 48" width="52" height="52" role="img" '
        f'aria-label="retrieval score {text}" style="flex:0 0 52px">'
        '<circle cx="24" cy="24" r="20" fill="none" stroke-width="3" '
        'style="stroke:var(--track,#2b2e34)"/>'
        f'<circle cx="24" cy="24" r="20" fill="none" stroke="{colour}" stroke-width="3" '
        f'stroke-linecap="round" pathLength="100" stroke-dasharray="{pct:.1f} 100" '
        f'transform="rotate(-90 24 24)" style="filter:drop-shadow(0 0 3px {colour})"/>'
        f'<text x="24" y="28" text-anchor="middle" font-size="11" font-weight="700" '
        f'fill="{INK}">{text}</text></svg>'
    )


def _verdict_mark(verdict: Verdict) -> str:
    """An accessible visual mark for a claim verdict."""
    return (
        f'<span role="img" aria-label="{escape(verdict.value)}" '
        f'style="color:{INK};font-weight:700;margin-right:4px">'
        f"{MARKS[verdict]}</span>"
    )


def _claim_title(c: Claim, rank: dict[str, int]) -> str:
    ev = f" · evidence [{rank[c.best_passage_id]}]" if c.best_passage_id in rank else ""
    typ = f" · {c.type.value}" if c.type else ""
    entail = f" · entail {c.scores.entail:.2f}" if c.scores else ""
    return f"{c.verdict.value}{typ}{ev}{entail}"


def _claim_body(record: Record, c: Claim) -> str:
    """The claim's text, with its typed-verifier mismatches underlined and tagged."""
    out, pos = [], c.start
    for s in sorted(c.typed_spans, key=lambda s: s.start):
        if s.start < pos:
            continue
        out.append(escape(record.answer[pos : s.start]))
        tag = escape(f"{s.type.value} · not in the evidence ({s.verifier} check)", quote=True)
        out.append(
            f'<span title="{tag}" style="color:{TYPED_INK};font-weight:700;'
            f"text-decoration:underline wavy {BORDERS[Verdict.UNSUPPORTED]};"
            f'text-underline-offset:4px">{escape(record.answer[s.start : s.end])}</span>'
            f'<sup style="font-size:0.6em;font-weight:700;color:#ffffff;background:'
            f'{BORDERS[Verdict.UNSUPPORTED]};border-radius:4px;padding:0 4px;margin-left:2px">'
            f"{escape(s.type.value)}</sup>"
        )
        pos = s.end
    out.append(escape(record.answer[pos : c.end]))
    return "".join(out)


def render_answer(record: Record) -> str:
    """The answer with claim spans highlighted; titles name the verdict and evidence."""
    rank = {p.passage_id: p.rank for p in record.retrieved}
    out, pos = [], 0
    for c in sorted(record.claims, key=lambda c: c.start):
        if c.start < pos:  # overlapping claims: keep the first, show the rest in the table
            continue
        out.append(escape(record.answer[pos : c.start]))
        title = escape(_claim_title(c, rank), quote=True)
        out.append(
            f'<mark style="background:{COLOURS[c.verdict]};color:{INK};padding:1px 3px;'
            f'border-bottom:3px solid {BORDERS[c.verdict]};border-radius:3px" title="{title}">'
            f"{_verdict_mark(c.verdict)}{_claim_body(record, c)}</mark>"
        )
        pos = c.end
    out.append(escape(record.answer[pos:]))
    return (
        f'<div style="{CARD}"><p style="color:{INK};font-size:1.25em;line-height:2;margin:0">'
        + "".join(out)
        + "</p></div>"
    )


def render_plain_answer(answer: str) -> str:
    """The answer as plain text on the same card, for while its claims are still being
    checked (the demo shows it as soon as it is typed or generated)."""
    return (
        f'<div style="{CARD}"><p style="color:{INK};font-size:1.25em;line-height:2;margin:0">'
        f"{escape(answer)}</p></div>"
    )


def render_summary(record: Record) -> str:
    """Response-level outcome: refusal, nothing to check, hallucination found, or every claim
    supported."""
    n = {v: sum(c.verdict is v for c in record.claims) for v in Verdict}
    types = sorted(
        {s.type.value for c in record.claims for s in c.typed_spans}
        | {c.type.value for c in record.claims if c.type and c.verdict is not Verdict.SUPPORTED}
    )
    if record.refusal:
        head, colour = "The answer declines to answer (refusal)", MUTED
    elif not record.claims:  # nothing was checked: neither success nor failure (Codex on #40)
        head, colour = "No claims to check in this answer", MUTED
    elif n[Verdict.UNSUPPORTED] or n[Verdict.CONTRADICTED]:
        bad = n[Verdict.UNSUPPORTED] + n[Verdict.CONTRADICTED]
        head = f"Hallucination found: {bad} of {len(record.claims)} claims not supported"
        colour = TEXT[Verdict.UNSUPPORTED]
    else:
        head = f"All {len(record.claims)} claims are supported by the evidence"
        colour = TEXT[Verdict.SUPPORTED]
    chips = "".join(
        f'<span style="background:{COLOURS[v]};color:{TEXT[v]};border:1px solid {BORDERS[v]};'
        f"border-radius:999px;padding:2px 11px;margin:0 6px 6px 0;display:inline-block;"
        f'white-space:nowrap;font-size:0.8em;font-weight:500">{escape(v.value)} {n[v]}</span>'
        for v in Verdict
    )
    title, _, rest = head.partition(": ")
    typ = (
        f" · Error type{'s' if len(types) > 1 else ''}: {escape(', '.join(types))}" if types else ""
    )
    sub_html = (
        f'<div style="color:{MUTED};font-size:0.85em;margin-top:2px">{escape(rest)}{typ}</div>'
        if rest or typ
        else ""
    )
    gauge = (
        _gauge(n[Verdict.SUPPORTED] / len(record.claims), colour, "of claims supported")
        if record.claims and not record.refusal
        else ""
    )
    return (
        f'<div style="{CARD};background:color-mix(in srgb,{colour} 9%,var(--card,#16181c));'
        f"border-color:color-mix(in srgb,{colour} 45%,transparent);display:flex;"
        f'align-items:center;gap:18px;flex-wrap:wrap;padding:16px 18px">{gauge}'
        f'<div style="flex:1;min-width:180px">'
        f'<div style="font-size:1.3em;font-weight:600;color:{colour};margin-bottom:8px">'
        f"{escape(title)}</div>{chips}{sub_html}</div></div>"
    )


CLAIM_HEADERS = ["claim", "verdict", "type", "evidence", "entail", "numbers", "dates"]


def render_claims(record: Record) -> list[list[str]]:
    """Rows for a claims table: claim, verdict, type, evidence passage, entail score, and
    the typed checks of numbers and dates (match / mismatch / — when the claim has none)."""
    rank = {p.passage_id: p.rank for p in record.retrieved}
    rows = []
    for c in record.claims:
        ev = f"[{rank[c.best_passage_id]}]" if c.best_passage_id in rank else "—"
        rows.append(
            [
                c.text,
                c.verdict.value,
                c.type.value if c.type else "—",
                ev,
                f"{c.scores.entail:.2f}" if c.scores else "—",
                c.typed_checks.numeric or "—",
                c.typed_checks.temporal or "—",
            ]
        )
    return rows


def _badge(text: str, bg: str, fg: str) -> str:
    return (
        f' <span style="background:{bg};color:{fg};border-radius:999px;padding:1px 9px">'
        f"{escape(text)}</span>"
    )


def closest_sentence(passage: str, claim: str, lang: str) -> tuple[int, int] | None:
    """The passage sentence sharing the most word tokens with the claim (first on ties),
    as ``(start, end)``; ``None`` if no sentence shares a token. For display only: it shows
    the reader where to look, it is not the window the NLI model scored."""
    want = {t.text for t in tokens(claim)}
    best, best_n = None, 0
    for s in sentences(passage, lang):
        n = len(want & {t.text for t in tokens(passage, s.start, s.end)})
        if n > best_n:
            best, best_n = (s.start, s.end), n
    return best


def _snippet(text: str, marks: dict[tuple[int, int], list[int]]) -> str:
    """The marked sentences of a passage, highlighted and tagged with their claim numbers,
    with "…" for the text left out."""
    out, pos = [], 0
    for (start, end), claims in sorted(marks.items()):
        if start < pos:
            continue
        if start > pos:
            out.append(f"<span style='color:{MUTED}'>… </span>")
        tag = ", ".join(map(str, claims))
        out.append(
            f'<span style="background:var(--gold-bg2,rgba(232,197,71,0.22));color:{INK};'
            "border-radius:3px;"
            'padding:1px 2px">'
            f"{escape(text[start:end].strip())}</span>"
            f'<sup style="color:{ACCENT};font-weight:700"> claim {escape(tag)}</sup> '
        )
        pos = end
    if pos < len(text):
        out.append(f"<span style='color:{MUTED}'>…</span>")
    return "".join(out)


def render_passages(record: Record) -> str:
    """Retrieved passages as cards: rank, retrieval score (ring), gold flag, which claims use
    the passage as their evidence and, for each, the passage sentence closest to the claim
    (:func:`closest_sentence`); the full passage is folded underneath."""
    uses: dict[str, list[int]] = {}
    for i, c in enumerate(record.claims, 1):
        if c.best_passage_id:
            uses.setdefault(c.best_passage_id, []).append(i)
    items = []
    for p in sorted(record.retrieved, key=lambda p: p.rank):
        marks: dict[tuple[int, int], list[int]] = {}
        for i in uses.get(p.passage_id, []):
            if span := closest_sentence(p.text, record.claims[i - 1].text, record.lang):
                marks.setdefault(span, []).append(i)
        if marks:
            body = (
                f'<div style="color:{INK};line-height:1.9">{_snippet(p.text, marks)}</div>'
                f'<details style="margin-top:6px"><summary style="color:{MUTED};cursor:pointer">'
                "show full passage</summary>"
                f'<div style="color:{INK};line-height:1.8;margin-top:4px">{escape(p.text)}</div>'
                "</details>"
            )
        else:
            short = p.text if len(p.text) <= 300 else p.text[:300].rsplit(" ", 1)[0] + " …"
            body = f'<div style="color:{INK};line-height:1.8">{escape(short)}</div>' + (
                f'<details style="margin-top:6px"><summary style="color:{MUTED};'
                'cursor:pointer">show full passage</summary>'
                f'<div style="color:{INK};line-height:1.8;margin-top:4px">{escape(p.text)}</div>'
                "</details>"
                if short != p.text
                else ""
            )
        gold = _badge("gold", "var(--gold-bg,rgba(232,197,71,0.14))", GOLD) if p.is_gold else ""
        used = (
            _badge(
                f"evidence for claim {', '.join(map(str, uses[p.passage_id]))}",
                "var(--acc-bg,rgba(143,176,255,0.14))",
                "var(--acc-tx,#b6caff)",
            )
            if p.passage_id in uses
            else ""
        )
        score = "no retrieval score" if p.score is None else f"retrieval score {p.score:.3f}"
        items.append(
            f'<div style="{CARD};margin-bottom:10px">'
            '<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">'
            f"<b style='color:{INK}'>[{p.rank}]</b>{_ring(p.score)}"
            f"<small style='color:{MUTED}'>{score}</small>"
            f"{gold}{used}</div>{body}</div>"
        )
    note = (
        f"<div style='color:{MUTED};font-size:0.85em;margin-bottom:8px'>Highlighted: the "
        "passage sentence closest to each claim (by shared words), to show where to look.</div>"
    )
    return "<div>" + note + "".join(items) + "</div>"


def render_claim_cards(record: Record) -> str:
    """The claims as a stack of cards (for a narrow panel): number, claim text with its typed
    mismatches marked, verdict pill, and the evidence passage, entail score and typed checks."""
    rank = {p.passage_id: p.rank for p in record.retrieved}
    cards = []
    for i, c in enumerate(record.claims, 1):
        bad = c.verdict is not Verdict.SUPPORTED
        facts = []
        if c.best_passage_id in rank:
            facts.append(f"evidence [{rank[c.best_passage_id]}]")
        if c.scores:
            facts.append(f"entail {c.scores.entail:.2f}")
        if c.typed_checks.numeric:
            mark = (
                f"<b style='color:{TYPED_INK}'>mismatch</b>"
                if (c.typed_checks.numeric == "mismatch")
                else escape(c.typed_checks.numeric)
            )
            facts.append(f"numbers {mark}")
        if c.typed_checks.temporal:
            mark = (
                f"<b style='color:{TYPED_INK}'>mismatch</b>"
                if (c.typed_checks.temporal == "mismatch")
                else escape(c.typed_checks.temporal)
            )
            facts.append(f"dates {mark}")
        if c.type and bad:
            facts.append(f"type {escape(c.type.value)}")
        border = BORDERS[c.verdict] if bad else LINE
        cards.append(
            f'<div class="claim-card" style="{CARD};margin-bottom:10px;border-color:{border};'
            f'background:{COLOURS[c.verdict] if bad else "var(--card,#16181c)"}">'
            '<div style="display:flex;gap:10px;align-items:flex-start">'
            f"<span style='color:{MUTED};padding-top:3px'>{i}</span>"
            f'<span style="color:{INK};line-height:1.7;flex:1">{_claim_body(record, c)}</span>'
            f'<span style="background:{COLOURS[c.verdict]};color:{INK};'
            f"border:1px solid {BORDERS[c.verdict]};border-radius:999px;padding:1px 10px;"
            f'white-space:nowrap;font-size:0.8em">{escape(c.verdict.value)}</span></div>'
            f'<div style="margin-top:6px;color:{MUTED};font-size:0.85em">{" · ".join(facts)}'
            "</div></div>"
        )
    return "<div>" + "".join(cards) + "</div>"


def _score_cell(p: float, colour: str, bold: bool = False) -> str:
    """A probability with a bar behind it, as wide as the probability."""
    pct = f"{p * 100:.0f}"
    weight = "font-weight:700;" if bold else ""
    return (
        f'<td style="{weight}padding:4px 8px;color:{INK};text-align:right;'
        f'background:linear-gradient(90deg,{colour} {pct}%,transparent {pct}%)">{p:.2f}</td>'
    )


def render_score_matrix(record: Record) -> str:
    """The Scores view: for every claim, its NLI scores against every retrieved passage (the
    claim x passage matrix), next to the passage's retrieval score, with the passage the
    verdict used marked. Shown only on the page's Scores tab (the page's CSS hides it
    elsewhere); a report that includes it shows it whole."""
    by_id = {p.passage_id: p for p in record.retrieved}
    blocks = []
    for i, c in enumerate(record.claims, 1):
        rows = [(r.passage_id, r.entail, r.neutral, r.contradict) for r in c.passage_scores]
        if not rows and c.scores and c.best_passage_id:
            rows = [(c.best_passage_id, c.scores.entail, c.scores.neutral, c.scores.contradict)]
        body = []
        for pid, ent, neu, con in rows:
            passage = by_id.get(pid)
            used = pid == c.best_passage_id
            name = f"[{passage.rank}]" if passage else escape(pid)
            retr = f"{passage.score:.2f}" if passage and passage.score is not None else "—"
            body.append(
                f'<tr><td style="padding:4px 8px;color:{INK};white-space:nowrap">'
                f"{name}{' ★' if used else ''}</td>"
                f'<td style="padding:4px 8px;color:{MUTED};text-align:right">{retr}</td>'
                f"{_score_cell(ent, COLOURS[Verdict.SUPPORTED], used)}"
                f"{_score_cell(neu, FAINT, used)}"
                f"{_score_cell(con, COLOURS[Verdict.CONTRADICTED], used)}</tr>"
            )
        head = "".join(
            f'<th style="color:{MUTED};font-weight:500;font-size:0.8em;text-align:right;'
            f'padding:2px 8px">{h}</th>'
            for h in ("evidence", "retrieval", "entail", "neutral", "contradict")
        )
        text = c.text if len(c.text) <= 90 else c.text[:89] + "…"
        blocks.append(
            f'<div style="{CARD};margin-bottom:10px">'
            f'<div style="color:{INK};line-height:1.6;margin-bottom:6px">'
            f'<span style="color:{MUTED}">{i}</span> {escape(text)} '
            f'<span style="color:{MUTED};font-size:0.8em">· {escape(c.verdict.value)}</span></div>'
            f'<table style="width:100%;border-collapse:collapse;font-size:0.9em"><thead><tr>'
            f"{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
            f'<div style="color:{MUTED};font-size:0.8em;margin-top:4px">★ the passage the '
            "verdict used</div></div>"
        )
    if not blocks:
        return (
            f'<div class="scorematrix" style="color:{MUTED}">No claims to score in this '
            "answer.</div>"
        )
    return (
        '<div class="scorematrix">'
        f'<div style="color:{MUTED};font-size:0.85em;margin-bottom:8px">Each claim scored '
        "against the retrieved passages: NLI probabilities (they sum to 1) and the "
        f"passage's retrieval score.</div>{''.join(blocks)}</div>"
    )


def render_claims_table(record: Record) -> str:
    """:func:`render_claims` as an HTML table (proportional font, verdict colours)."""
    head = "".join(
        f'<th style="color:{INK};text-align:left;padding:6px 8px;border-bottom:2px solid {LINE}">'
        f"{escape(h)}</th>"
        for h in ["#", *CLAIM_HEADERS]
    )
    rows = []
    for i, (c, row) in enumerate(zip(record.claims, render_claims(record), strict=True), 1):
        cells = [str(i), *row]
        tds = []
        for k, v in enumerate(cells):
            style = (
                f"color:{INK};padding:6px 8px;border-bottom:1px solid {FAINT};vertical-align:top"
            )
            if k == 2:  # verdict
                style += f";background:{COLOURS[c.verdict]};font-weight:700"
            if v == "mismatch":
                style += f";color:{BORDERS[Verdict.UNSUPPORTED]};font-weight:700"
            tds.append(f'<td style="{style}">{escape(v)}</td>')
        rows.append("<tr>" + "".join(tds) + "</tr>")
    return (
        f'<div style="{CARD};padding:4px"><table style="width:100%;border-collapse:collapse;'
        f'color:{INK}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody>'
        "</table></div>"
    )


STAGES = (
    ("Retrieve", "top-3 passages · multilingual-E5 + FAISS"),
    ("Decompose", "answer → atomic claims, with character offsets"),
    ("Align", "every claim × every passage · multilingual NLI"),
    ("Check values", "numbers & dates vs the retrieved evidence"),
    ("Decide", "SUPPORTED / UNSUPPORTED / CONTRADICTED + spans"),
)


def render_pipeline() -> str:
    """The detector's stages (deck slide 16) as a row of boxes."""
    boxes = [
        f'<div style="flex:1 1 150px;{CARD};padding:10px">'
        f'<div style="font-weight:700;color:{ACCENT}">{i}. {escape(name)}</div>'
        f'<div style="font-size:0.85em;color:{MUTED}">{escape(what)}</div></div>'
        for i, (name, what) in enumerate(STAGES, 1)
    ]
    arrow = f'<div style="align-self:center;color:{MUTED};font-size:1.4em">→</div>'
    return '<div style="display:flex;flex-wrap:wrap;gap:6px">' + arrow.join(boxes) + "</div>"


def render_legend() -> str:
    marks = "".join(
        f'<span style="background:{COLOURS[v]};color:{TEXT[v]};border:1px solid '
        f"{BORDERS[v]};border-radius:999px;padding:1px 10px;margin:0 6px 8px 0;"
        'display:inline-block;white-space:nowrap;font-size:0.85em">'
        f"{_verdict_mark(v)}{escape(v.value)}</span>"
        for v in Verdict
    )
    typed = (
        f'<span style="color:{TYPED_INK};font-weight:700;text-decoration:underline wavy '
        f'{BORDERS[Verdict.UNSUPPORTED]};text-underline-offset:4px">1804</span>'
        f"<span style='color:{MUTED}'> = a number or date the evidence does not contain</span>"
    )
    return f'<div style="font-size:0.95em">{marks}{typed}</div>'
