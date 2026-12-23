"""Gradio demo (T38, updated for M1): ask in Hindi, see which parts of the answer the
retrieved evidence supports, down to the number or date that it does not.

    docker compose run --rm -p 7860:7860 dev python demo/app.py   # then open localhost:7860

* **Checked examples** (instant): real outputs of the detector from the M1 val run
  (``demo/examples.json``, written by ``scripts/make_demo_examples.py``, with the run id and
  git commit they came from). ``DEMO_EXAMPLE=N`` opens the page with example N shown.
* **Check an answer** (live): paste any Hindi question and answer. The demo retrieves evidence
  from the Hindi IndicQA corpus and runs the M1 detector (``configs/detection/m1.yaml``:
  claims, multilingual NLI, the typed number and date verifiers). About 20 seconds on a
  laptop CPU once the models are loaded (one measurement; the demo shows the time each stage
  took). The models load when the demo starts (``DEMO_PRELOAD=0`` skips that).
* **Generate and check**: the local generator (Ollama) answers from the retrieved passages
  first. Six generations on a laptop CPU took 48-202 s, the prompt (4.7k-11k tokens) being
  the cost; the page shows the passages, then the answer, then the verdicts as they arrive.

The corpus is Hindi Wikipedia (IndicQA), so ask about topics it covers; for anything else the
retrieved passages are unrelated and claims come out UNSUPPORTED. Thresholds are the
val-tuned ones of ``ours_c2`` in ``results/m1/val_hi.json`` when present (D-032), else the
config's starting values.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import time
from functools import lru_cache, partial
from html import escape
from pathlib import Path
from urllib.parse import quote

import gradio as gr

from indichallu.data.download import load_pinned_dataset, verified_local_path
from indichallu.data.loaders.indicqa import load_indicqa
from indichallu.data.schema import Record
from indichallu.detection.aggregate import Thresholds
from indichallu.detection.detector import Detector, load_detection_config
from indichallu.eval.protocol import load_protocol
from indichallu.generation.generate import Generator, load_generator_config
from indichallu.generation.prompts import build_prompt
from indichallu.retrieval.embed import REPO_ROOT, Embedder, load_embedder_config
from indichallu.retrieval.retrieve import Retriever
from indichallu.viz import (
    render_answer,
    render_claim_cards,
    render_legend,
    render_passages,
    render_plain_answer,
    render_score_matrix,
    render_summary,
)

LANG = "hi"
EMBEDDER = os.environ.get("DEMO_EMBEDDER", "me5-small")
DETECTION = "m1"
PROTOCOL = "m1"  # refusals are their own outcome (D-029), as in the evaluation
VAL_SUMMARY = REPO_ROOT / "results" / "m1" / f"val_{LANG}.json"
EXAMPLES = Path(__file__).resolve().parent / "examples.json"


def load_examples(path: Path = EXAMPLES) -> tuple[dict, list[dict]]:
    """``(source, examples)``: where the checked examples came from, and each example's
    label, note and checked record (validated against the schema)."""
    if not path.exists():
        return {}, []
    raw = json.loads(path.read_text("utf-8"))
    examples = [{**e, "record": Record.model_validate(e["record"])} for e in raw["examples"]]
    return raw.get("source", {}), examples


def thresholds() -> Thresholds | None:
    if not VAL_SUMMARY.exists():
        return None
    ours = json.loads(VAL_SUMMARY.read_text("utf-8"))["detection_val"]["ours_c2"]
    return Thresholds(**ours["in_sample"]["thresholds"])


@lru_cache(maxsize=1)
def pipeline():
    ds = load_indicqa(verified_local_path(load_pinned_dataset(), LANG), LANG)
    retriever = Retriever.build(
        Embedder(
            load_embedder_config(EMBEDDER), cache_dir=REPO_ROOT / "data" / "interim" / "embeddings"
        ),
        [p.passage_id for p in ds.passages],
        [p.text for p in ds.passages],
    )
    return retriever, make_detector()


def make_detector(nli=None) -> Detector:
    """The M1 detector as evaluated: m1.yaml, val-tuned thresholds and the M1 protocol's
    refusal mode, so an answer that declines to answer is shown as a refusal, not scored as
    claims (Codex on #40). ``nli`` is for tests; by default the configured model loads."""
    return Detector.from_config(
        load_detection_config(DETECTION),
        LANG,
        nli=nli,
        thresholds=thresholds(),
        refusals=load_protocol(PROTOCOL).refusals,
    )


def show(record: Record):
    # the question the shown result belongs to rides along, hidden, in the answer HTML, so
    # the exported report names it even if the question box was edited afterwards
    question = f'<div class="rep-q" hidden>{escape(record.question)}</div>'
    return (
        render_summary(record),
        question + render_answer(record),
        render_claim_cards(record) + render_score_matrix(record),
        render_passages(record),
    )


TICK_SECONDS = 1.0  # how often the page's elapsed-time line refreshes while a stage runs


def status(message: str) -> str:
    """A one-line progress note shown in the summary slot while a stage is running."""
    return f"<div style='color:#6b7280;padding:8px 0'>{escape(message)}</div>"


def timing_line(seconds: dict[str, float], notes: dict[str, str] | None = None) -> str:
    """How long this check took (``Worked for``) and each stage's share, shown above the
    result. ``notes`` adds a remark to a stage, e.g. an answer served from the cache."""
    notes = notes or {}
    parts = ", ".join(f"{name} {s:.1f} s{notes.get(name, '')}" for name, s in seconds.items())
    total = sum(seconds.values())
    return (
        "<div style='color:#6b7280;font-size:0.85em;padding-bottom:6px'>"
        f"Worked for {total:.1f} s: {escape(parts)}.</div>"
    )


# One worker for every check. A stopped check's stage cannot be interrupted, so the next check
# waits for it here, still ticking, instead of loading or running the models a second time.
WORKER = concurrent.futures.ThreadPoolExecutor(max_workers=1)


def run_with_ticker(fn, show, label: str):
    """Runs ``fn`` in the worker thread and yields ``show(f"{label}… N s")`` about once a second
    until it finishes, so the page's clock keeps moving through a slow stage. Returns ``fn``'s
    result (use ``result = yield from run_with_ticker(...)``); an exception in ``fn`` is
    raised here."""
    future = WORKER.submit(fn)
    try:
        start = time.perf_counter()
        yield show(f"{label}… 0 s")
        # Wait first, fetch the result after: ``future.result(timeout=...)`` raises
        # TimeoutError both when the wait runs out and when the worker itself raised one
        # (the same class on Python 3.11), so a worker's timeout would be mistaken for
        # "still running" and the page would tick forever instead of showing the error.
        while True:
            done, _ = concurrent.futures.wait([future], timeout=TICK_SECONDS)
            if done:
                return future.result()
            yield show(f"{label}… {time.perf_counter() - start:.0f} s")
    finally:
        # Never wait here. When another example is chosen, Gradio closes this generator on its
        # event loop, so waiting for the worker would freeze the page for everybody. A stage
        # that has not started is dropped; a running one finishes and its result is dropped.
        future.cancel()


def nothing() -> None:
    """Handed to ``WORKER`` to see when it is free."""


def check(question: str, answer: str, generate: bool):
    """Runs the check in stages and yields after each, so the page fills in as results
    arrive: the retrieved passages, then the answer (typed or generated), then the verdicts.
    While a slow stage runs (loading, generating, checking) the status line counts its
    seconds; at the end the result says how long the whole check took. Gradio treats a
    generator as a streaming handler."""
    question = (question or "").strip()
    if not question:
        raise gr.Error("प्रश्न लिखें / enter a question")
    if not generate and not (answer or "").strip():
        raise gr.Error("उत्तर लिखें या 'Generate' चुनें / enter an answer or choose Generate")
    seconds: dict[str, float] = {}
    notes: dict[str, str] = {}
    t_all = time.perf_counter()

    fresh = [True]

    def view(message: str, answer_html: str = "", passages_html: str = "", editor=None):
        total = time.perf_counter() - t_all
        # the first thing shown resets what belonged to a checked example (selection, its note,
        # the last-run box), so a check that fails later leaves none of it beside the new
        # answer; a check rejected above, before anything is shown, resets nothing
        reset = (None, "", last_run()) if fresh[0] else (gr.skip(), gr.skip(), gr.skip())
        fresh[0] = False
        return (
            status(f"{message} · total {total:.0f} s"),
            answer_html,
            "",
            passages_html,
            reset[2],
            gr.skip() if editor is None else editor,
            reset[0],
            reset[1],
        )

    t0 = time.perf_counter()
    if concurrent.futures.wait([WORKER.submit(nothing)], timeout=0.1).not_done:
        yield from run_with_ticker(nothing, view, "Waiting for a stopped check to finish")
        seconds["wait"] = time.perf_counter() - t0  # not this check's own work

    t0 = time.perf_counter()
    retriever, detector = yield from run_with_ticker(
        lambda: pipeline(), view, "Loading models (first check only)"
    )
    seconds["load"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    hits = retriever.retrieve([question], k=3)[0]
    seconds["retrieve"] = time.perf_counter() - t0
    preview = Record(
        id="hi-demo",
        lang=LANG,
        split="test",
        source="injected",
        question=question,
        retrieved=hits,
        answer="",
    )
    passages_html = render_passages(preview)
    yield view("Evidence retrieved", passages_html=passages_html)

    if generate:
        t0 = time.perf_counter()
        gen_cfg = load_generator_config("m0")
        generation, from_cache = yield from run_with_ticker(
            lambda: Generator(gen_cfg).generate(build_prompt(LANG, question, hits)),
            lambda m: view(m, passages_html=passages_html),
            "Generating the answer",
        )
        answer = generation.text
        seconds["generate"] = time.perf_counter() - t0
        if from_cache:  # the answer was stored by an earlier run: say what it cost then
            first = (
                f"; took {generation.seconds:.0f} s when first generated"
                if generation.seconds
                else ""
            )
            notes["generate"] = f" (from cache{first})"
    if not (answer or "").strip():
        raise gr.Error("उत्तर लिखें या 'Generate' चुनें / enter an answer or choose Generate")
    spent = f" in {seconds['generate']:.1f} s" if "generate" in seconds else ""
    # the editor gets a generated answer now, so it is not stale if the check fails later
    editor = answer.strip() if generate else gr.skip()
    yield view(f"Answer ready{spent}", render_plain_answer(answer.strip()), passages_html, editor)

    t0 = time.perf_counter()
    record = Record(
        id="hi-demo",
        lang=LANG,
        split="test",
        source="natural" if generate else "injected",
        question=question,
        retrieved=hits,
        answer=answer.strip(),
        generator=load_generator_config("m0").record_info() if generate else None,
    )
    detected = yield from run_with_ticker(
        lambda: detector.detect(record),
        lambda m: view(m, render_plain_answer(answer.strip()), passages_html),
        "Checking claims against the evidence",
    )
    summary, shown_answer, claims, passages = show(detected)
    seconds["check"] = time.perf_counter() - t0
    yield (
        timing_line(seconds, notes) + summary,
        shown_answer,
        claims,
        passages,
        last_run(seconds),
        editor,  # the editor shows the generated answer
        gr.skip(),
        gr.skip(),
    )


SOURCE, CHECKED = load_examples()
LABELS = [f"{i}. {e['label']}" for i, e in enumerate(CHECKED, 1)]


def open_example(label: str):
    if not label:
        raise gr.Error("choose an example")
    e = CHECKED[LABELS.index(label)]
    r = e["record"]
    note = f"**{e['label']}.** {e['note']}"
    return (r.question, r.answer, note, *show(r), example_run())


def choose(i: int):
    """An example chip: the sidebar selection follows, then the same as picking it there."""
    return (LABELS[i], *open_example(LABELS[i]))


def new_check():
    """Clears the question, the answer and every result."""
    return (None, "", "", "", "", "", "", "", last_run())


def initial() -> list:
    """Starting values: checked example ``DEMO_EXAMPLE`` (1-based) when set, so the page
    opens with it already shown (presentations, screenshots); otherwise empty."""
    n = os.environ.get("DEMO_EXAMPLE", "")
    if not n.isdigit() or not 1 <= int(n) <= len(LABELS):
        return [None] + [""] * 7 + [last_run()]
    label = LABELS[int(n) - 1]
    return [label, *open_example(label)]


def source_note() -> str:
    if not SOURCE:
        return ""
    return (
        f"Checked examples: detector `{SOURCE.get('system')}` outputs from run "
        f"`{SOURCE.get('run_id')}` (commit `{str(SOURCE.get('git_commit'))[:7]}`), val split, "
        f"synthetic injected errors; thresholds {SOURCE.get('thresholds')}."
    )


# System fonts only: opening the demo makes no request to an outside font service, and the page
# looks the same offline. Devanagari falls back to Nirmala UI (Windows) or Noto (Linux, Android).
SANS = "system-ui, 'Segoe UI', 'Nirmala UI', 'Noto Sans Devanagari', sans-serif"
SERIF = "Georgia, 'Times New Roman', 'Nirmala UI', 'Noto Serif Devanagari', serif"
THEME = gr.themes.Base(
    primary_hue="indigo",
    neutral_hue="slate",
    font=["system-ui", "Segoe UI", "Nirmala UI", "Noto Sans Devanagari", "sans-serif"],
    font_mono=["ui-monospace", "Consolas", "Courier New", "monospace"],
)
_DARK = {
    "body_background_fill": "#0e0f12",
    "body_text_color": "#e4e6ea",
    "body_text_color_subdued": "#9a9ea8",
    "block_background_fill": "transparent",
    "block_border_width": "0px",
    "block_label_background_fill": "transparent",
    "block_label_text_color": "#9a9ea8",
    "block_title_text_color": "#9a9ea8",
    "input_background_fill": "#0f1013",
    "input_background_fill_focus": "#0f1013",
    "input_border_color": "#24272c",
    "input_border_color_focus": "#8fb0ff",
    "input_shadow": "none",
    "button_primary_background_fill": "#8ab4ff",
    "button_primary_background_fill_hover": "#a3c5ff",
    "button_primary_text_color": "#0b1220",
    "border_color_primary": "#24272c",
    "background_fill_secondary": "#16181c",
    "checkbox_background_color": "#0f1013",
    "checkbox_label_background_fill": "transparent",
    "checkbox_label_background_fill_selected": "rgba(143,176,255,0.12)",
    "checkbox_label_border_color": "#24272c",
    "checkbox_label_border_color_selected": "#8fb0ff",
    "checkbox_label_text_color": "#b8bfd0",
}
THEME = THEME.set(**_DARK, **{f"{k}_dark": v for k, v in _DARK.items()})
CSS = """
body, gradio-app, .gradio-container {
  background-color: #0e0f12 !important;
  background-image:
    linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px) !important;
  background-size: 44px 44px !important; }
.gradio-container { max-width: none !important; padding: 0 !important; font-size: 14px; }
.card { gap: 8px !important; }
.side .prose { font-size: 12px !important; line-height: 1.55 !important; }
.mid .prose p { font-size: 14px; }
.examples label { padding: 6px 10px !important; font-size: 14px; }
.mid { gap: 12px !important; }
.gradio-container .main, .gradio-container .fillable, .app { max-width: none !important;
  padding: 0 !important; }
footer { display: none !important; }
.shell { gap: 0 !important; height: 100vh; flex-wrap: nowrap !important; overflow: hidden; }
.side, .res, .mid, .rail { height: 100vh !important; max-height: 100vh !important;
  scrollbar-width: thin; scrollbar-color: #2b2e34 transparent; }
.side, .res, .mid { flex-wrap: nowrap !important; }
.side > *, .res > *, .mid > * { flex-shrink: 0 !important; }
.side, .res { overflow-y: auto !important; overflow-x: hidden !important; }
.mid { overflow-y: auto !important; overflow-x: hidden !important; scrollbar-width: none !important; }
.mid { gap: 6px !important; padding: 14px 34px !important; }
.mid h2 { font-size: 26px !important; margin: 0 !important; }
.mid .card { padding: 10px 14px !important; }
.run { display: flex; align-items: center; gap: 12px; flex-wrap: nowrap; }
.run .lab { margin: 0 !important; flex: 0 0 auto; }
.run .chipline { display: flex; flex-wrap: wrap; }
.run .chipline span { margin: 2px 6px 2px 0 !important; }
.datanote { border-left: 3px solid var(--gold,#e8c547); padding: 2px 0 2px 10px !important;
  margin: 2px 0 4px !important; }
.datanote p { font-size: 12px !important; line-height: 1.5 !important;
  color: var(--muted,#9a9ea8) !important; margin: 0 !important; }
.datanote code { font-size: 11px; background: var(--faint,rgba(255,255,255,.06)) !important;
  color: var(--ink,#e4e6ea) !important; border: 0 !important; }
.mid .prose p { margin: 0 !important; }
.side { background: #0b0c0f !important; border-right: 1px solid #1d2024 !important;
  box-shadow: 8px 0 28px rgba(0,0,0,0.5) !important; z-index: 2;
  padding: 18px 14px !important; min-width: 250px !important; max-width: 270px !important; }
.mid { padding: 28px 34px !important; min-width: 0 !important; background: transparent !important; }
.res { background: radial-gradient(520px 170px at 12% 0, rgba(90,150,210,0.17), transparent 70%),
  #0b0c0f !important; border-left: 1px solid #1d2024 !important;
  box-shadow: -8px 0 28px rgba(0,0,0,0.5) !important; padding: 20px 22px !important;
  min-width: 470px !important; max-width: 560px !important; flex: 0 0 520px !important; }
h1, h2, h3 { font-family: SERIF_STACK !important;
  font-weight: 400 !important;
  color: #e4e6ea !important; }
h2 { font-size: 30px !important; line-height: 1.25 !important; }
h3 { font-size: 24px !important; }
.prose, .prose * { color: #aab1c2; } .prose strong { color: #e4e6ea; }
.side .prose, .res .prose { overflow-wrap: anywhere; }
.lab { font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: #9a9ea8;
  margin: 6px 0 2px; }
.brand { display: flex; align-items: center; gap: 8px; font-family: SERIF_STACK;
  font-size: 16px; font-weight: 400; color: #e4e6ea; white-space: nowrap; }
.logo { width: 34px; height: 34px; display: grid; place-items: center; }
.logo svg { width: 34px; height: 34px; display: block; }
.card { background: #16181c !important; border: 1px solid #24272c !important;
  box-shadow: 0 8px 22px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.04) !important;
  border-radius: 14px !important; padding: 16px !important; }
.form, .card .block, .card fieldset, .card .wrap, .styler {
  background: transparent !important; border-color: transparent !important;
  box-shadow: none !important; }
.card label > span, .card .block-title { color: #9a9ea8 !important; letter-spacing: .06em;
  text-transform: uppercase; }
textarea, input[type=text] { color: #e4e6ea !important; font-size: 15px !important;
  background: #0f1013 !important; border: 1px solid #24272c !important;
  border-radius: 10px !important; }
button.primary { white-space: nowrap !important; border-radius: 10px !important;
  font-weight: 600 !important; width: 100% !important; padding: 11px !important; }
button.newcheck { background: transparent !important; border: 1px solid #5b8def !important;
  color: #b6caff !important; border-radius: 999px !important; margin: 14px 0 0 !important; }
/* Gradio's Settings panel as a page next to the sidebar, in the page style */
.api-docs .backdrop { display: none !important; }
.api-docs { background: transparent !important; }
.api-docs-wrap { position: fixed !important; top: 0 !important; bottom: 0 !important;
  left: var(--side-w, 250px) !important; right: 0 !important; width: auto !important;
  max-width: none !important; transform: none !important; margin: 0 !important; overflow-y: auto !important;
  padding: 26px 44px 40px !important; border: 0 !important; box-shadow: none !important;
  background: radial-gradient(520px 170px at 14% 0, var(--s-glow,rgba(90,150,210,0.17)), transparent 70%),
    var(--s-bg,#0e0f12) !important; }
.api-docs-wrap > .banner-wrap { max-width: 1060px; }
.api-docs-wrap .banner-wrap:first-child button svg { width: 14px !important; height: 14px !important; }
.api-docs-wrap h1, .api-docs-wrap h2, .api-docs-wrap h3 {
  font-family: SANS_STACK !important; font-size: 18px !important;
  font-weight: 600 !important; line-height: 1.3 !important; color: var(--s-ink,#e4e6ea) !important; }
.api-docs-wrap .banner-wrap { background: var(--s-card,#16181c) !important; border: 1px solid var(--s-line,#24272c) !important;
  border-radius: 14px !important; margin: 0 0 14px !important; padding: 18px 20px !important;
  box-shadow: var(--s-shadow,0 8px 22px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.04)) !important; }
.api-docs-wrap .banner-wrap:first-child { background: transparent !important; border: 0 !important;
  box-shadow: none !important; padding: 0 0 18px !important; }
.api-docs-wrap .banner-wrap:first-child h2 { font-family: SERIF_STACK !important;
  font-size: 38px !important; display: flex; align-items: center; gap: 12px; }
.api-docs-wrap .banner-wrap:first-child .url { color: var(--s-url,#e8c547) !important; font-family: SANS_STACK !important;
  font-size: 15px !important; font-weight: 400 !important; }
.api-docs-wrap .banner-wrap:first-child::after { content: "Configure theme, language, recording and run history";
  display: block; color: var(--s-muted,#9a9ea8); font-size: 14px; margin-top: 6px; }
.api-docs-wrap .banner-wrap:first-child button { position: absolute !important; top: 4px !important;
  right: 0 !important; width: auto !important; height: auto !important; padding: 7px 16px !important;
  border: 1px solid var(--s-line,#24272c) !important; border-radius: 8px !important; background: var(--s-card,#16181c) !important;
  color: var(--s-btnink,#c3cde8) !important; display: flex; align-items: center; gap: 8px; }
.api-docs-wrap .banner-wrap:first-child button::after { content: "Close"; font-size: 14px; }
.api-docs-wrap p, .api-docs-wrap .padded, .api-docs-wrap i { color: var(--s-muted,#9a9ea8) !important; }
.api-docs-wrap code { background: var(--s-input,#0f1013) !important; color: var(--s-btnink,#c3cde8) !important; border-radius: 6px; }
.api-docs-wrap button { border-radius: 8px !important; }
.api-docs-wrap .title { display: flex; align-items: baseline; gap: 14px; }
.api-docs-wrap .theme-buttons { display: flex; gap: 8px; padding: 0 !important; margin-top: 10px !important; }
.api-docs-wrap .theme-button { border: 0 !important; background: transparent !important;
  padding: 0 !important; margin: 0 !important; }
.api-docs-wrap .theme-button button { background: var(--s-input,#0f1013) !important; border: 1px solid var(--s-line,#24272c) !important;
  color: var(--s-btnink,#b8bfd0) !important; padding: 6px 14px !important; }
.api-docs-wrap .theme-button.current-theme button { background: var(--s-sel,rgba(91,141,239,0.25)) !important;
  border-color: var(--s-accent,#5b8def) !important; color: var(--s-selink,#fff) !important; }
.api-docs-wrap .container .wrap, .api-docs-wrap .secondary-wrap, .api-docs-wrap input[type=text] {
  background: var(--s-input,#0f1013) !important; border: 1px solid var(--s-line,#24272c) !important; border-radius: 8px !important;
  color: var(--s-ink,#e4e6ea) !important; position: static !important; width: auto !important; padding: 0 !important;
  left: auto !important; right: auto !important; top: auto !important; bottom: auto !important; }
.api-docs-wrap label, .api-docs-wrap label span { color: var(--s-ink,#e4e6ea) !important;
  opacity: 1 !important; }
.api-docs-wrap input:disabled { color: var(--s-muted,#9a9ea8) !important;
  -webkit-text-fill-color: var(--s-muted,#9a9ea8) !important; opacity: 1 !important; }
.api-docs-wrap .options { background: var(--s-card,#16181c) !important;
  border: 1px solid var(--s-line,#24272c) !important; border-radius: 10px !important;
  box-shadow: var(--s-shadow,0 8px 22px rgba(0,0,0,0.45)) !important; }
.api-docs-wrap .options li, .api-docs-wrap .options li span {
  color: var(--s-ink,#e4e6ea) !important; background: transparent !important; }
.api-docs-wrap .options li:hover, .api-docs-wrap .options li.active,
.api-docs-wrap .options li.selected { background: var(--s-sel,rgba(91,141,239,0.25)) !important; }
.api-docs-wrap .secondary-wrap input, .api-docs-wrap input.border-none {
  color: var(--s-ink,#e4e6ea) !important; -webkit-text-fill-color: var(--s-ink,#e4e6ea) !important; }
.api-docs-wrap .banner-wrap:first-child .url { display: none !important; }
.api-docs-wrap, .api-docs-wrap .options { scrollbar-width: thin;
  scrollbar-color: var(--s-scroll,#2b2e34) transparent; }
.api-docs-wrap input[type=checkbox] { accent-color: var(--s-accent,#5b8def); }
.api-docs-wrap .record-button, .api-docs-wrap .run-history-button, .api-docs-wrap .storage-trigger {
  background: var(--s-card,#16181c) !important; border: 1px solid var(--s-line,#24272c) !important; color: var(--s-btnink,#c3cde8) !important; }
.api-docs-wrap .run-history-button { border-color: var(--s-accent,#5b8def) !important; color: var(--s-acctx,#b6caff) !important; }
button.sidetoggle { background: transparent !important; border: 1px solid #24272c !important;
  color: #b8bfd0 !important; border-radius: 8px !important; min-width: 0 !important;
  flex: 0 0 auto !important; padding: 4px 10px !important; box-shadow: none !important; }
button.sidetoggle:hover { border-color: #5b8def !important; color: #fff !important; }
.sidehead { align-items: center !important; flex-wrap: nowrap !important; gap: 6px !important; }
.shell.side-collapsed .side { display: none !important; }
.mid .hide-container { overflow: visible !important; }
button.settingsbtn { background: transparent !important; border: 0 !important;
  justify-content: flex-start !important; color: #b8bfd0 !important; padding: 8px 10px !important;
  border-radius: 8px !important; box-shadow: none !important; margin-top: 10px !important; }
button.settingsbtn:hover { background: rgba(91,141,239,0.12) !important; color: #fff !important; }
button.settingsbtn.on { background: rgba(91,141,239,0.16) !important; color: #fff !important;
  box-shadow: inset 3px 0 0 #5b8def !important; }
button.chip { background: #16181c !important; border: 1px solid #24272c !important;
  color: #c3cde8 !important; border-radius: 999px !important; min-width: 0 !important;
  padding: 6px 14px !important; flex: 0 0 auto !important; }
button.chip:hover { border-color: #5b8def !important; }
button.chip.on { background: #5b8def !important; border-color: #5b8def !important;
  color: #0b0c0f !important; }
.chips { flex-wrap: wrap !important; gap: 8px !important; }
button.tabbtn { background: transparent !important; border: 1px solid #24272c !important;
  color: #aab1c2 !important; border-radius: 999px !important; min-width: 0 !important;
  padding: 5px 14px !important; flex: 0 0 auto !important; }
button.tabbtn.on { background: rgba(91,141,239,0.2) !important; border-color: #5b8def !important;
  color: #fff !important; }
button.export { background: #16181c !important; border: 1px solid #24272c !important;
  color: #c3cde8 !important; border-radius: 8px !important; min-width: 0 !important;
  flex: 0 0 auto !important; }
.reshead { align-items: center !important; flex-wrap: nowrap !important; }
.examples label { background: transparent !important; border: 0 !important;
  border-radius: 8px !important; padding: 8px 10px !important; color: #b8bfd0 !important;
  gap: 10px !important;
  display: flex !important; align-items: center !important; }
.examples label.selected { background: rgba(91,141,239,0.14) !important; color: #fff !important; }
.examples input { position: absolute !important; opacity: 0 !important; width: 1px !important;
  height: 1px !important; margin: 0 !important; }
.examples label { position: relative; }
.examples label:focus-within { outline: 2px solid var(--accent,#5b8def) !important; }
.examples label::before { content: ""; width: 9px; height: 9px; border-radius: 50%;
  background: var(--dot); flex: 0 0 9px; }
.examples label:nth-of-type(1) { --dot: #e8c547; }
.examples label:nth-of-type(2) { --dot: #ef6b6b; }
.examples label:nth-of-type(3) { --dot: #4cc38a; }
.examples label:nth-of-type(4) { --dot: #8fa3c0; }
.examples .wrap { gap: 2px !important; }
.scorematrix { display: none; }
.scorematrix table, .scorematrix thead, .scorematrix tbody, .scorematrix tr, .scorematrix th,
.scorematrix td { border: 0 !important; box-shadow: none !important; outline: 0 !important; }
.scorematrix tbody tr + tr td { border-top: 1px solid var(--line,#24272c) !important; }
#res-panel[data-tab=evidence] .sec-claims, #res-panel[data-tab=scores] .sec-evidence {
  display: none !important; }
#res-panel[data-tab=scores] .claim-card { display: none !important; }
#res-panel[data-tab=scores] .scorematrix { display: block; }
.run .chipline span { background: #1d2024; border-radius: 6px; padding: 3px 9px;
  margin: 0 6px 6px 0; display: inline-block; font-size: 12px; color: #aab1c2; }
.rail { display: none !important; background: #0b0c0f !important; border-right: 1px solid #1d2024 !important;
  min-width: 56px !important; max-width: 56px !important; padding: 14px 0 !important;
  align-items: center !important; gap: 10px !important; }
.shell.side-collapsed .rail { display: flex !important; }
.railtop { flex-direction: column !important; align-items: center !important; gap: 8px !important;
  flex-wrap: nowrap !important; }
button.railbtn { background: transparent !important; border: 0 !important; color: #9a9ea8 !important;
  width: 38px !important; min-width: 38px !important; height: 38px !important; padding: 0 !important;
  border-radius: 10px !important; font-size: 17px !important; box-shadow: none !important;
  flex: 0 0 auto !important; }
button.railbtn:hover { background: rgba(255,255,255,0.07) !important; color: #fff !important; }
button.railbtn.round { border: 1px solid #2b2e34 !important; border-radius: 50% !important; }
button.railbtn.dot { font-size: 20px !important; }
button.railbtn.dot0 { color: #e8c547 !important; } button.railbtn.dot1 { color: #ef6b6b !important; }
button.railbtn.dot2 { color: #4cc38a !important; } button.railbtn.dot3 { color: #8f96a3 !important; }
button.railbottom { margin-top: auto !important; }
.shell.side-collapsed .mid { padding: 20px 70px !important; }
.card label:has(input[type=checkbox]) > span { text-transform: none !important; letter-spacing: 0 !important;
  color: #b0b4bd !important; }
.answer-card .editbtn { display: none !important; }
.answer-card:has(.rep-answer p) .editbtn { display: inline-flex !important; align-self: flex-start;
  background: transparent !important; border: 0 !important; color: #9a9ea8 !important;
  padding: 2px 4px !important; box-shadow: none !important; min-width: 0 !important; }
.answer-card:has(.rep-answer p):not(.editing) .ans-text { display: none !important; }
.answer-card:has(.rep-answer p):not(.editing)::before { content: "उत्तर (ANSWER TO CHECK)";
  color: #9a9ea8; font-size: 12px; letter-spacing: .06em; padding: 0 2px; }
.answer-card.editing .rep-answer { display: none !important; }
.rep-answer > div { background: #0f1013 !important; border: 1px solid #26292f !important;
  border-radius: 10px !important; box-shadow: none !important; }
.rep-answer p { font-size: 1.05em !important; }
@media (max-width: 900px) {
  .shell, .shell.side-collapsed { flex-direction: column !important; height: auto !important;
    overflow: visible !important; }
  .side, .res, .mid, .rail { height: auto !important; max-height: none !important;
    width: 100% !important; min-width: 0 !important; max-width: none !important;
    flex: 0 0 auto !important; overflow: visible !important; box-shadow: none !important; }
  .shell .rail, .shell.side-collapsed .rail { display: none !important; }
  .shell.side-collapsed .side { display: flex !important; }
  .mid, .shell.side-collapsed .mid { padding: 14px 16px !important; }
  .res { padding: 16px !important; }
  .side button.sidetoggle { display: none !important; }
}
"""  # noqa: E501


# The page-level scroll lock cannot live in ``css``: Gradio prefixes every rule inside an
# ``@media`` block with its container, so an ``html``/``body`` selector there never matches and a
# phone could not scroll. A plain <style> in the head is left as written.
PAGE_SCROLL_CSS = (
    "@media (min-width: 901px) { html, body, .gradio-container "
    "{ overflow: hidden !important; } }"
    "@media (max-width: 900px) { html, body, .gradio-container "
    "{ overflow: auto !important; height: auto !important; } }"
)


def tab_js(name: str) -> str:
    return (
        "() => { const p = document.getElementById('res-panel'); "
        f"p.dataset.tab = '{name}'; "
        "document.querySelectorAll('.tabbtn').forEach(b => b.classList.remove('on')); "
        f"document.getElementById('tab-{name}').classList.add('on'); "
        "document.querySelectorAll('.tabbtn').forEach("
        "b => b.setAttribute('aria-pressed', b.classList.contains('on'))); }"
    )


EXPORT_JS = """() => {
  const take = s => Array.from(document.querySelectorAll(s)).map(e => {
    const c = e.cloneNode(true);
    c.querySelectorAll('.rep-q').forEach(n => n.remove());
    return c.innerHTML;
  }).join('');
  const esc = t => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  // the question the shown result was made for (not whatever the question box holds now)
  const rq = document.querySelector('.rep-answer .rep-q');
  // only a finished check carries it: nothing is exported before a check, while one runs or
  // after one fails, so a downloaded report is always a complete result
  if (!rq) {
    const btn = document.querySelector('button.export');
    if (btn && !btn.dataset.label) {
      btn.dataset.label = btn.textContent;
      btn.textContent = 'Finish a check first';
      setTimeout(() => { btn.textContent = btn.dataset.label; delete btn.dataset.label; }, 2000);
    }
    return;
  }
  const question = rq.textContent;
  // the provenance note describes the checked examples, so only an example's report gets it
  const isExample = !!document.querySelector('.examples label.selected');
  const note = isExample ? document.querySelector('.datanote') : null;
  const small = 'color:#9a9ea8;font-size:12px;letter-spacing:.06em;text-transform:uppercase';
  const html = '<!doctype html><meta charset="utf-8"><title>IndicRAG-Hallu report</title>' +
    '<body style="background:#0e0f12;color:#e4e6ea;font-family:sans-serif;max-width:780px;' +
    'margin:24px auto;padding:0 16px"><h2 style="font-weight:600">IndicRAG-Hallu report</h2>' +
    (note ? '<p style="border-left:3px solid #e8c547;padding-left:10px;color:#9a9ea8;' +
      'font-size:13px">' + esc(note.innerText) + '</p>' :
      '<p style="color:#9a9ea8;font-size:13px">Live check of the question and answer typed ' +
      'or generated in the demo; not one of the checked examples.</p>') +
    (question ? '<div style="' + small + '">Question</div>' +
      '<p style="font-size:17px;margin:4px 0 18px">' + esc(question) + '</p>' : '') +
    take('.rep-answer') + take('.rep-part') + '</body>';
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([html], {type: 'text/html'}));
  a.download = 'indicrag-hallu-report.html';
  a.click();
}"""


# Gradio's own Settings panel (theme, language, run history) opens from the footer link, which the
# page hides; the sidebar button clicks it, or opens the same view by URL if it is not there.
SETTINGS_JS = """() => {
  const b = document.querySelector('footer .settings, footer button.settings');
  if (b) { b.click();
    setTimeout(() => { let m = 'light';
      try { m = localStorage.getItem('theme') || 'light'; } catch (e) {}
      window.markTheme && window.markTheme(m);
      // on a phone the page is one column, so Settings takes the whole width (a CSS rule
      // for this inside the media query is not applied to Gradio's panel)
      const w = document.querySelector('.api-docs-wrap');
      if (w && window.innerWidth <= 900) {
        w.style.setProperty('left', '0', 'important');
        w.style.setProperty('padding', '16px 14px 32px', 'important'); } }, 250);
  } else {
    const u = new URL(window.location.href); u.searchParams.set('view', 'settings');
    window.location.href = u.toString(); }
}"""


# The left sidebar closes to give the page the full width and opens again; the choice is kept in
# the browser (localStorage), so it survives a reload.
SIDEBAR_JS = """() => {
  const shell = document.querySelector('.shell');
  const on = shell.classList.toggle('side-collapsed');
  document.documentElement.style.setProperty('--side-w', on ? '56px' : '250px');
  try { localStorage.setItem('sideCollapsed', on ? '1' : '0'); } catch (e) {}
  setTimeout(() => window.dispatchEvent(new Event('resize')), 60);  // let text boxes re-fit
}"""
SIDEBAR_RESTORE_JS = """() => {
  try { if (localStorage.getItem('sideCollapsed') === '1') {
    document.querySelector('.shell').classList.add('side-collapsed');
    document.documentElement.style.setProperty('--side-w', '56px'); } } catch (e) {}
  const mark = () => { const b = document.querySelector('button.settingsbtn');
    if (b) b.classList.toggle('on', !!document.querySelector('.api-docs-wrap')); };
  new MutationObserver(mark).observe(document.body, {childList: true, subtree: true});
  // the rail's buttons show only an icon, so they are named for screen readers and on hover
  const name = (s, text) => { const b = document.querySelector(s);
    if (b) { b.setAttribute('aria-label', text); b.title = text; } };
  name('button.logobtn', 'Open the sidebar'); name('button.sidetoggle', 'Close the sidebar');
  name('.rail button.round', 'New check');
  const names = [...document.querySelectorAll('.examples label')].map(l => l.textContent.trim());
  names.forEach((n, i) => name('button.dot' + i, 'Example: ' + n));
  const icons = [...document.querySelectorAll('.rail button.railbtn')].filter(
    b => !b.matches('.logobtn, .round, .dot'));
  ['How it works', 'Legend', 'Settings'].forEach((t, i) => { if (icons[i]) {
    icons[i].setAttribute('aria-label', t); icons[i].title = t; } });
  document.querySelectorAll('.tabbtn').forEach(
    b => b.setAttribute('aria-pressed', b.classList.contains('on')));
}"""


LOGO = (
    '<svg viewBox="0 0 64 64" aria-label="IndicRAG-Hallu"><g stroke="#e4e6ea" stroke-width="6" '
    'stroke-linecap="round">'
    + "".join(
        f'<line x1="32" y1="5" x2="32" y2="20" transform="rotate({a} 32 32)"/>'
        for a in range(0, 360, 72)
    )
    + '</g><circle cx="32" cy="32" r="8.5" fill="#4cc38a"/></svg>'
)  # five rays converge on one claim


LOGO_URI = "data:image/svg+xml," + quote(
    LOGO.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ')
)
ICON_URI = "data:image/svg+xml," + quote((Path(__file__).with_name("logo.svg")).read_text("utf-8"))
LOGO_CSS = (
    "button.logobtn { width: 44px !important; min-width: 44px !important; height: 44px !important;"
    f" background: url('{LOGO_URI}') center / 32px no-repeat !important; cursor: pointer; }}\n"
    "button.logobtn:hover { background-color: rgba(255,255,255,0.07) !important; }\n"
)

LIGHT_LOGO_URI = "data:image/svg+xml," + quote(
    LOGO.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ').replace("#e4e6ea", "#2a2d3a")
)
LIGHT_CSS = (
    """
.shell.light { --card: #fff; --line: #e6e5ef; --ink: #1f2330; --muted: #6b7080; --track: #e8e7f0;
  --faint: rgba(0,0,0,0.04); --gold: #b8892f; --accent: #4f58c9; --ring: #58a68a;
  --v-sup: #3f9a72; --v-uns: #d86b6b; --v-con: #cf9338;
  --v-sup-bg: rgba(76,195,138,0.2); --v-uns-bg: rgba(239,107,107,0.14);
  --v-con-bg: rgba(240,160,80,0.18);
  --v-sup-tx: #2e8a63; --v-uns-tx: #c25555; --v-con-tx: #a8741f;
  --gold-bg: rgba(200,150,30,0.14); --gold-bg2: rgba(232,197,71,0.3);
  --acc-bg: rgba(90,100,210,0.1); --acc-tx: #4f58c9;
  --card-shadow: 0 2px 12px rgba(50,50,100,0.07);
  --body-text-color: #1f2330; --body-text-color-subdued: #6b7080;
  --input-background-fill: #f6f6fa; --input-border-color: #e6e5ef;
  --block-label-text-color: #6b7080; --block-title-text-color: #6b7080;
  --checkbox-background-color: #fff; --checkbox-border-color: #c9c8d8;
  --border-color-primary: #e6e5ef; --background-fill-secondary: #fff;
  --button-primary-background-fill: #5b57d6; --button-primary-background-fill-hover: #6c68e0;
  --button-primary-text-color: #fff;
  background: linear-gradient(135deg, #f4f3fb 0%, #fbfbfe 55%, #f6f7fc 100%) !important;
  color: #1f2330; }
.shell.light .side, .shell.light .rail { background: #f7f6fb !important;
  border-right: 1px solid #eae9f2 !important; box-shadow: none !important; }
.shell.light .res { background: radial-gradient(520px 170px at 20% 0, rgba(110,200,160,0.16),
  transparent 70%), #fff !important; border-left: 1px solid #dddcea !important;
  border-top-left-radius: 22px; box-shadow: -4px 0 24px rgba(60,60,120,0.05) !important; }
.shell.light h1, .shell.light h2, .shell.light h3,
.shell.light .brand { color: #1f2330 !important; }
.shell.light .prose, .shell.light .prose * { color: #5d6272; }
.shell.light .prose strong { color: #1f2330; }
.shell.light .lab { color: #6b7080; }
.shell.light .card { background: #fff !important; border: 1px solid #e6e5ef !important;
  box-shadow: 0 2px 12px rgba(50,50,100,0.07) !important; }
.shell.light .card label > span, .shell.light .card .block-title { color: #6b7080 !important; }
.shell.light .card label:has(input[type=checkbox]) > span { color: #3a3f50 !important; }
.shell.light textarea, .shell.light input[type=text] { color: #1f2330 !important;
  background: #f6f6fa !important; border: 1px solid #e6e5ef !important; }
.shell.light .rep-answer > div { background: #f6f6fa !important;
  border: 1px solid #e6e5ef !important; }
.shell.light .answer-card:has(.rep-answer p):not(.editing)::before { color: #6b7080; }
.shell.light .answer-card .editbtn, .shell.light .answer-card:has(.rep-answer p) .editbtn {
  color: #6b7080 !important; }
.shell.light button.primary { background: #5b57d6 !important; color: #fff !important; }
.shell.light button.primary:hover { background: #6c68e0 !important; }
.shell.light button.newcheck { border-color: #5b57d6 !important; color: #5b57d6 !important; }
.shell.light button.chip, .shell.light button.export { background: #fff !important;
  border: 1px solid #e1e0ec !important; color: #3a3f50 !important; }
.shell.light button.chip:hover { border-color: #5b57d6 !important; }
.shell.light button.chip.on { background: #5b52d6 !important; border-color: #5b52d6 !important;
  color: #fff !important; }
.shell.light button.tabbtn { background: #fff !important; border: 1px solid #dddcea !important;
  color: #3a3f50 !important; }
.shell.light button.tabbtn.on { background: #eceafc !important; border-color: #b9b5ef !important;
  color: #4a44c4 !important; }
.shell.light .examples label { color: #3a3f50 !important; }
.shell.light .examples label.selected { background: #ecebfa !important; color: #1f2330 !important; }
.shell.light button.sidetoggle { border-color: #dddcea !important; color: #5d6272 !important; }
.shell.light button.sidetoggle:hover { color: #1f2330 !important; }
.shell.light button.settingsbtn { color: #5d6272 !important; }
.shell.light button.settingsbtn:hover, .shell.light button.settingsbtn.on {
  background: #eceaf8 !important; color: #1f2330 !important; box-shadow: none !important; }
.shell.light button.railbtn { color: #6b7080 !important; }
.shell.light button.railbtn:hover { background: #eceaf8 !important; color: #1f2330 !important; }
.shell.light button.railbtn.round { border-color: #dddcea !important; }
.shell.light button.railbtn.dot0 { color: #e8b84a !important; }
.shell.light button.railbtn.dot1 { color: #ef7b7b !important; }
.shell.light button.railbtn.dot2 { color: #52b98c !important; }
.shell.light button.railbtn.dot3 { color: #9aa0b4 !important; }
.shell.light .howit div { color: #3a3f50 !important; }
.shell.light .howit div span { color: #4f58c9 !important; border-color: #cfcee0 !important; }
.shell.light .side, .shell.light .res, .shell.light .mid { scrollbar-color: #cfcee0 transparent; }
.shell.light .run .chipline span { background: #efeff5; color: #5d6272; }
.shell.light .logo svg g { stroke: #2a2d3a !important; }
.shell.light button.logobtn { background-image: url('"""
    + LIGHT_LOGO_URI
    + """') !important; }
.shell.light button.logobtn:hover { background-color: #eceaf8 !important; }
"""
)


LIGHT_VARS = json.dumps(
    {
        "--s-bg": "#fbfbfe",
        "--s-glow": "rgba(110,200,160,0.16)",
        "--s-card": "#fff",
        "--s-line": "#e6e5ef",
        "--s-ink": "#1f2330",
        "--s-muted": "#6b7080",
        "--s-input": "#f6f6fa",
        "--s-btnink": "#3a3f50",
        "--s-acctx": "#4f58c9",
        "--s-url": "#b8892f",
        "--s-sel": "rgba(91,87,214,0.14)",
        "--s-accent": "#5b57d6",
        "--s-selink": "#4a44c4",
        "--s-shadow": "0 2px 12px rgba(50,50,100,0.07)",
        "--s-scroll": "#cfcee0",
        "--body-text-color": "#1f2330",
        "--body-text-color-subdued": "#6b7080",
        "--border-color-primary": "#e6e5ef",
        "--neutral-400": "#6b7080",
        "--neutral-500": "#6b7080",
    }
)
# The theme (Light / Dark / System) is chosen on the Settings page, with Gradio's own buttons.
APPLY_THEME = (
    "const LV = " + LIGHT_VARS + ";"
    "const applyTheme = (mode) => {"
    " const light = mode === 'light' || (mode === 'system' &&"
    "   window.matchMedia('(prefers-color-scheme: light)').matches);"
    " document.querySelector('.shell').classList.toggle('light', light);"
    " const r = document.documentElement.style; r.colorScheme = light ? 'light' : 'dark';"
    " for (const [k, v] of Object.entries(LV)) {"
    "   if (light) { r.setProperty(k, v); } else { r.removeProperty(k); } }"
    " try { localStorage.setItem('theme', mode); } catch (e) {} };"
)
THEME_RESTORE_JS = (
    "() => {"
    + APPLY_THEME
    + """
  let mode = 'light';
  try { mode = localStorage.getItem('theme') || 'light'; } catch (e) {}
  applyTheme(mode);
  window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => {
    try { if (localStorage.getItem('theme') === 'system') applyTheme('system'); } catch (e) {} });
  window.markTheme = (m) => document.querySelectorAll('.api-docs-wrap .theme-button').forEach(
    x => { const on = x.textContent.toLowerCase().includes(m);
      x.classList.toggle('current-theme', on); x.classList.toggle('inactive-theme', !on); });
  document.addEventListener('click', (e) => {
    const b = e.target.closest('.api-docs-wrap .theme-button');
    if (!b) return;
    const t = b.textContent.toLowerCase();
    const m = ['light', 'dark', 'system'].find(k => t.includes(k)) || '';
    if (!m) return;
    e.preventDefault(); e.stopPropagation();   // stay on the Settings page (Gradio would reload)
    applyTheme(m); window.markTheme(m);
  }, true);
  const sync = () => {
    const sel = [...document.querySelectorAll('.examples label')].findIndex(
      l => l.classList.contains('selected'));
    document.querySelectorAll('button.chip').forEach((b, i) =>
      b.classList.toggle('on', i === sel));
  };
  sync(); setInterval(sync, 400);
}"""
)


def go_js(selector: str) -> str:
    """Opens the sidebar if it is closed, then scrolls to ``selector`` inside it."""
    return (
        "() => { const sh = document.querySelector('.shell');"
        " if (sh.classList.contains('side-collapsed')) {"
        " sh.classList.remove('side-collapsed');"
        " document.documentElement.style.setProperty('--side-w', '250px');"
        " try { localStorage.setItem('sideCollapsed', '0'); } catch (e) {} }"
        f" setTimeout(() => {{ const t = document.querySelector('{selector}');"
        " if (t) t.scrollIntoView({behavior: 'smooth', block: 'center'}); }, 120); }"
    )


EDIT_JS = """() => {
  const c = document.querySelector('.answer-card');
  const ta = c.querySelector('textarea');
  const b = c.querySelector('.editbtn');
  if (c.classList.contains('editing')) {
    // cancel: back to the answer that was checked, so the shown result and the box agree
    if (ta.dataset.orig !== undefined && ta.value !== ta.dataset.orig) {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')
        .set.call(ta, ta.dataset.orig);
      ta.dispatchEvent(new Event('input', {bubbles: true}));
    }
    c.classList.remove('editing');
    if (b) b.textContent = '✎ Edit answer';
  } else {
    ta.dataset.orig = ta.value;
    c.classList.add('editing');
    if (b) b.textContent = '↩ Cancel edit';
  }
  setTimeout(() => window.dispatchEvent(new Event('resize')), 60);
}"""


LEAVE_EDIT_JS = """() => {
  const c = document.querySelector('.answer-card');
  if (!c) return;
  c.classList.remove('editing');
  const b = c.querySelector('.editbtn');
  if (b) b.textContent = '✎ Edit answer';
}"""


# a check that is rejected (no question, or no answer and no Generate) keeps edit mode, so the
# draft in the editor stays in view
LEAVE_EDIT_IF_VALID_JS = """() => {
  const q = document.querySelector('.mid .card textarea');
  const c = document.querySelector('.answer-card');
  const a = c && c.querySelector('textarea');
  const g = c && c.querySelector('input[type=checkbox]');
  if (!q || !q.value.trim() || !((a && a.value.trim()) || (g && g.checked))) return;
  c.classList.remove('editing');
  const b = c.querySelector('.editbtn');
  if (b) b.textContent = '✎ Edit answer';
}"""


def short_label(label: str) -> str:
    """The example's short name for the sidebar: ``"2. Changed number caught by the typed
    check"`` -> ``"Changed number caught"``."""
    name = re.sub(r"^\d+\.\s*", "", label).split(":")[0]
    return name.replace(" by the typed check", "")


def chip_word(label: str) -> str:
    """One word for an example chip, from the example's own label (so a regenerated
    ``examples.json`` in another order still gets the right names): ``"Changed date caught by
    the typed check"`` -> ``Date``; ``"A miss (limitation)"`` -> ``Limitation``; ``"Faithful
    answer: every claim supported"`` -> ``Faithful``."""
    name = short_label(label)
    changed = re.match(r"changed (\w+)", name, re.I)
    paren = re.search(r"\(([^)]+)\)", name)
    word = changed.group(1) if changed else paren.group(1) if paren else (name.split() or [name])[0]
    return word[:1].upper() + word[1:]


def chip_name(i: int, label: str) -> str:
    return f"{i + 1} – {chip_word(label)}"


def pipeline_steps() -> str:
    steps = [
        "Retrieve top-3",
        "Split claims",
        "Score vs evidence",
        "Check numbers",
        "Decide verdict",
    ]
    return "".join(
        '<div style="display:flex;gap:10px;align-items:center;color:#aab1c2;font-size:13px;'
        'padding:5px 0"><span style="width:20px;height:20px;border-radius:50%;'
        "border:1px solid #2b2e34;display:grid;place-items:center;font-size:11px;"
        f'color:#8fb0ff">{i}</span>{s}</div>'
        for i, s in enumerate(steps, 1)
    )


def label(text: str) -> str:
    return f'<div class="lab">{escape(text)}</div>'


def footer() -> str:
    t = thresholds()
    th = f"entail {t.entail:.2f} · contradict {t.contradict:.2f}" if t else "default thresholds"
    return (
        '<div style="border-top:1px solid var(--line,#1d2024);padding-top:12px;margin-top:24px;'
        'color:var(--muted,#9a9ea8);font-size:12px;line-height:1.7">'
        '<b style="color:var(--ink,#e4e6ea)">Language</b> Hindi · IndicQA<br>'
        f"Thresholds {th}<br>We check the evidence, not the world.</div>"
    )


def last_run(seconds: dict[str, float] | None = None, commit: str | None = None) -> str:
    """The "Last run" box: each stage's time for a live check, or the commit a checked example
    came from; before anything was checked it says so."""
    chips = []
    if seconds:
        if "wait" in seconds:  # only after a check was stopped
            chips.append(f"wait {seconds['wait']:.1f} s")
        for k in ("load", "retrieve", "generate", "check"):
            chips.append(f"{k} {seconds[k]:.1f} s" if k in seconds else f"{k} —")
    if commit:
        chips.append(f"commit {commit}")
    body = "".join(f"<span>{escape(c)}</span>" for c in chips) or (
        "<span>nothing checked yet</span>"
    )
    return (
        '<div class="run"><div class="lab" style="margin-top:0">Last run</div>'
        f'<div class="chipline">{body}</div></div>'
    )


def example_run() -> str:
    commit = str(SOURCE.get("git_commit") or "")[:7] or None
    return last_run(None, commit)


START = initial()

with gr.Blocks(title="IndicRAG-Hallu demo") as demo:
    with gr.Row(elem_classes="shell light", equal_height=False):
        with gr.Column(scale=0, min_width=56, elem_classes="rail"):
            with gr.Row(elem_classes="railtop"):
                open_side = gr.Button("", elem_classes="railbtn logobtn", size="sm")
            new_r = gr.Button("＋", elem_classes="railbtn round", size="sm")
            dots = [
                gr.Button("●", elem_classes=f"railbtn dot dot{i}", size="sm")
                for i in range(len(LABELS))
            ]
            info_r = gr.Button("ⓘ", elem_classes="railbtn", size="sm")
            legend_r = gr.Button("⚑", elem_classes="railbtn", size="sm")
            settings_r = gr.Button("⚙", elem_classes="railbtn railbottom", size="sm")
        with gr.Column(scale=0, min_width=250, elem_classes="side"):
            with gr.Row(elem_classes="sidehead"):
                gr.HTML(f'<div class="brand"><div class="logo">{LOGO}</div>IndicRAG-Hallu</div>')
                close_side = gr.Button("«", elem_classes="sidetoggle", size="sm")
            new = gr.Button("＋ New check", elem_classes="newcheck")
            gr.HTML(label("Checked examples"))
            pick = gr.Radio(
                [(short_label(x), x) for x in LABELS],
                show_label=False,
                value=START[0],
                elem_classes="examples",
            )
            note = gr.Markdown(START[3])
            gr.HTML('<div class="howit">' + label("How it works") + pipeline_steps() + "</div>")
            gr.HTML('<div class="legendbox">' + label("Legend") + render_legend() + "</div>")
            gr.HTML(footer())
            settings = gr.Button("⚙  Settings", elem_classes="settingsbtn")
        with gr.Column(scale=3, elem_classes="mid"):
            gr.Markdown("## IndicRAG-Hallu")
            gr.Markdown(
                "Ask a question, paste or generate an answer, and see which parts of the answer "
                "the **retrieved evidence** supports."
            )
            with gr.Column(elem_classes="card"):
                q = gr.Textbox(label="प्रश्न (question)", lines=2, value=START[1])
            with gr.Column(elem_classes="card answer-card"):
                a = gr.Textbox(
                    label="उत्तर (answer to check)", lines=3, value=START[2], elem_classes="ans-text"
                )
                out_answer = gr.HTML(START[5], elem_classes="rep-answer")
                edit = gr.Button("✎ Edit answer", elem_classes="editbtn", size="sm")
                g = gr.Checkbox(
                    label="Generate the answer with the local LLM (1–4 min more on CPU)"
                )
                btn = gr.Button("Check · live, ~20 s on CPU", variant="primary")
            gr.HTML(label("Try an example"))
            with gr.Row(elem_classes="chips"):
                chips = [
                    gr.Button(chip_name(i, x), elem_classes="chip", size="sm")
                    for i, x in enumerate(LABELS)
                ]
            with gr.Column(elem_classes="card"):
                out_run = gr.HTML(START[8])
        with gr.Column(scale=2, min_width=470, elem_classes="res", elem_id="res-panel"):
            with gr.Row(elem_classes="reshead"):
                gr.Markdown("### Result")
                export = gr.Button("Export report", elem_classes="export", size="sm")
            with gr.Row(elem_classes="chips"):
                tabs = {
                    "claims": gr.Button("Claims", elem_id="tab-claims", elem_classes="tabbtn on"),
                    "evidence": gr.Button(
                        "Evidence", elem_id="tab-evidence", elem_classes="tabbtn"
                    ),
                    "scores": gr.Button("Scores", elem_id="tab-scores", elem_classes="tabbtn"),
                }
            gr.Markdown(source_note(), elem_classes="datanote")
            out_summary = gr.HTML(START[4], elem_classes="rep-part")
            with gr.Column(elem_classes="sec-claims"):
                gr.HTML(label("Claims"))
                out_claims = gr.HTML(START[6], elem_classes="rep-part")
            with gr.Column(elem_classes="sec-evidence"):
                gr.HTML(label("Retrieved evidence"))
                out_passages = gr.HTML(START[7], elem_classes="rep-part")
    outputs = [out_summary, out_answer, out_claims, out_passages, out_run]

    def leave_edit(event):
        """A new result is shown, so the answer card leaves edit mode."""
        return event.then(None, None, None, js=LEAVE_EDIT_JS)

    checking = btn.click(check, [q, a, g], [*outputs, a, pick, note])
    # only after a finished check: a rejected one keeps the draft and the answer to go back to
    checking.success(None, None, None, js=LEAVE_EDIT_JS)
    # choosing an example or New check stops a running check, so its later stages cannot land
    # on top of what was chosen
    stop = [checking]
    btn.click(None, None, None, js=LEAVE_EDIT_IF_VALID_JS)
    leave_edit(pick.input(open_example, [pick], [q, a, note, *outputs], cancels=stop))
    for i, chip in enumerate(chips):
        leave_edit(chip.click(partial(choose, i), None, [pick, q, a, note, *outputs], cancels=stop))
    leave_edit(new.click(new_check, None, [pick, q, a, note, *outputs], cancels=stop))
    for name, tab in tabs.items():
        tab.click(None, None, None, js=tab_js(name))
    export.click(None, None, None, js=EXPORT_JS)
    settings.click(None, None, None, js=SETTINGS_JS)
    close_side.click(None, None, None, js=SIDEBAR_JS)
    open_side.click(None, None, None, js=SIDEBAR_JS)
    edit.click(None, None, None, js=EDIT_JS)
    leave_edit(new_r.click(new_check, None, [pick, q, a, note, *outputs], cancels=stop))
    for i, dot in enumerate(dots):
        leave_edit(dot.click(partial(choose, i), None, [pick, q, a, note, *outputs], cancels=stop))
    info_r.click(None, None, None, js=go_js(".howit"))
    legend_r.click(None, None, None, js=go_js(".legendbox"))
    settings_r.click(None, None, None, js=SETTINGS_JS)
    demo.load(None, None, None, js=SIDEBAR_RESTORE_JS)
    demo.load(None, None, None, js=THEME_RESTORE_JS)


def preload() -> float:
    """Builds the retrieval index, loads the NLI model and the question encoder now, so the
    first check is not slower than the rest. Returns the seconds it took.

    Building the index can be served from the passage-embedding cache without touching the
    encoder, so the encoder is warmed up explicitly (a cached warm-up question would skip
    it too)."""
    t0 = time.perf_counter()
    retriever, _ = pipeline()
    retriever.embedder.warm_up()
    return time.perf_counter() - t0


if __name__ == "__main__":
    if os.environ.get("DEMO_PRELOAD", "1") != "0":  # DEMO_PRELOAD=0 starts instantly
        print(f"Models ready in {preload():.0f} s", flush=True)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        theme=THEME,
        css=(CSS + LOGO_CSS + LIGHT_CSS).replace("SERIF_STACK", SERIF).replace("SANS_STACK", SANS),
        head=f'<link rel="icon" type="image/svg+xml" href="{ICON_URI}">'
        f"<style>{PAGE_SCROLL_CSS}</style>",
        favicon_path=str(Path(__file__).with_name("logo.svg")),
    )
