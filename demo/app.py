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
import time
from functools import lru_cache
from html import escape
from pathlib import Path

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
    return (
        render_summary(record),
        render_answer(record),
        render_claim_cards(record),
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


def run_with_ticker(fn, show, label: str):
    """Runs ``fn`` in a worker thread and yields ``show(f"{label}… N s")`` about once a second
    until it finishes, so the page's clock keeps moving through a slow stage. Returns ``fn``'s
    result (use ``result = yield from run_with_ticker(...)``); an exception in ``fn`` is
    raised here."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn)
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


def check(question: str, answer: str, generate: bool):
    """Runs the check in stages and yields after each, so the page fills in as results
    arrive: the retrieved passages, then the answer (typed or generated), then the verdicts.
    While a slow stage runs (loading, generating, checking) the status line counts its
    seconds; at the end the result says how long the whole check took. Gradio treats a
    generator as a streaming handler."""
    question = (question or "").strip()
    if not question:
        raise gr.Error("प्रश्न लिखें / enter a question")
    seconds: dict[str, float] = {}
    notes: dict[str, str] = {}
    t_all = time.perf_counter()

    def view(message: str, answer_html: str = "", passages_html: str = ""):
        total = time.perf_counter() - t_all
        return status(f"{message} · total {total:.0f} s"), answer_html, "", passages_html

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
    yield view(f"Answer ready{spent}", render_plain_answer(answer.strip()), passages_html)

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
    yield timing_line(seconds, notes) + summary, shown_answer, claims, passages


SOURCE, CHECKED = load_examples()
LABELS = [f"{i}. {e['label']}" for i, e in enumerate(CHECKED, 1)]


def open_example(label: str):
    if not label:
        raise gr.Error("choose an example")
    e = CHECKED[LABELS.index(label)]
    r = e["record"]
    note = f"**{e['label']}.** {e['note']}"
    return (r.question, r.answer, note, *show(r))


def initial() -> list:
    """Starting values: checked example ``DEMO_EXAMPLE`` (1-based) when set, so the page
    opens with it already shown (presentations, screenshots); otherwise empty."""
    n = os.environ.get("DEMO_EXAMPLE", "")
    if not n.isdigit() or not 1 <= int(n) <= len(LABELS):
        return [None] + [""] * 7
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


START = initial()

FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,600;1,500'
    "&family=DM+Sans:wght@400;500;700&family=JetBrains+Mono:wght@400;500"
    '&family=Noto+Sans+Devanagari:wght@400;500;700&display=swap" rel="stylesheet">'
)
THEME = gr.themes.Base(
    primary_hue="indigo",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("DM Sans"), "Noto Sans Devanagari", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
)
_DARK = {
    "body_background_fill": "#0f1319",
    "body_text_color": "#d3d8e2",
    "body_text_color_subdued": "#8590a2",
    "block_background_fill": "transparent",
    "block_border_width": "0px",
    "block_label_background_fill": "transparent",
    "block_label_text_color": "#8590a2",
    "block_title_text_color": "#8590a2",
    "input_background_fill": "#0f1319",
    "input_background_fill_focus": "#0f1319",
    "input_border_color": "#262d39",
    "input_border_color_focus": "#6b7cb8",
    "input_shadow": "none",
    "button_primary_background_fill": "#6b7cb8",
    "button_primary_background_fill_hover": "#7a8ac6",
    "button_primary_text_color": "#f2f4fa",
    "border_color_primary": "#262d39",
    "background_fill_secondary": "#151a22",
    "checkbox_background_color": "#0f1319",
    "checkbox_label_background_fill": "transparent",
    "checkbox_label_background_fill_selected": "rgba(107,124,184,0.14)",
    "checkbox_label_border_color": "#262d39",
    "checkbox_label_border_color_selected": "#6b7cb8",
    "checkbox_label_text_color": "#aab1c2",
}
THEME = THEME.set(**_DARK, **{f"{k}_dark": v for k, v in _DARK.items()})
CSS = """
body, gradio-app, .gradio-container { background: #0f1319 !important; }
.gradio-container { max-width: none !important; padding: 0 !important; }
.gradio-container .main, .gradio-container .fillable, .app { max-width: none !important;
  padding: 0 !important; }
.res { min-width: 460px !important; flex: 0 0 520px !important; }
.res .prose, .side .prose { overflow-wrap: anywhere; }
footer { display: none !important; }
.shell { gap: 0 !important; min-height: 100vh; flex-wrap: nowrap !important; }
.side { background: #0c1015 !important; border-right: 1px solid #262d39 !important;
  padding: 20px 16px !important; min-width: 250px !important; max-width: 280px !important; }
.mid { padding: 26px 34px !important; min-width: 0 !important; }
.res { background: #0c1015 !important; border-left: 1px solid #262d39 !important;
  padding: 20px 22px !important; min-width: 420px !important; max-width: 560px !important; }
h1, h2, h3 { font-family: 'Cormorant Garamond', serif !important; font-weight: 600 !important;
  color: #e6e9f0 !important; }
h1 { font-size: 22px !important; } h2 { font-size: 34px !important; line-height: 1.1 !important; }
h3 { font-size: 26px !important; }
.prose, .prose * { color: #aab1c2; } .prose strong { color: #e6e9f0; }
.lab { font-size: 10px; letter-spacing: .14em; text-transform: uppercase; color: #8590a2;
  margin: 16px 0 8px; }
.card { background: #151a22 !important; border: 1px solid #262d39 !important;
  border-radius: 8px !important; padding: 16px !important; }
.form, .card .block, .card fieldset, .card .wrap, .styler {
  background: transparent !important; border-color: transparent !important;
  box-shadow: none !important; }
.card label > span, .card .block-title { color: #8590a2 !important; }
textarea, input[type=text] { color: #d3d8e2 !important; font-size: 16px !important;
  background: #0f1319 !important; border: 1px solid #262d39 !important;
  border-radius: 6px !important; }
button.primary { white-space: nowrap !important; border-radius: 6px !important; }
"""


def pipeline_steps() -> str:
    steps = [
        "Retrieve top-3 passages",
        "Split the answer into claims",
        "Score each claim against the evidence",
        "Check numbers and dates",
        "Decide the verdict",
    ]
    return "".join(
        '<div style="display:flex;gap:10px;align-items:center;color:#8590a2;font-size:12px;'
        'padding:4px 0"><span style="width:18px;height:18px;border-radius:50%;'
        "border:1px solid #262d39;display:grid;place-items:center;font-size:10px;"
        f'color:#8f9bd0">{i}</span>{s}</div>'
        for i, s in enumerate(steps, 1)
    )


def label(text: str) -> str:
    return f'<div class="lab">{escape(text)}</div>'


with gr.Blocks(title="IndicRAG-Hallu demo") as demo:
    with gr.Row(elem_classes="shell", equal_height=False):
        with gr.Column(scale=0, min_width=250, elem_classes="side"):
            gr.Markdown("# IndicRAG-Hallu")
            gr.HTML(label("Checked examples"))
            pick = gr.Dropdown(LABELS, show_label=False, value=START[0])
            note = gr.Markdown(START[3])
            gr.HTML(label("How it works") + pipeline_steps())
            gr.HTML(label("Legend") + render_legend())
            gr.HTML(label("Corpus"))
            gr.Markdown("Hindi · IndicQA (Hindi Wikipedia) · M1 progress demo\n\n" + source_note())
        with gr.Column(scale=3, elem_classes="mid"):
            gr.Markdown("## Does the evidence actually say that?")
            gr.Markdown(
                "Ask a question, paste or generate an answer, and see which parts of it the "
                "**retrieved evidence** supports."
            )
            with gr.Group(elem_classes="card"):
                q = gr.Textbox(label="प्रश्न (question)", value=START[1])
                a = gr.Textbox(label="उत्तर (answer to check)", lines=3, value=START[2])
                g = gr.Checkbox(
                    label="Generate the answer with the local LLM (1–4 min more on CPU)"
                )
                btn = gr.Button("Check (live, ~20 s on CPU)", variant="primary")
            out_answer = gr.HTML(START[5])
        with gr.Column(scale=2, min_width=420, elem_classes="res"):
            gr.Markdown("### Result")
            out_summary = gr.HTML(START[4])
            gr.HTML(label("Claims"))
            out_claims = gr.HTML(START[6])
            gr.HTML(label("Retrieved evidence"))
            out_passages = gr.HTML(START[7])
    outputs = [out_summary, out_answer, out_claims, out_passages]
    btn.click(check, [q, a, g], outputs)
    pick.input(open_example, [pick], [q, a, note, *outputs])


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
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=THEME, css=CSS, head=FONTS)
