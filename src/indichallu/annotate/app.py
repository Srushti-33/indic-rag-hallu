"""T67 annotation tool (Gradio), run locally by one annotator at a time:

    python -m indichallu.annotate.app --items data/annotations/pilot-hi.jsonl --annotator a1

Items are schema records (natural generations, T68). The tool shows the question, the
passages [1]-[k] and the answer, never the detector's output (guidelines §2). Select a
span in the answer (or find it by text), choose its type and relation, add it; choose the
response label and save. In Docker (the page is then http://127.0.0.1:7861):

    docker compose run --rm -p 127.0.0.1:7861:7861 dev python -m indichallu.annotate.app \\
        --host 0.0.0.0 --items data/annotations/pilot-hi.jsonl --annotator a1

Saves go to ``<out>/<items stem>.<annotator>.jsonl``, append-only;
restarting resumes at the first unsaved item. All logic is in ``annotate/core.py``.

Use one browser tab at a time: tabs share the saves, but each keeps its own view. Items
are shown by their position in the file, not their record id, since an id made by an
earlier step could hint at how the answer was produced (guidelines §2).

The saved files are private until the release (gold test set, annotator data): keep them
under ``data/`` (gitignored) or the team's private storage, never in the public repo.
"""

from __future__ import annotations

import argparse
import functools
from html import escape
from pathlib import Path

from indichallu.annotate import core
from indichallu.data.schema import ResponseLabel, SpanType

NONE_TYPE = "none (other)"
TYPE_CHOICES = [t.value for t in SpanType] + [NONE_TYPE]
RESPONSE_CHOICES = [r.value for r in ResponseLabel]
ANSWER_READ_ONLY_JS = """() => {
    const makeReadOnly = () => {
        const answer = document.querySelector("#annotation-answer textarea");
        if (answer) answer.readOnly = true;
    };
    makeReadOnly();
    new MutationObserver(makeReadOnly).observe(document.body, {
        childList: true,
        subtree: true
    });
}"""


def _type_value(choice: str | None) -> str | None:
    if not choice:
        raise ValueError(f"choose the span's type, or '{NONE_TYPE}' (guidelines §5)")
    return None if choice == NONE_TYPE else SpanType(choice).value


def render_answer(answer: str, spans: list[dict]) -> str:
    """The answer with each span highlighted and numbered, all text HTML-escaped."""
    out, pos = [], 0
    for n, s in enumerate(spans, start=1):
        out.append(escape(answer[pos : s["start"]]))
        out.append(
            f'<mark title="{escape(str(s["type"] or "none"))}, {escape(s["relation"])}">'
            f"{escape(answer[s['start'] : s['end']])}<sup>{n}</sup></mark>"
        )
        pos = s["end"]
    out.append(escape(answer[pos:]))
    return f'<div style="white-space: pre-wrap; line-height: 1.8">{"".join(out)}</div>'


def render_spans(answer: str, spans: list[dict]) -> str:
    if not spans:
        return "_No spans._"
    rows = [
        f"{n}. «{escape(answer[s['start'] : s['end']])}» — {s['type'] or 'none'}, "
        f"{s['relation']} `[{s['start']}, {s['end']})`"
        for n, s in enumerate(spans, start=1)
    ]
    return "\n".join(rows)


class App:
    """The tool's state and actions; each method returns what the UI shows."""

    def __init__(self, items: list[core.Item], store: core.Store, annotator: str):
        if not items:
            raise ValueError("no items to annotate")
        self.items, self.store = items, store
        self.annotator = core.check_annotator(annotator)
        self.guidelines = core.guidelines_version()

    def item(self, idx: int) -> core.Item:
        return self.items[idx]

    def saved(self, idx: int) -> core.Annotation | None:
        """Return the last save if its sample, answer and passages still match.

        An incompatible save stays in the file, but the item counts as unsaved.
        """
        ann = self.store.latest.get(self.items[idx].id)
        if ann is None:
            return None
        try:
            core.check_against(ann, self.items[idx])
        except ValueError:
            return None
        return ann

    def stale(self, idx: int) -> bool:
        return self.items[idx].id in self.store.latest and self.saved(idx) is None

    def done(self) -> set[str]:
        """Ids of the items whose last save is still valid."""
        return {it.id for i, it in enumerate(self.items) if self.saved(i) is not None}

    def saved_state(self, idx: int) -> dict:
        """The editable state of an item: its last valid save, or empty."""
        ann = self.saved(idx)
        spans = []
        if ann and ann.labels:
            spans = [
                {
                    "start": s.start,
                    "end": s.end,
                    "type": s.type.value if s.type else None,
                    "relation": s.relation,
                }
                for s in ann.labels.spans
            ]
        return {
            "idx": idx,
            "spans": spans,
            "pending": None,
            "response": ann.labels.response.value if ann and ann.labels else None,
            "flagged": bool(ann and ann.flagged),
            "note": ann.note if ann else "",
        }

    def header(self, idx: int) -> str:
        it = self.items[idx]
        done = self.done()
        mark = "saved" if it.id in done else "not saved yet"
        if self.stale(idx):
            mark = "**the sample, answer or passages changed since your last save: label it again**"
        return (
            f"**Item {idx + 1} of {len(self.items)}** · {mark} · "
            f"{len(done)} saved · annotator `{self.annotator}` · guidelines v{self.guidelines}"
        )

    def question_md(self, idx: int) -> str:
        return f"**प्रश्न / Question:** {escape(self.items[idx].question)}"

    def passages_md(self, idx: int) -> str:
        return "\n\n".join(
            f"**[{n}]** {escape(' '.join(p.split()))}"
            for n, p in enumerate(self.items[idx].passages, start=1)
        )

    def select(self, state: dict, start: int, end: int, selected: str) -> tuple[dict, str]:
        it = self.items[state["idx"]]
        s, e = core.snap(it.answer, *core.from_browser(it.answer, start, end, selected))
        return {**state, "pending": [s, e]}, f"Selected: «{escape(it.answer[s:e])}»"

    def find(self, state: dict, text: str, occurrence: int) -> tuple[dict, str]:
        it = self.items[state["idx"]]
        s, e = core.snap(it.answer, *core.find_text(it.answer, text, int(occurrence or 1)))
        return {**state, "pending": [s, e]}, f"Selected: «{escape(it.answer[s:e])}»"

    def add(self, state: dict, type_choice: str | None, relation: str | None) -> dict:
        if not state["pending"]:
            raise ValueError("select a span in the answer first (or find it by text)")
        it = self.items[state["idx"]]
        spans = core.new_span(
            it, state["spans"], *state["pending"], _type_value(type_choice), relation
        )
        return {**state, "spans": spans, "pending": None}

    def remove(self, state: dict, number: int) -> dict:
        n = int(number or 0)
        if not 1 <= n <= len(state["spans"]):
            raise ValueError(f"no span number {n}")
        return {**state, "spans": [s for i, s in enumerate(state["spans"], 1) if i != n]}

    def save(self, state: dict, response: str | None, flagged: bool, note: str) -> dict:
        """Save the item and return the state of the next unsaved item."""
        it = self.items[state["idx"]]
        ann = core.make_annotation(
            it,
            self.annotator,
            response,
            state["spans"],
            flagged=flagged,
            note=note or "",
            guidelines=self.guidelines,
        )
        self.store.save(ann)
        rest = self.items[state["idx"] + 1 :] + self.items[: state["idx"] + 1]
        nxt = core.first_open(rest, self.done())
        return self.saved_state((state["idx"] + 1 + nxt) % len(self.items))

    def move(self, state: dict, step: int) -> dict:
        return self.saved_state(max(0, min(len(self.items) - 1, state["idx"] + step)))


def startup_line(app: App) -> str:
    """What the console says on start; incompatible saves are not counted."""
    stale = sum(app.stale(i) for i in range(len(app.items)))
    line = f"{len(app.items)} items, {len(app.done())} already saved -> {app.store.path}"
    return line + (f"; {stale} to label again (incompatible save)" if stale else "")


def build(app: App):
    import gradio as gr

    def show(state, message=""):
        idx = state["idx"]
        it = app.item(idx)
        return (
            state,
            app.header(idx),
            app.question_md(idx),
            app.passages_md(idx),
            it.answer,
            "",
            render_answer(it.answer, state["spans"]),
            render_spans(it.answer, state["spans"]),
            state["response"],
            state["flagged"],
            state["note"],
            message,
        )

    def guarded(fn):
        # wraps keeps fn's signature and annotations visible: Gradio injects event data
        # (gr.SelectData) only into a parameter it can see with that type
        @functools.wraps(fn)
        def run(*args):
            if args and args[0] is None:  # state is set at page load
                raise gr.Error("the page is still loading; try again")
            try:
                return fn(*args)
            except ValueError as err:
                raise gr.Error(str(err)) from None

        return run

    with gr.Blocks(title="IndicRAG-Hallu annotation") as ui:
        state = gr.State()  # set at page load, so a reload resumes where the saves are
        header = gr.Markdown()
        question = gr.Markdown()
        with gr.Accordion("Passages shown to the generator", open=True):
            passages = gr.Markdown()
        answer = gr.Textbox(
            label="Answer: select a span with the mouse (read-only)",
            lines=4,
            interactive=True,
            elem_id="annotation-answer",
        )
        selected = gr.Markdown()
        with gr.Row():
            find_text = gr.Textbox(label="…or find the span by text", scale=3)
            occurrence = gr.Number(label="occurrence", value=1, precision=0, minimum=1, scale=1)
            find_btn = gr.Button("Find", scale=1)
        with gr.Row():
            span_type = gr.Dropdown(TYPE_CHOICES, value=None, label="Type (§5)")
            relation = gr.Radio(list(core.RELATIONS), value=None, label="Relation (§6)")
            add_btn = gr.Button("Add span", variant="primary")
        highlighted = gr.HTML()
        span_list = gr.Markdown()
        with gr.Row():
            remove_no = gr.Number(label="span number", precision=0, minimum=1)
            remove_btn = gr.Button("Remove span")
        response = gr.Radio(RESPONSE_CHOICES, label="Response label (§3)")
        with gr.Row():
            flagged = gr.Checkbox(label="Flag for adjudication (§8)")
            note = gr.Textbox(label="Note (required when flagged)", scale=3)
        with gr.Row():
            prev_btn = gr.Button("◀ Previous")
            save_btn = gr.Button("Save and next unsaved", variant="primary")
            next_btn = gr.Button("Next ▶")
        status = gr.Markdown()

        page = [state, header, question, passages, answer, selected, highlighted, span_list]
        page += [response, flagged, note, status]

        def on_select(st, evt: gr.SelectData):
            start, end = evt.index
            return app.select(st, start, end, evt.value)

        # The module's annotations are strings (``from __future__ import annotations``)
        # and ``gr`` is local here, so Gradio could not resolve "gr.SelectData" and would
        # pass no event: give it the class itself.
        on_select.__annotations__["evt"] = gr.SelectData

        def on_add(st, t, r):
            st = app.add(st, t, r)
            it = app.item(st["idx"])
            return (
                st,
                "",
                render_answer(it.answer, st["spans"]),
                render_spans(it.answer, st["spans"]),
            )

        def on_remove(st, n):
            st = app.remove(st, n)
            it = app.item(st["idx"])
            return st, render_answer(it.answer, st["spans"]), render_spans(it.answer, st["spans"])

        def on_save(st, r, f, n):
            saved = st["idx"] + 1  # the position, never the record id
            return show(app.save(st, r, f, n), f"Saved item {saved}.")

        def resume():
            return show(app.saved_state(core.first_open(app.items, app.done())))

        ui.load(resume, None, page, api_name="resume")
        # second line of defence if the read-only script (ANSWER_READ_ONLY_JS) does not
        # load: typed edits are undone at once; offsets are always checked against the
        # stored answer anyway (core.from_browser)
        answer.input(lambda st: app.item(st["idx"]).answer, [state], [answer], api_name=False)
        answer.select(guarded(on_select), [state], [state, selected], api_name=False)
        find_btn.click(
            guarded(app.find), [state, find_text, occurrence], [state, selected], api_name="find"
        )
        add_btn.click(
            guarded(on_add),
            [state, span_type, relation],
            [state, selected, highlighted, span_list],
            api_name="add_span",
        )
        remove_btn.click(
            guarded(on_remove),
            [state, remove_no],
            [state, highlighted, span_list],
            api_name="remove_span",
        )
        save_btn.click(guarded(on_save), [state, response, flagged, note], page, api_name="save")
        prev_btn.click(
            guarded(lambda st: show(app.move(st, -1))), [state], page, api_name="previous"
        )
        next_btn.click(guarded(lambda st: show(app.move(st, 1))), [state], page, api_name="next")
    return ui


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--items", required=True, type=Path, help="JSONL of schema records")
    p.add_argument("--annotator", required=True, help="a pseudonym such as a1, never a name")
    p.add_argument("--out", type=Path, default=core.REPO_ROOT / "data" / "annotations")
    p.add_argument("--port", type=int, default=7861)
    p.add_argument(
        "--host",
        default="127.0.0.1",
        help="0.0.0.0 inside Docker only, as in the annotation guidelines (§11)",
    )
    args = p.parse_args(argv)
    core.check_annotator(args.annotator)
    items, _ = core.load_items(args.items)
    store = core.Store(args.out / f"{args.items.stem}.{args.annotator}.jsonl")
    app = App(items, store, args.annotator)
    print(startup_line(app))
    build(app).launch(
        server_name=args.host,
        server_port=args.port,
        js=ANSWER_READ_ONLY_JS,
    )


if __name__ == "__main__":
    main()
