"""The demo builds the detector exactly as the M1 evaluation does (no model download)."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_app():
    sys.path.insert(0, str(ROOT / "demo"))
    spec = importlib.util.spec_from_file_location("demo_app", ROOT / "demo" / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    return app


class EntailAll:
    def predict(self, pairs):
        return np.array([[0.9, 0.05, 0.05] for _ in pairs])


def test_demo_detector_uses_m1_typed_checks_and_refusal_mode():
    """Codex on #40: refusals must be their own outcome in the live demo, as in D-029."""
    app = load_app()
    det = app.make_detector(nli=EntailAll())
    assert det.refusals == "separate"
    assert det.typed == ("numeric", "temporal")


def test_checked_examples_load_and_render():
    app = load_app()
    assert len(app.CHECKED) == len(app.LABELS) >= 1
    summary, answer, claims, passages = app.show(app.CHECKED[0]["record"])
    assert "Hallucination found" in summary or "supported" in summary
    assert "<mark" in answer and "claim-card" in claims and "retrieval score" in passages


class FakeRetriever:
    warmed = 0  # how many times the question encoder was warmed up

    def __init__(self):
        type(self).warmed = 0
        self.embedder = self

    def warm_up(self):
        type(self).warmed += 1

    def retrieve(self, queries, k):
        from indichallu.data.schema import RetrievedPassage

        passage = RetrievedPassage(
            passage_id="p1",
            text="यह योजना राज्य सरकार द्वारा चलाई जाती है।",
            score=0.9,
            rank=1,
            is_gold=True,
        )
        return [[passage] for _ in queries]


class SlowDetector:
    """Wraps a detector so ``detect`` takes ``delay`` seconds (for the live clock)."""

    def __init__(self, inner, delay):
        self.inner, self.delay = inner, delay

    def detect(self, record):
        import time

        time.sleep(self.delay)
        return self.inner.detect(record)


def stub_pipeline(app, monkeypatch, delay=0.0):
    calls = []

    def fake():
        calls.append(1)
        detector = app.make_detector(nli=EntailAll())
        return FakeRetriever(), SlowDetector(detector, delay) if delay else detector

    monkeypatch.setattr(app, "pipeline", fake)
    return calls


QUESTION = "यह योजना कौन चलाता है?"
ANSWER = "यह योजना राज्य सरकार द्वारा चलाई जाती है।"


def test_check_fills_the_page_in_stages(monkeypatch):
    """Passages first, then the answer, then the verdicts: the page is never blank while the
    slow stages run, and the final yield says how long the whole check took."""
    app = load_app()
    stub_pipeline(app, monkeypatch)
    stages = list(app.check(QUESTION, ANSWER, False))
    first_passages = next(i for i, st in enumerate(stages) if "retrieval score" in st[3])
    first_answer = next(i for i, st in enumerate(stages) if "राज्य सरकार" in st[1])
    assert first_passages < first_answer < len(stages) - 1
    assert all(st[2] == "" for st in stages[:-1])  # no verdicts until the last yield
    summary, answer, claims, passages, run, editor, pick, note = stages[-1]
    assert "Worked for" in summary and "retrieve" in summary and "generate" not in summary
    assert "claim-card" in claims and "retrieval score" in passages


def test_status_line_counts_seconds_while_a_stage_runs(monkeypatch):
    """The clock keeps moving through a slow stage, and shows the whole check's total."""
    app = load_app()
    monkeypatch.setattr(app, "TICK_SECONDS", 0.05)
    stub_pipeline(app, monkeypatch, delay=0.4)
    stages = list(app.check(QUESTION, ANSWER, False))
    ticks = [st[0] for st in stages if "Checking claims against the evidence" in st[0]]
    assert len(ticks) >= 3  # refreshed several times while detect() slept
    assert all("total" in t for t in ticks)
    assert "Worked for" in stages[-1][0]


def test_check_generates_the_answer_and_reports_its_time(monkeypatch):
    from indichallu.generation.backends import Generation

    app = load_app()
    stub_pipeline(app, monkeypatch)

    class FakeGenerator:
        def __init__(self, cfg):
            pass

        def generate(self, prompt):
            return Generation(text=ANSWER, raw="", seconds=51.0), False

    monkeypatch.setattr(app, "Generator", FakeGenerator)
    stages = list(app.check(QUESTION, "", True))
    assert any("Generating the answer" in st[0] for st in stages)
    assert any("Answer ready in" in st[0] for st in stages)
    assert "generate" in stages[-1][0] and "from cache" not in stages[-1][0]
    assert "claim-card" in stages[-1][2]


def test_a_cached_answer_says_so_and_what_it_cost_the_first_time(monkeypatch):
    from indichallu.generation.backends import Generation

    app = load_app()
    stub_pipeline(app, monkeypatch)

    class CachedGenerator:
        def __init__(self, cfg):
            pass

        def generate(self, prompt):
            return Generation(text=ANSWER, raw="", seconds=51.0), True

    monkeypatch.setattr(app, "Generator", CachedGenerator)
    summary = list(app.check(QUESTION, "", True))[-1][0]
    assert "from cache; took 51 s when first generated" in summary


def test_check_rejects_an_empty_question_and_an_empty_answer(monkeypatch):
    import gradio as gr
    import pytest

    app = load_app()
    stub_pipeline(app, monkeypatch)
    with pytest.raises(gr.Error):
        list(app.check("  ", "उत्तर", False))
    with pytest.raises(gr.Error):
        list(app.check("प्रश्न?", "  ", False))


def test_an_error_inside_a_stage_reaches_the_user(monkeypatch):
    import gradio as gr
    import pytest

    app = load_app()

    def boom():
        raise RuntimeError("model missing")

    monkeypatch.setattr(app, "pipeline", boom)
    with pytest.raises(RuntimeError, match="model missing"):
        list(app.check(QUESTION, ANSWER, False))
    assert gr.Error  # (the demo shows the exception text in Gradio's error toast)


def test_preload_builds_the_pipeline_once_and_warms_the_encoder(monkeypatch):
    app = load_app()
    calls = stub_pipeline(app, monkeypatch)
    assert app.preload() >= 0
    assert calls == [1]
    assert FakeRetriever.warmed == 1  # the question encoder is loaded now, not on the first query


def test_a_worker_that_raises_timeout_error_is_reported_not_ticked_forever():
    """On Python 3.11 concurrent.futures.TimeoutError is the builtin TimeoutError, so a worker
    that fails with a socket timeout used to look like "still running" and the generator
    never ended (CodeRabbit on #51)."""
    import pytest

    app = load_app()

    def worker():
        raise TimeoutError("read timed out")

    ticker = app.run_with_ticker(worker, lambda message: message, "Generating")
    with pytest.raises(TimeoutError, match="read timed out"):
        for _ in range(50):  # bounded: the old code never raised, it ticked without end
            next(ticker)


def test_a_slow_worker_still_ticks_and_then_returns_its_result(monkeypatch):
    import time

    app = load_app()
    monkeypatch.setattr(app, "TICK_SECONDS", 0.05)

    def worker():
        time.sleep(0.3)
        return "done"

    ticker = app.run_with_ticker(worker, lambda message: message, "Working")
    ticks = []
    try:
        while True:
            ticks.append(next(ticker))
    except StopIteration as stop:
        assert stop.value == "done"
    assert len(ticks) >= 3


def test_stopping_a_check_does_not_wait_for_its_worker():
    """Gradio closes a cancelled check on its event loop: waiting there for the worker froze
    the page for everybody until a generation was over (review of #161)."""
    import threading

    app = load_app()
    release = threading.Event()
    ticker = app.run_with_ticker(lambda: release.wait(30), lambda message: message, "Generating")
    next(ticker)
    closing = threading.Thread(target=ticker.close, daemon=True)
    closing.start()
    closing.join(5)
    waited = closing.is_alive()
    release.set()
    assert not waited


def test_the_next_check_waits_for_a_stopped_one(monkeypatch):
    """Two checks never run the models, or build the pipeline, at once (CodeRabbit on #161)."""
    import threading

    app = load_app()
    monkeypatch.setattr(app, "TICK_SECONDS", 0.05)
    release, running, most = threading.Event(), [], []

    def stage():
        running.append(1)
        most.append(len(running))
        release.wait(10)
        running.pop()
        return "done"

    first = app.run_with_ticker(stage, lambda message: message, "Loading")
    next(first)
    dropped = app.run_with_ticker(lambda: most.append(99), lambda message: message, "Loading")
    next(dropped)
    first.close()
    dropped.close()
    second = app.run_with_ticker(stage, lambda message: message, "Loading")
    assert [next(second) for _ in range(3)]  # the page keeps ticking meanwhile
    assert most == [1]
    release.set()
    with pytest.raises(StopIteration, match="done"):
        for _ in range(200):
            next(second)
    assert most == [1, 1]  # one at a time, and the stage that never started was dropped


def test_waiting_for_a_stopped_check_is_named_and_not_counted_as_loading(monkeypatch):
    """The page said "Loading models" for minutes and the report gave that as load time
    (review of #161)."""
    import threading

    app = load_app()
    stub_pipeline(app, monkeypatch)
    monkeypatch.setattr(app, "TICK_SECONDS", 0.05)
    timings = []
    original = app.last_run
    monkeypatch.setattr(app, "last_run", lambda s=None, c=None: timings.append(s) or original(s, c))

    first = list(app.check(QUESTION, ANSWER, False))
    assert "Loading models" in first[0][0] and "wait" not in timings[-1]

    release = threading.Event()
    app.WORKER.submit(release.wait, 10)  # the stopped check's stage
    second = app.check(QUESTION, ANSWER, False)
    assert "Waiting for a stopped check" in next(second)[0]
    threading.Timer(0.5, release.set).start()
    shown = [page[0] for page in second]
    assert any("Loading models" in text for text in shown)
    assert timings[-1]["wait"] > 0.3 > timings[-1]["load"]
    assert "wait" in original(timings[-1])


def test_last_run_box_shows_timings_or_the_example_commit():
    app = load_app()
    live = app.last_run({"load": 0.0, "retrieve": 0.1, "check": 9.8})
    assert "check 9.8 s" in live and "generate —" in live
    assert "commit abc1234" in app.last_run(None, "abc1234")
    assert "nothing checked yet" in app.last_run()


def test_short_names_for_the_sidebar_and_example_chips():
    app = load_app()
    assert app.short_label("2. Changed number caught by the typed check") == (
        "Changed number caught"
    )
    assert app.short_label("3. Faithful answer: every claim supported") == "Faithful answer"
    n = app.new_check()
    assert n[1] == "" and "nothing checked yet" in n[-1]


def test_a_live_check_resets_the_example_state_as_it_starts(monkeypatch):
    """The first thing a live check shows also clears the example selection, its note and the
    last-run box, so a check that fails later leaves none of an old example beside the new
    answer; later stages leave them alone, and a rejected check shows (and resets) nothing."""
    import pytest

    app = load_app()
    stub_pipeline(app, monkeypatch)
    stages = list(app.check(QUESTION, ANSWER, False))
    first = stages[0]
    assert first[6] is None and first[7] == "" and "nothing checked yet" in first[4]
    for later in stages[1:]:
        assert later[6] == app.gr.skip() and later[7] == app.gr.skip()
    with pytest.raises(app.gr.Error):
        next(app.check("  ", "उत्तर", False))


def test_a_generated_answer_is_sent_to_the_editor(monkeypatch):
    """The last yield of a generating check carries the generated text for the answer box;
    a typed answer is left as typed."""
    from indichallu.generation.backends import Generation

    app = load_app()
    stub_pipeline(app, monkeypatch)

    class FakeGenerator:
        def __init__(self, cfg):
            pass

        def generate(self, prompt):
            return Generation(text=ANSWER, raw="", seconds=1.0), False

    monkeypatch.setattr(app, "Generator", FakeGenerator)
    assert list(app.check(QUESTION, "", True))[-1][5] == ANSWER
    assert list(app.check(QUESTION, ANSWER, False))[-1][5] == app.gr.skip()


def test_the_editor_gets_a_generated_answer_before_detection_runs(monkeypatch):
    """If detection fails after generation, the editor already holds the generated answer."""
    from indichallu.generation.backends import Generation

    app = load_app()
    stub_pipeline(app, monkeypatch)

    class FakeGenerator:
        def __init__(self, cfg):
            pass

        def generate(self, prompt):
            return Generation(text=ANSWER, raw="", seconds=1.0), False

    monkeypatch.setattr(app, "Generator", FakeGenerator)
    ready = next(st for st in app.check(QUESTION, "", True) if "Answer ready" in st[0])
    assert ready[5] == ANSWER


def test_chip_names_come_from_each_examples_own_label():
    """Names are derived from the label, so a different order still names every chip right."""
    app = load_app()
    labels = [
        "Changed date caught by the typed check",
        "Changed number caught by the typed check",
        "Faithful answer: every claim supported",
        "A miss (limitation)",
    ]
    assert [app.chip_word(x) for x in labels] == ["Date", "Number", "Faithful", "Limitation"]
    assert [app.chip_word(x) for x in reversed(labels)] == [
        "Limitation",
        "Faithful",
        "Number",
        "Date",
    ]
    assert app.chip_name(0, labels[1]) == "1 – Number"


def test_the_page_makes_no_request_to_an_outside_font_service():
    """System fonts only: no Google Fonts link, theme font or stylesheet in the demo source."""
    source = (ROOT / "demo" / "app.py").read_text(encoding="utf-8")
    assert "fonts.googleapis" not in source and "fonts.gstatic" not in source
    assert "themes.GoogleFont" not in source


def test_the_report_has_the_checked_question():
    app = load_app()
    js = app.EXPORT_JS
    assert ".rep-answer .rep-q" in js  # the question the shown result belongs to
    assert ".mid .card textarea" not in js  # not whatever the question box holds now
    # the label only for a checked example, and nothing without a finished result (run as
    # behaviour below where Node is installed)
    assert "const isExample = !!document.querySelector('.examples label.selected');" in js
    assert "const note = isExample ? document.querySelector('.datanote') : null;" in js
    assert "if (!rq) {" in js
    assert app.CHECKED
    shown = app.show(app.CHECKED[0]["record"])
    assert 'class="rep-q" hidden' in shown[1]
    assert "scorematrix" in shown[2]


FAKE_PAGE = """
let report = null;
const state = JSON.parse(process.argv[1]);
const node = html => ({cloneNode: () => ({innerHTML: html, querySelectorAll: () => []})});
const button = {textContent: 'Export report', dataset: {}};
globalThis.Blob = class { constructor(parts) { report = parts.join(''); } };
globalThis.URL = {createObjectURL: () => 'blob:x'};
globalThis.setTimeout = () => 0;
globalThis.document = {
  createElement: () => ({click() {}}),
  querySelectorAll: s => [node(s)],
  querySelector: s => ({
    '.rep-answer .rep-q': state.question ? {textContent: state.question} : null,
    '.examples label.selected': state.example ? {} : null,
    '.datanote': {innerText: 'EXAMPLE-PROVENANCE'},
    'button.export': button,
  })[s],
};
"""


def export_report(app, **state):
    """Run the page's export script against a fake page: (report or None, button text)."""
    script = f"{FAKE_PAGE}({app.EXPORT_JS})();"
    script += "console.log(JSON.stringify([report, button.textContent]));"
    done = subprocess.run(
        ["node", "-e", script, json.dumps(state)],
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    return json.loads(done.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page script")
def test_the_report_labels_only_examples_and_needs_a_finished_check():
    app = load_app()
    example, _ = export_report(app, question="Q <1>", example=True)
    assert "EXAMPLE-PROVENANCE" in example and "Q &lt;1&gt;" in example
    live, _ = export_report(app, question="Q", example=False)
    assert "EXAMPLE-PROVENANCE" not in live and "not one of the checked examples" in live
    # no finished result on the page (before a check, during one, or after it failed)
    assert export_report(app, question="", example=False) == [None, "Finish a check first"]


def test_edit_answer_can_be_cancelled_back_to_the_checked_answer():
    app = load_app()
    assert "ta.dataset.orig = ta.value" in app.EDIT_JS and "Cancel edit" in app.EDIT_JS
    assert ".set.call(ta, ta.dataset.orig)" in app.EDIT_JS  # cancel puts the answer back
    assert "Edit answer" in app.LEAVE_EDIT_JS  # leaving edit mode resets the button text


FAKE_CARD = """
const set = new Set();
const button = {textContent: ''};
class HTMLTextAreaElement {
  set value(v) { this.v = v; }
  get value() { return this.v; }
}
const box = new HTMLTextAreaElement();
Object.assign(box, {v: 'checked answer', dataset: {}, dispatchEvent: () => {}});
const card = {
  classList: {contains: c => set.has(c), add: c => set.add(c), remove: c => set.delete(c)},
  querySelector: s => ({textarea: box, '.editbtn': button})[s],
};
globalThis.HTMLTextAreaElement = HTMLTextAreaElement;
globalThis.Event = class {};
globalThis.setTimeout = () => 0;
globalThis.document = {querySelector: () => card};
const state = () => [set.has('editing'), box.value, button.textContent];
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page script")
def test_edit_then_cancel_restores_the_answer_and_a_new_result_leaves_edit_mode():
    app = load_app()
    script = (
        f"{FAKE_CARD} const edit = ({app.EDIT_JS}); const leave = ({app.LEAVE_EDIT_JS});"
        "const seen = []; edit(); box.value = 'draft'; seen.push(state());"
        "edit(); seen.push(state()); edit(); leave(); seen.push(state());"
        "console.log(JSON.stringify(seen));"
    )
    done = subprocess.run(["node", "-e", script], capture_output=True, check=True, encoding="utf-8")
    editing, cancelled, left = json.loads(done.stdout)
    assert editing == [True, "draft", "↩ Cancel edit"]
    assert cancelled == [False, "checked answer", "✎ Edit answer"]
    assert left == [False, "checked answer", "✎ Edit answer"]


def test_an_empty_answer_is_rejected_before_anything_is_shown(monkeypatch):
    app = load_app()
    calls = stub_pipeline(app, monkeypatch)
    with pytest.raises(app.gr.Error):
        next(app.check(QUESTION, "  ", False))
    assert calls == []  # no model load, so nothing on the page was reset


def test_choosing_something_else_stops_a_running_check():
    app = load_app()
    config = app.demo.get_config_file()
    cancelling = [d for d in config["dependencies"] if d.get("cancels")]
    # the radio, each chip, each rail dot and both New buttons
    assert len(cancelling) >= 1 + 2 * len(app.LABELS) + 2


def test_a_rejected_check_keeps_edit_mode():
    """After a rejected check the draft stays in view, and Cancel edit still knows the checked
    answer; only a check that gave a result leaves edit mode (review of #161)."""
    app = load_app()
    dependencies = app.demo.get_config_file()["dependencies"]
    check = next(d["id"] for d in dependencies if d["api_name"] == "check")
    after = [d for d in dependencies if d["trigger_after"] == check]
    assert [d["js"] for d in after] == [app.LEAVE_EDIT_JS]
    assert after[0]["trigger_only_on_success"]


def test_the_scroll_lock_is_outside_gradios_scoped_css():
    app = load_app()
    assert "max-width: 900px" in app.PAGE_SCROLL_CSS and "overflow: auto" in app.PAGE_SCROLL_CSS
    assert "html, body" not in app.CSS
