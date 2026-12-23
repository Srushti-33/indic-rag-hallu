"""T67 annotation tool: offsets, whole-word spans, validation, storage, blindness."""

import json
from datetime import UTC, datetime

import pytest

from indichallu.annotate import app as tool
from indichallu.annotate import core
from indichallu.data.schema import Record, write_jsonl

PASSAGE = (
    "किसान सहायता योजना की शुरुआत 2019 में राजस्थान सरकार ने की थी। इस योजना के तहत छोटे "
    "किसानों को हर साल 6,000 रुपये तीन किस्तों में दिए जाते हैं।"
)
H3 = "छोटे किसानों को हर साल 8,000 रुपये तीन किस्तों में मिलते हैं।"
H15 = "छोटे किसानों को हर साल 8,000 रुपये मिलते हैं। ये 8,000 रुपये तीन किस्तों में दिए जाते हैं।"
H16 = "छोटे किसानों को हर साल 1.5 लाख रुपये तीन किस्तों में मिलते हैं।"
S17 = "यह योजना राज्य सरकार द्वारा चलाई जाती है और आवेदक की आयु 21 वर्ष होनी चाहिए।"
NOW = datetime(2026, 12, 15, tzinfo=UTC)


def record(answer=H3, rid="hi-000001", labels=None, claims=None):
    data = {
        "id": rid,
        "lang": "hi",
        "split": "test",
        "source": "natural",
        "question": "किसान सहायता योजना में किसानों को कितनी राशि मिलती है?",
        "retrieved": [
            {"passage_id": "p2", "text": "दूसरा अनुच्छेद।", "score": 0.4, "rank": 2, "is_gold": False},
            {"passage_id": "p1", "text": PASSAGE, "score": 0.9, "rank": 1, "is_gold": True},
        ],
        "generator": {
            "model": "m",
            "revision": "r",
            "decoding": {"temperature": 0.0, "max_new_tokens": 8},
        },
        "answer": answer,
    }
    data["retrieved"].sort(key=lambda p: p["rank"])
    if labels:
        data["labels"] = labels
    if claims:
        data["claims"] = claims
    return Record.model_validate(data)


def item(answer=H3):
    return core.blind_item(record(answer))


def at(answer, text, occurrence=1):
    return core.find_text(answer, text, occurrence)


# --- offsets -----------------------------------------------------------------------------


def test_guidelines_version_is_read_from_the_status_line():
    assert core.guidelines_version() == "0.2"


def test_browser_offsets_round_trip_on_devanagari():
    s, e = at(H3, "8,000")
    assert core.from_browser(H3, s, e, "8,000") == (s, e)


def test_browser_offsets_count_utf16_units_past_an_astral_character():
    answer = "😀 उत्तर 8,000 है"  # the emoji is two UTF-16 units, one code point
    s, e = at(answer, "8,000")
    assert core.from_browser(answer, s + 1, e + 1, "8,000") == (s, e)
    with pytest.raises(ValueError, match="splits a character"):
        core.from_browser(answer, 1, 3, "x")


def test_browser_offsets_map_back_over_crlf_line_breaks():
    answer = "पहली पंक्ति।\r\nदूसरी 8,000 पंक्ति।"
    s, e = at(answer, "8,000")
    # the textarea holds "\n" for "\r\n": one unit fewer before the span
    assert core.from_browser(answer, s - 1, e - 1, "8,000") == (s, e)
    s2, e2 = core.from_browser(answer, 0, 13, "पहली पंक्ति।\n")
    assert answer[s2:e2] == "पहली पंक्ति।\r\n"


def test_a_selection_that_does_not_match_the_answer_is_refused():
    s, e = at(H3, "8,000")
    with pytest.raises(ValueError, match="does not match"):
        core.from_browser(H3, s, e, "6,000")
    with pytest.raises(ValueError, match="select some text"):
        core.from_browser(H3, s, s, "")


def test_find_text_counts_occurrences_for_a_repeated_value():
    first, second = at(H15, "8,000", 1), at(H15, "8,000", 2)
    assert first != second and H15[slice(*first)] == H15[slice(*second)] == "8,000"
    with pytest.raises(ValueError, match="occurs 2 time"):
        at(H15, "8,000", 3)
    with pytest.raises(ValueError, match="not in the answer"):
        at(H15, "6,000")


# --- whole words -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "rough", "expected"),
    [
        (H3, "8,0", "8,000"),  # a separator between digits stays inside the number
        (H3, " 8,000 ", "8,000"),  # spaces at the edges are trimmed
        (H16, "1.", "1.5"),
        ("उनका जन्म ग्वालियर में हुआ था।", "ग्वा", "ग्वालियर"),  # never cut before a vowel sign
        ("उनका जन्म ग्वालियर में हुआ था।", "्वालि", "ग्वालियर"),  # nor after a virama
        ("योजना जानेवारीत सुरू झाली.", "जानेवारी", "जानेवारीत"),  # a Marathi suffix belongs
        (S17, "आवेदक की आयु 21 वर्ष होनी चाहिए।", "आवेदक की आयु 21 वर्ष होनी चाहिए"),
        ("उत्तर «ग्वालियर» है", "«ग्वालियर»", "ग्वालियर"),  # quotes stay out
    ],
)
def test_snap_widens_to_whole_words_and_trims_the_edges(answer, rough, expected):
    s, e = core.snap(answer, *at(answer, rough))
    assert answer[s:e] == expected


def test_snap_keeps_zero_width_joiners_inside_a_word():
    answer = "यह \u0915\u094d\u200d\u092f\u093e है"  # क + virama + ZWJ + या
    s, e = core.snap(answer, *at(answer, "क"))
    assert answer[s:e] == "क्\u200dया"


def test_apostrophes_join_letters_and_underscores_are_trimmed():
    answer = "उसने कहा don't stop और _ID_ लिखा"
    s, e = core.snap(answer, *at(answer, "don"))
    assert answer[s:e] == "don't"
    s, e = core.snap(answer, *at(answer, "_ID_"))
    assert answer[s:e] == "ID"


def test_find_text_matches_line_breaks_as_the_annotator_sees_them():
    answer = "पहली पंक्ति 8,000।\r\nदूसरी पंक्ति।"
    s, e = at(answer, "8,000।\nदूसरी")
    assert answer[s:e] == "8,000।\r\nदूसरी"


def test_a_selection_without_a_word_is_refused():
    with pytest.raises(ValueError, match="no word"):
        core.snap(H3, *at(H3, "।"))


# --- spans and annotations ---------------------------------------------------------------


def test_new_span_refuses_overlaps_and_missing_choices():
    it = item(H15)
    spans = core.new_span(it, [], *at(H15, "8,000", 2), "NUMERICAL", "conflict")
    spans = core.new_span(it, spans, *at(H15, "8,000", 1), "NUMERICAL", "conflict")
    assert [H15[s["start"] : s["end"]] for s in spans] == ["8,000", "8,000"]
    assert spans[0]["start"] < spans[1]["start"]
    with pytest.raises(ValueError, match="overlaps"):
        core.new_span(it, spans, *at(H15, "8,000 रुपये मिलते"), "NUMERICAL", "conflict")
    with pytest.raises(ValueError, match="relation"):
        core.new_span(it, [], *at(H15, "रुपये"), "NUMERICAL", None)


def test_the_worked_example_s17_saves_as_the_guidelines_label_it():
    it = item(S17)
    spans = core.new_span(it, [], *at(S17, "आवेदक की आयु 21 वर्ष होनी चाहिए"), "NUMERICAL", "baseless")
    ann = core.make_annotation(it, "a1", "hallucinated", spans, guidelines="0.1", now=NOW)
    (span,) = ann.labels.spans
    assert S17[span.start : span.end] == "आवेदक की आयु 21 वर्ष होनी चाहिए"
    assert (span.type.value, span.relation) == ("NUMERICAL", "baseless")
    assert ann.answer_sha256 == core.answer_hash(S17) and ann.saved_at.startswith("2026-12-15")


@pytest.mark.parametrize(
    ("response", "spans", "flagged", "note", "message"),
    [
        ("hallucinated", [], False, "", "at least one labelled span"),
        ("faithful", "one", False, "", "faithful response cannot"),
        ("refusal", "one", False, "", "refusal cannot"),
        (None, [], False, "", "choose a response label"),
        (None, "one", False, "", "choose a response label"),
        (None, [], True, "  ", "needs a note"),
        (None, "one", True, "cut off", "remove the spans"),  # spans are never dropped
    ],
)
def test_make_annotation_says_what_is_missing(response, spans, flagged, note, message):
    it = item()
    if spans == "one":
        spans = core.new_span(it, [], *at(H3, "8,000"), "NUMERICAL", "conflict")
    with pytest.raises(ValueError, match=message):
        core.make_annotation(it, "a1", response, spans, flagged, note, guidelines="0.1")


def test_a_flagged_item_needs_only_a_note():
    ann = core.make_annotation(item(), "a1", None, [], True, "answer is cut off", "0.1", NOW)
    assert ann.labels is None and ann.flagged


def test_an_annotation_cannot_be_applied_to_a_changed_answer():
    ann = core.make_annotation(item(H3), "a1", "faithful", [], guidelines="0.1", now=NOW)
    changed = core.Item(ann.item_id, "hi", "q", ("p",), H3 + " ")
    with pytest.raises(ValueError, match="answer changed"):
        core.check_against(ann, changed)


@pytest.mark.parametrize("name", ["", "../a1", "a 1", "x" * 33, "अ"])
def test_annotator_must_be_a_short_pseudonym(name):
    with pytest.raises(ValueError, match="pseudonym"):
        core.check_annotator(name)


# --- items and storage -------------------------------------------------------------------


def test_items_are_blind_to_labels_and_detector_output(tmp_path):
    rec = record(
        labels={
            "response": "hallucinated",
            "spans": [{"start": 23, "end": 28, "type": "NUMERICAL"}],
        },
        claims=[{"text": "छोटे", "start": 0, "end": 4, "verdict": "UNSUPPORTED"}],
    )
    path = tmp_path / "items.jsonl"
    write_jsonl([rec], path)
    items, records = core.load_items(path)
    (it,) = items
    assert set(vars(it)) == {"id", "lang", "question", "passages", "answer", "sample_id"}
    assert it.passages == (PASSAGE, "दूसरा अनुच्छेद।")  # rank order, [1] first
    assert records[rec.id].labels is not None  # kept for export only
    app = tool.App(items, core.Store(tmp_path / "out.jsonl"), "a1")
    shown = app.header(0) + app.question_md(0) + app.passages_md(0)
    # the record id is not shown either: an id from an earlier step could hint at the source
    for leak in ("0.9", "is_gold", "UNSUPPORTED", "hallucinated", "NUMERICAL", '"m"', rec.id):
        assert leak not in shown


def test_load_items_refuses_duplicate_ids(tmp_path):
    path = tmp_path / "items.jsonl"
    write_jsonl([record(), record()], path)
    with pytest.raises(ValueError, match="duplicate"):
        core.load_items(path)


def test_store_is_append_only_and_the_last_save_wins(tmp_path):
    path = tmp_path / "a1.jsonl"
    store = core.Store(path)
    it = item()
    store.save(core.make_annotation(it, "a1", "faithful", [], guidelines="0.1", now=NOW))
    spans = core.new_span(it, [], *at(H3, "8,000"), "NUMERICAL", "conflict")
    store.save(core.make_annotation(it, "a1", "hallucinated", spans, guidelines="0.1", now=NOW))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2  # both saves kept for adjudication
    assert "8,000" not in lines[1]  # offsets and a hash only, not the answer text
    assert json.loads(lines[1])["labels"]["response"] == "hallucinated"
    again = core.Store(path)
    assert again.latest[it.id].labels.response.value == "hallucinated"


def test_store_reports_the_line_of_a_corrupt_save(tmp_path):
    path = tmp_path / "a1.jsonl"
    path.write_text('{"item_id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="a1.jsonl:1"):
        core.Store(path)


def two_saves(tmp_path):
    path = tmp_path / "a1.jsonl"
    store = core.Store(path)
    for rid in ("hi-000001", "hi-000002"):
        it = core.blind_item(record(H3, rid))
        store.save(core.make_annotation(it, "a1", "faithful", [], guidelines="0.1", now=NOW))
    return path


def test_a_save_cut_off_by_a_crash_is_set_aside_and_the_rest_kept(tmp_path, capsys):
    path = two_saves(tmp_path)
    text = path.read_text(encoding="utf-8")
    path.write_text(text[: len(text) - 20], encoding="utf-8")  # the last line is torn
    store = core.Store(path)
    assert store.done() == {"hi-000001"} and "interrupted" in capsys.readouterr().out
    torn = path.with_name("a1.jsonl.torn").read_text(encoding="utf-8")
    assert torn.startswith('{"item_id": "hi-000002"')
    it = core.blind_item(record(H3, "hi-000002"))
    store.save(core.make_annotation(it, "a1", "faithful", [], guidelines="0.1", now=NOW))
    assert core.Store(path).done() == {"hi-000001", "hi-000002"}  # the file is clean again


def test_a_complete_last_save_without_its_newline_is_kept(tmp_path):
    path = two_saves(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")
    store = core.Store(path)
    assert store.done() == {"hi-000001", "hi-000002"}
    assert path.read_text(encoding="utf-8").endswith("}\n")
    assert not path.with_name("a1.jsonl.torn").exists()


def test_labelled_records_carry_the_labels_and_drop_predictions(tmp_path):
    claims = [{"text": "छोटे", "start": 0, "end": 4, "verdict": "UNSUPPORTED"}]
    records = {"hi-000001": record(claims=claims), "hi-000002": record(H16, "hi-000002")}
    it1, it2 = core.blind_item(records["hi-000001"]), core.blind_item(records["hi-000002"])
    spans = core.new_span(it1, [], *at(H3, "8,000"), "NUMERICAL", "conflict")
    anns = {
        it1.id: core.make_annotation(it1, "a1", "hallucinated", spans, guidelines="0.1", now=NOW),
        it2.id: core.make_annotation(it2, "a1", None, [], True, "unclear", "0.1", NOW),
    }
    (out,) = core.labelled_records(records, anns)
    assert out.claims == [] and out.labels.spans[0].start == H3.index("8,000")
    Record.model_validate(out.model_dump())  # still a valid record


# --- the app -----------------------------------------------------------------------------


def make_app(tmp_path, answers=(H3, H15, S17)):
    items = [core.blind_item(record(a, f"hi-{n:06d}")) for n, a in enumerate(answers, 1)]
    return tool.App(items, core.Store(tmp_path / "a1.jsonl"), "a1")


def test_app_marks_saves_and_resumes_at_the_first_unsaved_item(tmp_path):
    app = make_app(tmp_path)
    st = app.saved_state(0)
    s, e = at(H3, "8,0")  # a rough mouse selection
    st, msg = app.select(st, s, e, "8,0")
    assert "«8,000»" in msg
    st = app.add(st, "NUMERICAL", "conflict")
    assert "<mark" in tool.render_answer(H3, st["spans"])
    st = app.save(st, "hallucinated", False, "")
    assert st["idx"] == 1 and st["spans"] == []
    st = app.save(st, "faithful", False, "")
    assert st["idx"] == 2

    fresh = make_app(tmp_path)
    assert core.first_open(fresh.items, fresh.store.done()) == 2
    back = fresh.saved_state(0)
    assert back["response"] == "hallucinated" and len(back["spans"]) == 1


def test_app_requires_an_explicit_type_and_removes_spans_by_number(tmp_path):
    app = make_app(tmp_path)
    st, _ = app.find(app.saved_state(1), "8,000", 2)
    with pytest.raises(ValueError, match="type"):
        app.add(st, None, "conflict")
    st = app.add(st, tool.NONE_TYPE, "conflict")
    assert st["spans"][0]["type"] is None
    with pytest.raises(ValueError, match="no span number 2"):
        app.remove(st, 2)
    assert app.remove(st, 1)["spans"] == []
    with pytest.raises(ValueError, match="select a span"):
        app.add(st, "NUMERICAL", "conflict")


def test_render_escapes_html_in_the_answer():
    answer = "<b>8,000</b> रुपये"
    spans = [{"start": 3, "end": 8, "type": "NUMERICAL", "relation": "conflict"}]
    html = tool.render_answer(answer, spans)
    assert "<b>" not in html and "&lt;b&gt;" in html and "<mark" in html


def test_the_gradio_ui_builds_without_launching(tmp_path):
    pytest.importorskip("gradio")
    ui = tool.build(make_app(tmp_path))
    assert ui.title == "IndicRAG-Hallu annotation"


def guideline_spans():
    """Every (answer, span text) in the guidelines' worked examples (§9)."""
    from test_annotation_guidelines import SPAN, examples

    return [
        (ex["answer"].strip(), m["text"])
        for ex in examples()
        if ex["label"] == "hallucinated"
        for m in SPAN.finditer(ex["spans"])
    ]


@pytest.mark.parametrize(("answer", "text"), guideline_spans())
def test_the_tool_accepts_every_span_the_guidelines_mark(answer, text):
    """The guidelines and the tool's whole-word rule agree: snapping leaves each worked
    example's span as it is, so an annotator can always reproduce the examples."""
    s = answer.index(text)
    assert core.snap(answer, s, s + len(text)) == (s, s + len(text))


def test_a_cut_inside_a_character_does_not_lock_the_file(tmp_path):
    path = two_saves(tmp_path)
    head = path.read_bytes()
    path.write_bytes(head + '{"item_id": "hi-000003", "note": "अ'.encode()[:-2])  # half a character
    assert core.Store(path).done() == {"hi-000001", "hi-000002"}
    assert path.read_bytes() == head
    assert path.with_name("a1.jsonl.torn").read_bytes().startswith(b'{"item_id": "hi-000003"')


def test_a_note_with_unicode_line_separators_survives_a_restart(tmp_path):
    path = tmp_path / "a1.jsonl"
    note = "line separator paragraph\x85next"
    ann = core.make_annotation(item(), "a1", "faithful", [], False, note, "0.1", NOW)
    core.Store(path).save(ann)
    assert core.Store(path).latest["hi-000001"].note == note


def test_a_save_made_on_a_different_answer_is_not_restored(tmp_path):
    app = make_app(tmp_path)
    st, _ = app.find(app.saved_state(0), "8,000", 1)
    app.save(app.add(st, "NUMERICAL", "conflict"), "hallucinated", False, "")
    before = (tmp_path / "a1.jsonl").read_text(encoding="utf-8")
    # same id, changed answer: the old offsets would land on other words
    changed = make_app(tmp_path, answers=(H3.replace("छोटे", "सभी"), H15, S17))
    assert changed.saved(0) is None and changed.stale(0)
    assert changed.saved_state(0)["spans"] == [] and changed.saved_state(0)["response"] is None
    assert "label it again" in changed.header(0) and changed.done() == set()
    assert core.first_open(changed.items, changed.done()) == 0
    assert (tmp_path / "a1.jsonl").read_text(encoding="utf-8") == before  # history kept
    assert make_app(tmp_path).saved(0) is not None  # the unchanged answer still resumes
    assert "0 already saved" in tool.startup_line(changed)
    assert "1 to label again" in tool.startup_line(changed)


def test_gradio_passes_the_selection_to_the_select_handler(tmp_path):
    gr = pytest.importorskip("gradio")
    from gradio.helpers import special_args

    app = make_app(tmp_path)
    ui = tool.build(app)
    (fn,) = [f.fn for f in ui.fns.values() if getattr(f.fn, "__name__", "") == "on_select"]
    s, e = at(H3, "8,0")
    evt = gr.SelectData(None, {"index": [s, e], "value": "8,0"})
    inputs, _, event_index, _ = special_args(fn, inputs=[app.saved_state(0)], event_data=evt)
    assert event_index == 1  # Gradio found the SelectData parameter and filled it
    state, msg = fn(*inputs)
    assert state["pending"] == [s, H3.index("8,000") + 5] and "«8,000»" in msg
    with pytest.raises(gr.Error, match="still loading"):
        fn(None, evt)


def test_answer_textbox_allows_mouse_selection(tmp_path):
    gr = pytest.importorskip("gradio")
    ui = tool.build(make_app(tmp_path))

    (answer,) = [
        component
        for component in ui.blocks.values()
        if isinstance(component, gr.Textbox) and component.elem_id == "annotation-answer"
    ]

    assert answer.interactive is True


def test_main_launches_with_the_read_only_answer_script(tmp_path, monkeypatch):
    """The read-only guard is injected only at launch: dropping it must fail a test."""
    items = tmp_path / "items.jsonl"
    write_jsonl([record(H3, "hi-000001")], items)
    launched = {}

    class Stub:
        def launch(self, **kwargs):
            launched.update(kwargs)

    monkeypatch.setattr(tool, "build", lambda app: Stub())
    tool.main(["--items", str(items), "--annotator", "a1", "--out", str(tmp_path)])
    assert launched["js"] == tool.ANSWER_READ_ONLY_JS
    assert '"#annotation-answer textarea"' in tool.ANSWER_READ_ONLY_JS
    assert "readOnly = true" in tool.ANSWER_READ_ONLY_JS


def test_typed_edits_are_still_undone_as_a_fallback(tmp_path):
    gr = pytest.importorskip("gradio")
    app = make_app(tmp_path)
    ui = tool.build(app)
    (answer,) = [
        c
        for c in ui.blocks.values()
        if isinstance(c, gr.Textbox) and c.elem_id == "annotation-answer"
    ]
    restores = [
        d for d in ui.fns.values() if any(t[0] == answer._id and t[1] == "input" for t in d.targets)
    ]
    assert len(restores) == 1
    assert restores[0].fn(app.saved_state(0)) == H3


def test_annotation_is_bound_to_sample():
    rec = record().model_copy(update={"sample_id": "a" * 64})
    it = core.blind_item(rec)
    ann = core.make_annotation(it, "a1", "faithful", [], guidelines="0.1", now=NOW)

    assert ann.sample_id == rec.sample_id
    assert ann.passages_sha256 == core.passages_hash(it.passages)
    core.check_against(ann, it)

    changed = rec.model_copy(update={"sample_id": "b" * 64})

    with pytest.raises(ValueError, match="sample ID mismatch"):
        core.check_against(ann, core.blind_item(changed))


def test_legacy_annotation_is_rejected_for_new_sample():
    ann = core.make_annotation(item(), "a1", "faithful", [], guidelines="0.1", now=NOW)
    legacy = ann.model_dump()
    legacy.pop("sample_id")
    legacy.pop("passages_sha256")
    ann = core.Annotation.model_validate(legacy)

    rec = record().model_copy(update={"sample_id": "a" * 64})

    with pytest.raises(ValueError, match="sample ID mismatch"):
        core.check_against(ann, core.blind_item(rec))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("sample", "sample ID mismatch"),
        ("passages", "passages changed"),
    ],
)
def test_incompatible_annotations_cannot_be_exported(change, message):
    rec = record().model_copy(update={"sample_id": "a" * 64})
    it = core.blind_item(rec)
    ann = core.make_annotation(it, "a1", "faithful", [], guidelines="0.1", now=NOW)

    if change == "sample":
        changed = rec.model_copy(update={"sample_id": "b" * 64})
    else:
        passages = list(rec.retrieved)
        passages[0] = passages[0].model_copy(update={"text": "Different passage"})
        changed = rec.model_copy(update={"retrieved": passages})

    with pytest.raises(ValueError, match=message):
        core.labelled_records({changed.id: changed}, {it.id: ann})


@pytest.mark.parametrize("change", ["sample", "passages"])
def test_app_does_not_restore_incompatible_saves(tmp_path, change):
    rec = record().model_copy(update={"sample_id": "a" * 64})
    it = core.blind_item(rec)
    path = tmp_path / "a1.jsonl"

    app = tool.App([it], core.Store(path), "a1")
    app.save(app.saved_state(0), "faithful", False, "")
    before = path.read_bytes()

    if change == "sample":
        changed = rec.model_copy(update={"sample_id": "b" * 64})
    else:
        passages = list(rec.retrieved)
        passages[0] = passages[0].model_copy(update={"text": "Different passage"})
        changed = rec.model_copy(update={"retrieved": passages})

    fresh = tool.App([core.blind_item(changed)], core.Store(path), "a1")

    assert fresh.saved(0) is None
    assert fresh.stale(0)
    assert fresh.done() == set()
    assert fresh.saved_state(0)["response"] is None
    assert path.read_bytes() == before


@pytest.mark.parametrize(("extra", "host"), [([], "127.0.0.1"), (["--host", "0.0.0.0"], "0.0.0.0")])
def test_the_tool_is_only_reachable_from_outside_when_asked(tmp_path, monkeypatch, extra, host):
    """Docker needs 0.0.0.0; everywhere else the page stays on the annotator's computer."""
    from indichallu.annotate import app as tool

    started = {}
    monkeypatch.setattr(tool.core, "load_items", lambda _: ([], {}))
    monkeypatch.setattr(tool, "App", lambda *_: None)
    monkeypatch.setattr(tool, "startup_line", lambda _: "")
    monkeypatch.setattr(
        tool, "build", lambda _: type("Page", (), {"launch": lambda _, **kw: started.update(kw)})()
    )
    items = tmp_path / "x.jsonl"
    tool.main(["--items", str(items), "--annotator", "a1", "--out", str(tmp_path), *extra])
    assert started["server_name"] == host and "share" not in started
