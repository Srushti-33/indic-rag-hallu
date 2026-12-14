"""T61 (D-047): translated RAGTruth — markers in, markers out, spans and records."""

import json

import pytest

from indichallu.data.loaders.ragtruth import (
    RTResponse,
    RTSpan,
    load_ragtruth,
    merge_spans,
    split_passages,
)
from indichallu.data.schema import ResponseLabel, Split
from indichallu.data.synth.translate_ragtruth import (
    assemble,
    has_mixed_sentence,
    is_refusal,
    join_translations,
    mark_sentences,
    parse_marked,
    plain_sentences,
    to_record,
    uses_markers,
)

CURLY = ("{", "}")
TAG = ("<h>", "</h>")


def response(text, spans=(), rid="7"):
    spans = [RTSpan(text.index(s), text.index(s) + len(s), rel) for s, rel in spans]
    return RTResponse(rid, "3", "train", "good", "m", "Q?", ("P1.", "P2."), text, tuple(spans))


# --- RAGTruth loading


def test_passages_are_split_at_their_numbers():
    assert split_passages("passage 1:A b.\n\npassage 2:C.\n\n") == ("A b.", "C.")
    with pytest.raises(ValueError):
        split_passages("stray passage 1:A")


def test_overlapping_spans_merge_and_conflict_wins():
    merged = merge_spans(
        [RTSpan(0, 5, "baseless"), RTSpan(3, 9, "conflict"), RTSpan(9, 12, "baseless")]
    )
    assert merged == (RTSpan(0, 9, "conflict"), RTSpan(9, 12, "baseless"))  # touching stays apart


def test_load_ragtruth_keeps_one_task_and_checks_span_text(tmp_path):
    sources = [
        {
            "source_id": "1",
            "task_type": "QA",
            "source_info": {"question": "q", "passages": "passage 1:x\n\n"},
        },
        {"source_id": "2", "task_type": "Summary", "source_info": "text"},
    ]
    good = {
        "id": "10",
        "source_id": "1",
        "model": "m",
        "split": "test",
        "quality": "good",
        "response": "It is red.",
        "labels": [{"start": 6, "end": 9, "text": "red", "label_type": "Evident Conflict"}],
    }
    other = dict(good, id="9", source_id="2", labels=[])
    (tmp_path / "s.jsonl").write_text("\n".join(json.dumps(s) for s in sources) + "\n", "utf-8")
    (tmp_path / "r.jsonl").write_text(json.dumps(good) + "\n" + json.dumps(other) + "\n", "utf-8")
    [r] = load_ragtruth(tmp_path / "r.jsonl", tmp_path / "s.jsonl")
    assert (r.response_id, r.passages, r.spans) == ("10", ("x",), (RTSpan(6, 9, "conflict"),))
    good["labels"][0]["text"] = "blue"
    (tmp_path / "r.jsonl").write_text(json.dumps(good) + "\n", "utf-8")
    with pytest.raises(ValueError):
        load_ragtruth(tmp_path / "r.jsonl", tmp_path / "s.jsonl")


# --- marking


def test_spans_are_marked_per_sentence():
    r = response(
        "It is in Gaza Strip. Dr. Lee agreed on Jan. 5.", [("Gaza Strip. Dr. Lee", "baseless")]
    )
    marked = mark_sentences(r, CURLY)
    assert [m.text for m in marked] == ["It is in {Gaza Strip.}", "{Dr. Lee} agreed on Jan. 5."]
    assert [m.relations for m in marked] == [("baseless",), ("baseless",)]


def test_a_response_with_marker_characters_is_refused():
    r = response("A {set} of things.")
    assert uses_markers(r.response, CURLY) and not uses_markers(r.response, TAG)
    with pytest.raises(ValueError):
        mark_sentences(r, CURLY)


# --- parsing translations


def test_markers_are_removed_and_their_text_becomes_the_span():
    p = parse_marked("यह {गाजा पट्टी} में है।", CURLY, 1)
    assert p.text == "यह गाजा पट्टी में है।" and p.text[slice(*p.spans[0])] == "गाजा पट्टी"


def test_spaces_inside_markers_are_tolerated_and_moved_outside():
    p = parse_marked("यह{ गाजा पट्टी }में है।", CURLY, 1)
    assert p.text == "यह गाजा पट्टी में है।" and p.text[slice(*p.spans[0])] == "गाजा पट्टी"
    q = parse_marked("यह < h >गाजा< / h > है।", TAG, 1)
    assert q.text == "यह गाजा है।" and q.text[slice(*q.spans[0])] == "गाजा"


@pytest.mark.parametrize(
    "text",
    [
        "यह गाजा पट्टी में है।",  # lost
        "यह {गाजा} {पट्टी} में है।",  # split in two
        "यह {गाजा {पट्टी}} है।",  # nested
        "यह } गाजा { है।",  # out of order
        "यह {गाजा पट्टी में है।",  # unclosed
        "यह { } गाजा है।",  # around no text
    ],
)
def test_broken_markers_drop_the_sentence(text):
    assert parse_marked(text, CURLY, 1) is None


def test_a_sentence_without_spans_must_not_gain_markers():
    assert parse_marked("कोई {चिह्न} नहीं।", CURLY, 0) is None
    assert parse_marked("कोई  चिह्न नहीं। ", CURLY, 0).text == "कोई चिह्न नहीं।"


# --- assembling answers and records


def test_assemble_joins_sentences_and_shifts_spans():
    r = response("It is red. It costs 5 dollars.", [("red", "conflict"), ("5 dollars", "baseless")])
    marked = mark_sentences(r, CURLY)
    a = assemble(marked, ["यह {लाल} है।", "इसकी कीमत {5 डॉलर} है।"], CURLY)
    assert a.answer == "यह लाल है। इसकी कीमत 5 डॉलर है।"
    assert [(a.answer[s:e], rel) for s, e, rel in a.spans] == [
        ("लाल", "conflict"),
        ("5 डॉलर", "baseless"),
    ]


def test_reordered_pieces_are_fine_when_relations_agree_but_mixed_ones_are_dropped():
    same = response("It is red and big.", [("red", "baseless"), ("big", "baseless")])
    a = assemble(mark_sentences(same, CURLY), ["यह {बड़ा} और {लाल} है।"], CURLY)
    assert [a.answer[s:e] for s, e, _ in a.spans] == ["बड़ा", "लाल"]
    mixed = response("It is red and big.", [("red", "conflict"), ("big", "baseless")])
    assert (
        assemble(mark_sentences(mixed, CURLY), ["यह {बड़ा} और {लाल} है।"], CURLY)
        == "ambiguous relation"
    )
    assert assemble(mark_sentences(same, CURLY), ["यह बड़ा और लाल है।"], CURLY) == "markers broken"


def test_records_are_valid_and_labelled():
    r = response("It is red.", [("red", "conflict")])
    a = assemble(mark_sentences(r, CURLY), ["यह {लाल} है।"], CURLY)
    rec = to_record(r, "hi", Split.TRAIN, "प्रश्न?", ["अनुच्छेद 1।", "अनुच्छेद 2।"], a)
    assert rec.id == "hi-rt7" and rec.source.value == "translated" and rec.split is Split.TRAIN
    assert [(p.passage_id, p.rank, p.score, p.is_gold) for p in rec.retrieved] == [
        ("rt3-p1", 1, None, True),
        ("rt3-p2", 2, None, True),
    ]
    (span,) = rec.labels.spans
    assert (rec.answer[span.start : span.end], span.type, span.relation) == (
        "लाल",
        None,
        "conflict",
    )
    refusal = response("Unable to answer based on given passages.")
    b = assemble(
        mark_sentences(refusal, CURLY), ["दिए गए अनुच्छेदों के आधार पर उत्तर देने में असमर्थ।"], CURLY
    )
    assert (
        to_record(refusal, "hi", Split.VAL, "q", ["p"], b).labels.response is ResponseLabel.REFUSAL
    )
    faithful = response("It is red.")
    c = assemble(mark_sentences(faithful, CURLY), ["यह लाल है।"], CURLY)
    assert (
        to_record(faithful, "hi", Split.VAL, "q", ["p"], c).labels.response
        is ResponseLabel.FAITHFUL
    )


def test_plain_text_is_translated_sentence_by_sentence():
    sents = plain_sentences("Preheat the oven. 2  Wash beets.")
    assert sents == ["Preheat the oven.", "2  Wash beets."]
    assert join_translations(sents, {sents[0]: "ओवन गरम करें। ", sents[1]: "चुकंदर धोएँ।"}) == (
        "ओवन गरम करें। चुकंदर धोएँ।"
    )


def test_a_refusal_opens_the_response():
    assert is_refusal("Unable to answer based on given passages.")
    assert is_refusal("Based on the given passages, I am unable to answer. They cover X only.")
    # RAGTruth 12137: an answer that quotes the refusal in a negation
    assert not is_refusal('Bake it. Therefore, the answer is not "Unable to answer."')
    # an answer that ends by refusing a part of the question
    assert not is_refusal("Wash the beets. Unable to answer based on given passages.")
    assert not is_refusal("")


@pytest.mark.parametrize(
    "text",
    [
        "{क}ि है।",  # the vowel sign left outside its consonant
        "क्{ष} है।",  # a conjunct split after the virama
        "{ক}্ষ আছে।",  # a Bengali conjunct split before the virama
        "{e}́ x.",  # removing the marker joins e + U+0301: not NFC
    ],
)
def test_a_span_edge_inside_a_character_cluster_is_broken(text):
    assert parse_marked(text, CURLY, 1) is None


def test_span_edges_between_clusters_are_kept():
    p = parse_marked("{कि} {क्ष} {ক্ষ}", CURLY, 3)
    assert [p.text[a:b] for a, b in p.spans] == ["कि", "क्ष", "ক্ষ"]
    # Tamil has no conjunct clusters: a span may start after the pulli
    assert parse_marked("க்{ஷ}", CURLY, 1).spans == ((2, 3),)


def test_mixed_relations_are_found_per_sentence():
    mixed = response("It is red and big. Fine.", [("red", "conflict"), ("big", "baseless")])
    apart = response("It is red. It is big.", [("red", "conflict"), ("big", "baseless")])
    assert has_mixed_sentence(mixed) and not has_mixed_sentence(apart)
