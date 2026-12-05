"""T49 / D-034: the typed ENTITY / LOCATION verifier and the entity injector (no model
download: a stand-in NER model finds names from a fixed list)."""

import random

import numpy as np
import pytest

from indichallu.data.schema import Record, SpanType, TypedChecks, Verdict
from indichallu.data.synth.inject import entity_pool, inject_entity
from indichallu.detection.aggregate import Thresholds
from indichallu.detection.detector import Detector
from indichallu.detection.typed.entity import (
    HFNERModel,
    NERSpan,
    check_entities,
    name_in,
    same_name,
    skeleton,
    to_spans,
)
from indichallu.detection.typed.fuse import check_claim


class ListNER:
    """Finds every occurrence of the names it knows (label by name)."""

    def __init__(self, names):
        self.names = names  # text -> label
        self.calls = 0

    def predict(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            found = []
            for name, label in self.names.items():
                i = t.find(name)
                if i >= 0:
                    found.append(NERSpan(i, i + len(name), name, label))
            out.append(sorted(found, key=lambda n: n.start))
        return out


class EntailAll:
    def predict(self, pairs):
        return np.array([[0.9, 0.05, 0.05] for _ in pairs])


@pytest.mark.parametrize(
    "a, b, same",
    [
        ("मुंबई", "मुम्बई", True),  # anusvara vs nasal + virama
        ("कलकत्ता", "कोलकाता", True),  # old and new spelling, skeletons 0.89 similar
        ("কলকাতা", "कोलकाता", True),  # Bengali script, transliterated first
        ("गांधी", "गाँधी", True),  # chandrabindu
        ("IBM", "ibm", True),
        ("राम", "रोम", False),  # short: vowels must agree (Ram vs Rome)
        ("दिल्ली", "मुंबई", False),
        ("पटना", "पुणे", False),
    ],
)
def test_same_name_up_to_spelling_and_script(a, b, same):
    assert same_name(a, b) is same


def test_skeleton_drops_vowel_signs_and_spaces():
    assert skeleton("महात्मा गांधी") == skeleton("महातमा गाधी")
    assert skeleton("।") == ""


def test_a_name_is_found_in_running_evidence_text():
    ev = ["वह मुम्बई में रहता था। बाद में महात्मा गाँधी से मिले।"]
    assert name_in("मुंबई", ev) and name_in("महात्मा गांधी", ev)
    assert not name_in("दिल्ली", ev)
    assert name_in("।", ev)  # nothing checkable is never a mismatch


def test_check_entities_types_places_and_people():
    ner = ListNER({"मुंबई": "LOC", "नेहरू": "PER"})
    c = check_entities("नेहरू मुंबई गए", ["नेहरू दिल्ली गए"], ner=ner)
    assert c.result == "mismatch"
    assert [(n.text, n.type) for n in c.mismatched] == [("मुंबई", SpanType.LOCATION)]
    assert [n.type for n in c.matched] == [SpanType.ENTITY]
    assert check_entities("वह गया", ["वह गया"], names=[]).result is None
    with pytest.raises(ValueError, match="names or a NER model"):
        check_entities("x", ["y"])


def test_entity_spans_in_answer_offsets_and_dates_left_to_the_temporal_check():
    claim = "10 मई 1857 को वह मुंबई गया"
    names = ListNER({"मुंबई": "LOC", "मई": "LOC"}).predict([claim])[0]  # month tagged as a place
    r = check_claim(
        claim,
        5,
        ["10 जून 1857 को वह दिल्ली गया"],
        "hi",
        verifiers=("numeric", "temporal", "entity"),
        names=names,
    )
    assert r.checks == TypedChecks(numeric=None, temporal="mismatch", entity="mismatch")
    got = [(claim[s.start - 5 : s.end - 5], s.type, s.verifier) for s in r.spans]
    assert got == [("मई", SpanType.TEMPORAL, "temporal"), ("मुंबई", SpanType.LOCATION, "entity")]
    with pytest.raises(ValueError, match="needs the claim's names or a NER model"):
        check_claim(claim, 0, [], "hi", verifiers=("entity",))


def rec(answer, passages):
    return Record.model_validate(
        {
            "id": "hi-q000001-h",
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "वे कहाँ गए?",
            "retrieved": [
                {
                    "passage_id": f"hi-p{i}",
                    "text": t,
                    "score": 0.9,
                    "rank": i + 1,
                    "is_gold": i == 0,
                }
                for i, t in enumerate(passages)
            ],
            "answer": answer,
        }
    )


def test_the_detector_catches_a_swapped_place_that_nli_entails():
    ner = ListNER({"मुंबई": "LOC", "दिल्ली": "LOC", "नेहरू": "PER"})
    det = Detector(
        EntailAll(),
        "hi",
        Thresholds(0.5, 0.5),
        typed=("numeric", "entity"),
        typed_scope="all",
        ner=ner,
    )
    out = det.detect(rec("नेहरू मुंबई गए। वे लौट आए।", ["नेहरू दिल्ली गए। वे लौट आए।"]))
    assert ner.calls == 1  # one NER call for all claims of an answer
    bad = [c for c in out.claims if c.verdict is not Verdict.SUPPORTED]
    assert len(bad) == 1 and bad[0].type is SpanType.LOCATION
    (s,) = bad[0].typed_spans
    assert out.answer[s.start : s.end] == "मुंबई" and s.verifier == "entity"
    with pytest.raises(ValueError, match="needs a NER model"):
        Detector(EntailAll(), "hi", Thresholds(), typed=("entity",))


def test_from_config_needs_a_ner_section_for_the_entity_check():
    from indichallu.detection.detector import load_detection_config

    cfg = load_detection_config("m1")
    cfg["typed"] = {"verifiers": ["numeric", "entity"], "scope": "all"}
    with pytest.raises(ValueError, match="'ner' section"):
        Detector.from_config(cfg, "hi", nli=EntailAll())
    det = Detector.from_config(cfg, "hi", nli=EntailAll(), ner=ListNER({}))
    assert det.typed == ("numeric", "entity")


def test_pipeline_output_becomes_trimmed_spans():
    text = "नेहरू ने मुंबई में भाषण दिया"
    found = [
        {"entity_group": "PER", "start": 0, "end": 6},  # trailing space trimmed
        {"entity_group": "LOC", "start": text.index("मुंबई"), "end": text.index("मुंबई") + 5},
        {"entity_group": "MISC", "start": 0, "end": 3},  # not in the taxonomy: dropped
    ]
    assert [(s.text, s.label) for s in to_spans(text, found)] == [("नेहरू", "PER"), ("मुंबई", "LOC")]
    m = object.__new__(HFNERModel)  # no download: a stand-in pipeline
    m.batch_size = 2
    m.pipe = lambda texts, batch_size: [{"entity_group": "LOC", "start": 0, "end": 5}]
    assert [s.text for s in m.predict(["मुंबई"])[0]] == ["मुंबई"]  # single text: flat output
    assert m.predict([]) == []


def test_entity_injection_swaps_a_name_for_one_absent_from_the_evidence():
    sentence = "नेहरू मुंबई गए"
    names = ListNER({"नेहरू": "PER", "मुंबई": "LOC"}).predict([sentence])[0]
    pool = entity_pool(
        [
            NERSpan(0, 1, t, label)
            for t, label in [
                ("मुम्बई", "LOC"),
                ("दिल्ली", "LOC"),
                ("पटना", "LOC"),
                ("नेहरू", "PER"),
                ("मुंबई", "LOC"),
            ]
        ]
    )
    assert pool == {"LOC": ["मुम्बई", "दिल्ली", "पटना"], "PER": ["नेहरू"]}  # one per skeleton
    evidence = ["नेहरू मुंबई गए। वे दिल्ली नहीं गए।"]
    out = inject_entity(sentence, random.Random(0), names, pool, evidence)
    assert out is not None and out.type is SpanType.LOCATION
    assert out.original == "मुंबई" and out.replacement == "पटना"  # not a variant, not in evidence
    assert out.text[out.start : out.end] == "पटना" and out.text == "नेहरू पटना गए"
    assert inject_entity(sentence, random.Random(0), names, {"PER": ["नेहरू"]}, evidence) is None


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_hf_ner_passes_the_chosen_device_to_the_pipeline(device):
    """Codex on #43: an explicit CUDA device must reach the pipeline, not fall back to CPU."""
    seen = []
    m = HFNERModel(
        "ai4bharat/IndicNER",
        "b56cb5e9bdf37cb0d653e658b3d4dbe563bebf34",
        device=device,
        build=lambda model_id, revision, dev: seen.append((model_id, revision, dev)) or "pipe",
    )
    assert seen == [("ai4bharat/IndicNER", "b56cb5e9bdf37cb0d653e658b3d4dbe563bebf34", device)]
    assert m.device == device and m.pipe == "pipe"


def test_injection_keeps_short_names_that_differ_in_their_vowels():
    """Codex on #43: राम and रोम are different names to the verifier, so the injector keeps
    both in the pool and may swap one for the other."""
    pool = entity_pool([NERSpan(0, 3, "राम", "PER"), NERSpan(0, 3, "रोम", "PER")])
    assert pool == {"PER": ["राम", "रोम"]}
    names = ListNER({"राम": "PER"}).predict(["राम आए"])[0]
    out = inject_entity("राम आए", random.Random(0), names, pool, ["राम आए थे"])
    assert out is not None and out.replacement == "रोम" and out.type is SpanType.ENTITY


def test_sub_word_pieces_become_whole_names():
    """The first entity-pilot run: IndicNER's simple aggregation returned pieces such as स and
    शील कोइरा for सुशील कोइराला, and a piece never matches a whole evidence word."""
    text = "सुशील कोइराला ने माता जी से कहा"
    i = text.index("शील")
    found = [
        {"entity_group": "PER", "start": 0, "end": 1},  # स
        {"entity_group": "PER", "start": i, "end": i + 9},  # शील कोइरा
        {"entity_group": "LOC", "start": text.index("माता"), "end": text.index("माता") + 2},  # मा
    ]
    spans = to_spans(text, found)
    assert [(s.text, s.label) for s in spans] == [("सुशील कोइराला", "PER"), ("माता", "LOC")]
    for s in spans:
        assert text[s.start : s.end] == s.text
    # a faithful sentence names nothing the evidence lacks once the names are whole words
    assert check_entities(text, [text], names=spans).result == "match"


def test_adjacent_names_merge_only_with_the_same_label_and_a_plain_gap():
    text = "राम मोहन और पटना"
    found = [
        {"entity_group": "PER", "start": 0, "end": 3},
        {"entity_group": "PER", "start": 4, "end": 9},
        {"entity_group": "LOC", "start": text.index("पटना"), "end": len(text)},
    ]
    assert [(s.text, s.label) for s in to_spans(text, found)] == [
        ("राम मोहन", "PER"),
        ("पटना", "LOC"),
    ]
    # different labels side by side stay apart
    found = [
        {"entity_group": "PER", "start": 0, "end": 3},
        {"entity_group": "LOC", "start": 4, "end": 9},
    ]
    assert [s.label for s in to_spans(text, found)] == ["PER", "LOC"]
