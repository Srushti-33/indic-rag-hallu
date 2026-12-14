"""T49 / D-034: the entity pilot (IndicNER name swaps), with a stand-in NER model."""

import importlib.util
import sys
from pathlib import Path

import pytest

from indichallu.data.loaders.indicqa import IndicQA, Passage, QAPair
from indichallu.data.schema import RetrievedPassage, SpanType, Split
from indichallu.data.split import SplitConfig, split_dataset
from indichallu.data.synth import pilot
from indichallu.data.synth.pilot import build_pilot, candidate_sentences, entity_injector
from indichallu.detection.typed.entity import NERSpan, name_in

CITIES = (
    "दिल्ली मुंबई पटना पुणे चेन्नई कोलकाता जयपुर लखनऊ भोपाल इंदौर "
    "नागपुर सूरत कानपुर आगरा वाराणसी अमृतसर शिमला देहरादून रांची रायपुर"
).split()
R = {Split.TRAIN: 0.6, Split.VAL: 0.2, Split.TEST: 0.2}


class CityNER:
    def __init__(self):
        self.calls = 0

    def predict(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            found = []
            for c in CITIES:
                i = t.find(c)
                if i >= 0:
                    found.append(NERSpan(i, i + len(c), c, "LOC"))
            out.append(sorted(found, key=lambda n: n.start))
        return out


def dataset():
    passages, questions = [], []
    for i, city in enumerate(CITIES):
        pid = f"hi-p{i:010d}"
        text = f"परिचय वाक्य {i} है। नेता {city} गए थे।"
        passages.append(Passage(pid, "hi", f"लेख {i}", text))
        start = text.index(city)
        questions.append(
            QAPair(
                f"hi-q{i:06d}",
                "hi",
                f"नेता {i} कहाँ गए?",
                pid,
                "SHORT",
                True,
                "unique",
                city,
                start,
                start + len(city),
                start,
            )
        )
    ds = IndicQA("hi", passages, questions)
    retrieved = {
        q.qa_id: [
            RetrievedPassage(
                passage_id=q.gold_passage_id,
                text=ds.passage(q.gold_passage_id).text,
                score=0.9,
                rank=1,
                is_gold=True,
            )
        ]
        for q in ds.questions
    }
    return ds, split_dataset(ds, SplitConfig(13, R)), retrieved


def test_candidate_sentences_follow_the_pilot_order():
    ds, split, retrieved = dataset()
    sents = candidate_sentences(ds, split, retrieved, splits=(Split.VAL,))[Split.VAL]
    val_q = [
        q
        for q in sorted(ds.questions, key=lambda q: q.qa_id)
        if split.of_passage(q.gold_passage_id) is Split.VAL
    ]
    assert len(sents) == len(val_q) > 0
    assert all(s.strip().endswith("गए थे।") for s in sents)


def test_entity_pilot_swaps_a_place_for_one_the_evidence_lacks():
    ds, split, retrieved = dataset()
    splits = (Split.VAL, Split.TEST)
    ner = CityNER()
    injector = entity_injector(ner, candidate_sentences(ds, split, retrieved, splits=splits))
    assert ner.calls == 1  # every candidate sentence tagged in one call
    records, stats = build_pilot(
        ds,
        split,
        retrieved,
        splits=splits,
        injector=injector,
        nothing_to_inject="nothing to inject (no name)",
    )
    assert records and stats["injected LOCATION"] == len(records) // 2
    for f, h in zip(records[::2], records[1::2], strict=True):
        (span,) = h.labels.spans
        assert span.type is SpanType.LOCATION
        new = h.answer[span.start : span.end]
        assert new in CITIES and new not in f.answer
        assert not name_in(new, [p.text for p in h.retrieved])  # unsupported by construction
    assert ner.calls == 1  # no extra NER calls while building


def test_the_typed_pilot_is_unchanged_by_the_injector_option():
    ds, split, retrieved = dataset()
    default, _ = build_pilot(ds, split, retrieved)
    explicit, _ = build_pilot(ds, split, retrieved, injector=pilot.typed_injector(ds.lang))
    assert [r.model_dump() for r in default] == [r.model_dump() for r in explicit]


def test_the_val_script_needs_the_entity_config_for_the_entity_pilot():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("rve", root / "scripts" / "run_val_eval.py")
    rve = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rve)
    with pytest.raises(SystemExit):
        rve.main(["--pilot", "entity", "--detection", "m1"])


def test_replacement_names_come_from_the_same_split():
    """Codex on #44: with VAL and TEST built together, a VAL answer borrows only VAL names."""
    ds, split, retrieved = dataset()
    splits = (Split.VAL, Split.TEST)
    by_split = candidate_sentences(ds, split, retrieved, splits=splits)
    assert set(by_split) == set(splits) and all(by_split.values())
    records, _ = build_pilot(
        ds, split, retrieved, splits=splits, injector=entity_injector(CityNER(), by_split)
    )
    for h in records[1::2]:
        (span,) = h.labels.spans
        new = h.answer[span.start : span.end]
        assert any(new in s for s in by_split[h.split])  # a name from the record's own split
