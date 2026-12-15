"""C3 aligner pairs (PLAN T63, DECISIONS D-053)."""

import json
from collections import Counter

import pytest

from indichallu.data.loaders.indicqa import IndicQA, Passage
from indichallu.data.schema import Record, Split
from indichallu.data.split import SplitConfig, split_dataset
from indichallu.data.synth.aligner_pairs import (
    NLIPair,
    best_window,
    check_groups,
    counts,
    indicqa_pairs,
    load_xnli,
    ragtruth_pairs,
    read_pairs,
    write_pairs,
    xnli_pairs,
)
from indichallu.detection.align import premise_windows, window_ranges

R = {Split.TRAIN: 0.6, Split.VAL: 0.2, Split.TEST: 0.2}


def _ds(n=30):
    passages = []
    for i in range(n):
        text = (
            f"परिचय वाक्य संख्या {i} यहाँ है। योजना {i + 2} वर्ष पुरानी है। "
            f"यह शहर नदी के किनारे बसा है। मंदिर सन् {1900 + i} में बना था। अंतिम वाक्य यहाँ लिखा है। "
            "देश 1947 में आज़ाद हुआ।"  # in every passage: never an off-topic neutral for itself
        )
        passages.append(Passage(f"hi-p{i:010d}", "hi", "", text))  # IndicQA titles are empty
    return IndicQA("hi", passages, [])


def test_window_ranges_match_premise_windows():
    text = "एक वाक्य है। दो वाक्य है। तीन वाक्य है। चार वाक्य है। पाँच वाक्य है। छह वाक्य है।"
    from indichallu.text.sentseg import sentences

    sents = [s.text for s in sentences(text, "hi")]
    for size, stride in ((3, 1), (3, 2), (2, 2), (6, 1)):
        expected = premise_windows(text, "hi", size, stride)
        assert [
            " ".join(sents[a:b]) for a, b in window_ranges(len(sents), size, stride)
        ] == expected
    with pytest.raises(ValueError):
        window_ranges(5, 2, 3)


def test_indicqa_pairs_are_balanced_inside_their_split_and_reproducible():
    ds = _ds()
    assignment = split_dataset(ds, SplitConfig(13, R))
    pairs, stats = indicqa_pairs(ds, assignment, Split.TRAIN, seed=13, stride=2)
    assert pairs == indicqa_pairs(ds, assignment, Split.TRAIN, seed=13, stride=2)[0]
    labels = Counter(p.label for p in pairs)
    assert (
        labels["entailment"]
        == labels["contradiction"]
        == labels["neutral"]
        == stats["sentences used"]
        > 0
    )
    train_ids = set(assignment.passages(Split.TRAIN))
    assert {p.group for p in pairs} <= train_ids and {p.split for p in pairs} == {"train"}
    kinds = Counter(p.kind for p in pairs)
    assert kinds["near-topic"] and kinds["off-topic"]  # both kinds of neutral occur
    assert "skipped: no window for a neutral pair" not in stats
    for e, c, n in zip(pairs[::3], pairs[1::3], pairs[2::3], strict=True):
        assert (e.label, c.label, n.label) == ("entailment", "contradiction", "neutral")
        assert e.hypothesis in e.premise  # the sentence is in its window
        assert c.premise == e.premise and c.hypothesis != e.hypothesis
        assert c.kind in ("injected-NUMERICAL", "injected-TEMPORAL")
        assert n.hypothesis == e.hypothesis and e.hypothesis not in n.premise
        passage = ds.passage(e.group).text
        assert (n.premise in passage) == (n.kind == "near-topic")


def test_indicqa_val_pairs_never_share_a_passage_with_train():
    ds = _ds()
    assignment = split_dataset(ds, SplitConfig(13, R))
    train = indicqa_pairs(ds, assignment, Split.TRAIN, seed=13)[0]
    val = indicqa_pairs(ds, assignment, Split.VAL, seed=13)[0]
    check_groups(train, val)
    val_text = {ds.passage(pid).text for pid in assignment.passages(Split.VAL)}
    assert not any(p.premise in t for p in train for t in val_text)  # off-topic stays in split
    with pytest.raises(ValueError, match="both train and val"):
        check_groups(train, [NLIPair(**{**train[0].__dict__, "split": "val"})])


def _rt(rid, answer, spans, response="hallucinated", split="train"):
    passages = [
        "दिल्ली भारत की राजधानी है। यहाँ लाल किला है। यमुना नदी शहर से बहती है।",
        "मुंबई में समुद्र है। मुंबई की आबादी बहुत बड़ी है। यहाँ फ़िल्में बनती हैं।",
    ]
    return Record.model_validate(
        {
            "id": f"hi-{rid}",
            "lang": "hi",
            "split": split,
            "source": "translated",
            "question": "दिल्ली के बारे में बताइए",
            "retrieved": [
                {
                    "passage_id": f"rt-{rid}-{k}",
                    "text": t,
                    "score": None,
                    "rank": k + 1,
                    "is_gold": True,
                }
                for k, t in enumerate(passages)
            ],
            "answer": answer,
            "labels": {"response": response, "spans": spans},
        }
    )


def _span(answer, piece, relation):
    s = answer.index(piece)
    return {"start": s, "end": s + len(piece), "type": None, "relation": relation}


def test_ragtruth_sentences_get_labels_from_their_spans():
    a = "दिल्ली भारत की राजधानी है। दिल्ली में ताज महल है। मुंबई की आबादी बहुत छोटी है। ठीक।"
    rec = _rt("1", a, [_span(a, "ताज महल", "baseless"), _span(a, "बहुत छोटी", "conflict")])
    pairs, stats = ragtruth_pairs([rec], "hi", Split.TRAIN, stride=2)
    assert [(p.label, p.kind) for p in pairs] == [
        ("entailment", "span-free"),
        ("neutral", "baseless"),
        ("contradiction", "conflict"),
    ]
    assert stats["skipped: short sentence"] == 1  # "ठीक।"
    assert "दिल्ली भारत की राजधानी है।" in pairs[0].premise  # best-overlap window
    assert "मुंबई की आबादी" in pairs[2].premise
    assert {p.group for p in pairs} == {"hi-1"} and {p.source for p in pairs} == {"ragtruth"}
    assert ragtruth_pairs([rec], "hi", Split.VAL)[0] == []  # other split: nothing


def test_ragtruth_refusals_and_spans_without_relation_are_skipped():
    a = "दिल्ली भारत की राजधानी है।"
    refusal = _rt("2", "मैं इसका उत्तर नहीं दे सकता।", [], response="refusal")
    untyped = _rt("3", a, [_span(a, "राजधानी", None)])
    pairs, stats = ragtruth_pairs([refusal, untyped], "hi", Split.TRAIN)
    assert pairs == []
    assert stats["skipped: refusal"] == 1 and stats["skipped: span without relation"] == 1


def test_best_window_counts_native_and_ascii_digits_as_one_token():
    windows = ["योजना १२ वर्ष की है।", "योजना पुरानी है।"]
    assert best_window("योजना 12 वर्ष", windows, "hi") == 0
    assert best_window("कुछ और", windows, "hi") == 0  # nothing shared: first window


def test_xnli_sample_is_stratified_seeded_and_skips_bad_rows(tmp_path):
    rows = [
        {"premise": f"आधार {i // 3}", "hypothesis": f"दावा {i}", "label": i % 3} for i in range(30)
    ]
    rows += [
        {"premise": "", "hypothesis": "x", "label": 0},
        {"premise": "a", "hypothesis": "b", "label": -1},
    ]
    rows += [dict(rows[0]), {**rows[1], "label": 2}]  # repeats, even with another label
    path = tmp_path / "xnli.json"
    path.write_text(json.dumps({"train": rows}, ensure_ascii=False), encoding="utf-8")
    loaded = load_xnli(path)
    pairs, stats = xnli_pairs(loaded, "hi", Split.TRAIN, per_label=4, seed=13)
    assert Counter(p.label for p in pairs) == {"entailment": 4, "neutral": 4, "contradiction": 4}
    assert pairs == xnli_pairs(loaded, "hi", Split.TRAIN, per_label=4, seed=13)[0]
    assert pairs != xnli_pairs(loaded, "hi", Split.TRAIN, per_label=4, seed=14)[0]
    assert stats["skipped: empty text"] == 1 and stats["skipped: unknown label"] == 1
    assert stats["skipped: repeated pair"] == 2
    everything = xnli_pairs(loaded, "hi", Split.VAL, per_label=None, seed=13)[0]
    assert len(everything) == 30 and {p.split for p in everything} == {"val"}
    # pairs sharing a premise share a group, so they stay together
    assert len({p.group for p in everything}) == 10
    path.write_text(json.dumps({"train": [], "dev": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="one top-level split key"):
        load_xnli(path)


def test_pairs_round_trip_and_hash_is_stable(tmp_path):
    ds = _ds(10)
    assignment = split_dataset(ds, SplitConfig(13, R))
    pairs = indicqa_pairs(ds, assignment, Split.TRAIN, seed=13)[0]
    n, sha = write_pairs(pairs, tmp_path / "a.jsonl")
    assert (n, sha) == write_pairs(pairs, tmp_path / "b.jsonl")
    assert list(read_pairs(tmp_path / "a.jsonl")) == pairs
    c = counts(pairs)
    assert sum(c["labels"]["hi"]["indicqa"].values()) == n
    with pytest.raises(ValueError, match="unknown label"):
        NLIPair("p", "h", "entail", "hi", "train", "indicqa", "copy", "g")


def test_a_sentence_repeated_in_other_passages_is_never_their_neutral():
    ds = _ds()
    assignment = split_dataset(ds, SplitConfig(13, R))
    pairs, stats = indicqa_pairs(ds, assignment, Split.TRAIN, seed=13, near_topic_share=0.0)
    repeated = "देश 1947 में आज़ाद हुआ।"
    neutrals = [p for p in pairs if p.label == "neutral"]
    assert neutrals and all(p.hypothesis not in p.premise for p in neutrals)
    # the repeated sentence still gets off-topic neutrals: windows of other passages without it
    assert any(p.hypothesis == repeated and p.kind == "off-topic" for p in neutrals)
    assert stats["neutral off-topic"] == len(neutrals)


def test_ragtruth_val_responses_sharing_a_train_passage_and_blank_passages_are_skipped():
    a = "दिल्ली भारत की राजधानी है।"
    rec = _rt("4", a, [], response="faithful", split="val")
    shared = {rec.retrieved[0].text}
    pairs, stats = ragtruth_pairs([rec], "hi", Split.VAL, exclude_passages=shared)
    assert pairs == [] and stats["skipped: passage shared with train"] == 1
    blank = rec.model_copy(
        update={"retrieved": [rec.retrieved[0].model_copy(update={"text": " "}), rec.retrieved[1]]}
    )
    pairs, _ = ragtruth_pairs([blank], "hi", Split.VAL)
    assert len(pairs) == 1 and pairs[0].premise.strip()  # the blank passage gave no window
    # a blank passage in both splits is not a shared passage (CodeRabbit on #102)
    pairs, stats = ragtruth_pairs([blank], "hi", Split.VAL, exclude_passages={" ", ""})
    assert len(pairs) == 1 and "skipped: passage shared with train" not in stats


def test_check_groups_refuses_a_premise_text_in_both_splits():
    base = NLIPair(
        "एक ही अनुच्छेद", "दावा", "entailment", "hi", "train", "ragtruth", "span-free", "hi-1"
    )
    other = NLIPair(**{**base.__dict__, "split": "val", "group": "hi-2"})
    with pytest.raises(ValueError, match="premises in both train and val"):
        check_groups([base], [other])
    xnli = NLIPair(**{**base.__dict__, "source": "indicxnli", "kind": "xnli", "group": "x1"})
    check_groups([xnli], [NLIPair(**{**xnli.__dict__, "split": "val", "group": "x2"})])


def test_written_pair_files_are_readable_by_others(tmp_path):
    ds = _ds(10)
    assignment = split_dataset(ds, SplitConfig(13, R))
    write_pairs(indicqa_pairs(ds, assignment, Split.TRAIN, seed=13)[0], tmp_path / "a.jsonl")
    assert (tmp_path / "a.jsonl").stat().st_mode & 0o777 == 0o644
