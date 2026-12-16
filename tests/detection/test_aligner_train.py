"""Pure parts of the C3 aligner trainer (T63, D-053): batches, labels, scores, selection;
and the C5 arms and their paired comparison (T73, D-056)."""

from collections import Counter

import numpy as np
import pytest

from indichallu.data.synth.aligner_pairs import NLIPair
from indichallu.detection.aligner_train import (
    C5_ARMS,
    Candidate,
    Recipe,
    breakdown,
    c5_train_indices,
    check_candidate,
    head_label_ids,
    length_grouped_batches,
    normalise_pairs,
    optimizer_steps,
    paired_gap,
    rank_auroc,
    scores,
    select,
    selection_score,
)


def cand(**kw):
    base = dict(
        name="c", model_id="m", revision="r", licence="MIT", lr=2e-5, batch_size=16, grad_accum=2
    )
    return Candidate(**{**base, **kw})


def pair(label, lang="hi", source="ragtruth", kind="k", premise="प", hypothesis="ह"):
    return NLIPair(premise, hypothesis, label, lang, "val", source, kind, f"g-{label}")


def test_candidate_batches_must_make_the_effective_batch():
    check_candidate(cand(), Recipe())
    check_candidate(cand(batch_size=8, grad_accum=4), Recipe())
    with pytest.raises(ValueError, match="effective batch 32"):
        check_candidate(cand(batch_size=16, grad_accum=1), Recipe())
    with pytest.raises(ValueError, match="pinned revision"):
        cand(revision=" ")
    with pytest.raises(ValueError, match="warmup_ratio"):
        Recipe(warmup_ratio=1.0)
    # a bad interval would train zero steps or divide by zero (CodeRabbit on #103)
    for bad in ({"length_group": -1}, {"log_every": 0}, {"guard_from_steps": 0}):
        with pytest.raises(ValueError, match="bad recipe"):
            Recipe(**bad)
    with pytest.raises(ValueError, match="max_skipped_share"):
        Recipe(max_skipped_share=1.5)


def test_head_labels_are_matched_by_name_and_other_heads_are_replaced():
    assert head_label_ids({"0": "entailment", "1": "neutral", "2": "contradiction"}, 3) == [0, 1, 2]
    assert head_label_ids({0: "NEUTRAL", 1: "CONTRADICTION", 2: "ENTAILMENT"}, 3) == [2, 0, 1]
    assert head_label_ids({0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}, 3) is None
    assert head_label_ids({0: "entailment", 1: "not_entailment"}, 2) is None


def test_batches_cover_every_index_once_change_by_epoch_and_group_lengths():
    lengths = [int(x) for x in np.random.default_rng(0).integers(1, 500, 203)]
    e0 = length_grouped_batches(lengths, 8, seed=13, epoch=0, group=5)
    e1 = length_grouped_batches(lengths, 8, seed=13, epoch=1, group=5)
    for b in (e0, e1):
        assert sorted(i for batch in b for i in batch) == list(range(203))
        for batch in b:  # cut from a length-sorted group
            assert [lengths[i] for i in batch] == sorted((lengths[i] for i in batch), reverse=True)
    assert e0 != e1
    assert e0 == length_grouped_batches(lengths, 8, seed=13, epoch=0, group=5)
    # 203 pairs, groups of 40: five full groups of 5 batches, then 3 pairs in one batch
    assert len(e0) == 26
    c = cand(batch_size=8, grad_accum=4, name="x")
    # 26 batches, 4 per optimizer step: 7 steps per epoch, 2 epochs
    assert optimizer_steps(203, c, Recipe(effective_batch=32, length_group=5)) == 2 * 7


def test_pairs_are_normalised_as_the_aligner_normalises():
    ((p, h),) = normalise_pairs([pair("entailment", premise="आयु २१ वर्ष", hypothesis="२१")])
    assert p == "आयु 21 वर्ष" and h == "21"
    ((p2, _),) = normalise_pairs([pair("entailment", premise="आयु २१ वर्ष")], ascii_digits=False)
    assert "२१" in p2


def test_scores_auroc_f1_and_single_class_groups():
    pairs = [pair("entailment"), pair("neutral"), pair("contradiction"), pair("entailment")]
    perfect = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.7, 0.2, 0.1]])
    s = scores(pairs, perfect)
    assert s["auroc_entail"] == 1.0 and s["auroc_contradict"] == 1.0
    assert s["macro_f1"] == 1.0 and s["accuracy"] == 1.0
    assert s["labels"] == {"entailment": 2, "neutral": 1, "contradiction": 1}
    one = scores(pairs[:1], perfect[:1])
    assert one["auroc_entail"] is None and one["auroc_contradict"] is None
    with pytest.raises(ValueError, match="4 pairs but 3"):
        scores(pairs, perfect[:3])


def test_selection_reads_ragtruth_val_only_macro_over_languages():
    pairs = [
        pair("entailment", "hi"),
        pair("neutral", "hi"),
        pair("entailment", "mr"),
        pair("contradiction", "mr"),
        pair("entailment", "hi", source="indicqa"),
        pair("neutral", "hi", source="indicqa"),
    ]
    probs = np.array(
        [
            [0.9, 0.1, 0.0],
            [0.1, 0.9, 0.0],  # hi: AUROC 1
            [0.2, 0.0, 0.8],
            [0.8, 0.0, 0.2],  # mr: AUROC 0
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],  # indicqa: AUROC 0, never read by selection
        ]
    )
    b = breakdown(pairs, probs)
    assert set(b["by_source"]) == {"indicqa", "ragtruth"}
    assert b["by_source"]["indicqa"]["by_kind"]["k"]["n"] == 2
    sel = selection_score(b)
    assert sel["langs"] == ["hi", "mr"] and sel["per_lang"] == {"hi": 1.0, "mr": 0.0}
    assert sel["value"] == 0.5
    with pytest.raises(ValueError, match="no ragtruth"):
        selection_score(breakdown(pairs[4:], probs[4:]))
    with pytest.raises(ValueError, match="one label only"):
        selection_score(breakdown(pairs[:3], probs[:3]))


def test_select_ties_at_three_decimals_go_to_the_smaller_model():
    def row(name, value, n, langs=("hi", "mr")):
        return {"name": name, "n_params": n, "selection": {"value": value, "langs": list(langs)}}

    out = select([row("large", 0.8121, 500), row("base", 0.8118, 200), row("mid", 0.80, 300)])
    assert [r["name"] for r in out["ranking"]] == ["base", "large", "mid"]
    assert out["selected"] == "base" and out["langs"] == ["hi", "mr"]
    assert select([row("large", 0.8126, 500), row("base", 0.8118, 200)])["selected"] == "large"
    with pytest.raises(ValueError, match="different languages"):
        select([row("a", 0.8, 1), row("b", 0.7, 2, langs=("hi",))])
    with pytest.raises(ValueError, match="twice"):
        select([row("a", 0.8, 1), row("a", 0.7, 2)])
    with pytest.raises(ValueError, match="no candidates"):
        select([])


def c5_pool():
    """Train pairs in three languages; Hindi has fewer of each kind than the pool."""
    out = []
    for lang, n in (("hi", 2), ("mr", 4), ("ta", 5)):
        for source, kind in (("indicxnli", "xnli"), ("indicqa", "copy"), ("indicqa", "off-topic")):
            for label in ("entailment", "neutral", "contradiction"):
                for i in range(n):
                    out.append(
                        NLIPair("प", "ह", label, lang, "train", source, kind, f"{lang}-{kind}-{i}")
                    )
    return out


def test_c5_arms_have_the_same_size_and_make_up():
    pairs = c5_pool()
    own = c5_train_indices(pairs, "source-only", "hi", seed=13)
    matched = c5_train_indices(pairs, "size-matched", "hi", seed=13)
    assert {pairs[i].lang for i in own} == {"hi"} and len(own) == 2 * 9
    assert len(matched) == len(own) == len(set(matched))

    def make_up(idx):
        return Counter((pairs[i].source, pairs[i].kind, pairs[i].label) for i in idx)

    assert make_up(matched) == make_up(own)
    assert len({pairs[i].lang for i in matched}) > 1  # drawn from every language
    assert matched == c5_train_indices(pairs, "size-matched", "hi", seed=13)  # seeded
    assert matched != c5_train_indices(pairs, "size-matched", "hi", seed=14)
    assert C5_ARMS == ("source-only", "size-matched")
    with pytest.raises(ValueError, match="unknown C5 arm"):
        c5_train_indices(pairs, "all", "hi", seed=13)
    with pytest.raises(ValueError, match="no train pairs"):
        c5_train_indices(pairs, "source-only", "bn", seed=13)


def test_rank_auroc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200).astype(bool)
    s = np.round(rng.random(200), 1)  # many ties
    assert rank_auroc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert rank_auroc(np.ones(3, bool), np.arange(3)) is None


def test_paired_gap_is_b_minus_a_with_a_group_bootstrap_interval():
    rng = np.random.default_rng(1)
    y = np.tile([True, False], 100)
    a = rng.random(200)  # chance
    b = y + rng.normal(0, 0.5, 200)  # informative
    groups = [f"g{i // 4}" for i in range(200)]
    g = paired_gap(y, a, b, groups, n_boot=300, level=0.95, seed="s")
    assert g["gap"] == pytest.approx(rank_auroc(y, b) - rank_auroc(y, a))
    assert g["groups"] == 50 and g["dropped"] == 0
    assert g["ci"][0] < g["gap"] < g["ci"][1] and g["ci"][0] > 0
    assert g == paired_gap(y, a, b, groups, n_boot=300, level=0.95, seed="s")  # seeded
    same = paired_gap(y, a, a, groups, n_boot=50, level=0.95, seed="s")
    assert same["gap"] == 0 and same["ci"] == [0.0, 0.0]
    one = paired_gap(np.ones(4, bool), a[:4], b[:4], groups[:4], 50, 0.95, "s")
    assert one["gap"] is None and one["ci"] is None
    # two groups, one per class: most resamples hold one class, so no interval
    few = paired_gap(
        np.array([1, 1, 0, 0], bool), a[:4], b[:4], ["x", "x", "y", "y"], 50, 0.95, "s"
    )
    assert few["gap"] is not None and few["dropped"] > 0 and few["ci"] is None
    with pytest.raises(ValueError, match="differ in length"):
        paired_gap(y, a, b[:10], groups, 10, 0.95, "s")
    none = paired_gap(y, a, b, groups, n_boot=0, level=0.95, seed="s")  # Claude review on #109
    assert none["gap"] == g["gap"] and none["ci"] is None
