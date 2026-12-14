"""T54 (D-046): typed injection in every language, with CLDR month names outside Hindi."""

import random

import pytest

from indichallu.data.loaders.indicqa import IndicQA, Passage, QAPair
from indichallu.data.schema import RetrievedPassage, SpanType, Split
from indichallu.data.split import SplitConfig, split_dataset
from indichallu.data.synth.inject import (
    SHORT_MONTH,
    inject,
    inject_temporal,
    month_forms,
    month_mentions,
)
from indichallu.data.synth.pilot import build_pilot
from indichallu.detection.typed.numeric import fold
from indichallu.detection.typed.temporal import extract_dates

OTHERS = ("bn", "gu", "kn", "ml", "mr", "pa", "ta", "te")


def month_at(text, lang, start, end):
    """The month the TEMPORAL verifier reads at exactly [start, end), else None."""
    for d in extract_dates(text, lang):
        for f in d.fields:
            if f.name == "month" and (f.start, f.end) == (start, end):
                return f.value
    return None


@pytest.mark.parametrize("lang", OTHERS)
def test_every_language_has_twelve_months(lang):
    forms = month_forms(lang)
    assert sorted(forms) == list(range(1, 13)) and all(forms.values())


@pytest.mark.parametrize("lang", OTHERS)
@pytest.mark.parametrize("seed", range(10))
def test_a_swapped_month_is_read_as_another_month_by_the_verifier(lang, seed):
    august = month_forms(lang)[8][0]
    text = f"15 {august} 1947"
    r = inject_temporal(text, random.Random(seed), lang)
    assert r.type is SpanType.TEMPORAL and r.text[r.start : r.end] == r.replacement
    # one local edit: everything around the span is unchanged
    assert r.text[: r.start] + r.original + r.text[r.end :] == text
    if r.original == august:
        new = month_at(r.text, lang, r.start, r.end)
        assert new is not None and new != 8
        assert r.replacement == month_forms(lang)[new][0]
    else:  # the year was shifted instead
        assert r.original == "1947" and r.replacement != "1947"


def test_a_month_with_a_case_suffix_is_left_alone():
    # The verifier reads both as months, but swapping only the name would make a non-word.
    for lang, text in (("mr", "हा सण जानेवारीत साजरा होतो."), ("ta", "இது ஆகஸ்ட்டில் நடந்தது.")):
        assert any(f.name == "month" for d in extract_dates(text, lang) for f in d.fields)
        assert month_mentions(text, lang) == []
        assert inject_temporal(text, random.Random(0), lang) is None


def test_a_short_month_name_counts_only_inside_a_date():
    assert len(fold("मे")) < SHORT_MONTH
    assert month_mentions("हे मे महिन्यात घडले.", "mr") == []
    assert month_mentions("मे ते जून महिन्यात", "mr") == [(6, 9, 6)]  # जून is long enough
    text = "10 मे 1857 रोजी उठाव झाला."
    assert month_mentions(text, "mr") == [(text.index("मे"), text.index("मे") + 2, 5)]


@pytest.mark.parametrize("seed", range(20))
def test_native_digits_stay_native_in_other_scripts(seed):
    r = inject("ভারত ১৯৪৭ সালে স্বাধীন হয়। এর জনসংখ্যা ২১ কোটি।", random.Random(seed), lang="bn")
    assert all("০" <= ch <= "৯" for ch in r.replacement) and r.replacement != r.original


def test_a_language_without_a_date_lexicon_has_no_months():
    assert month_forms("xx") == {}


def _marathi_ds():
    passages, questions = [], []
    months = month_forms("mr")
    for i in range(20):
        pid = f"mr-p{i:010d}"
        month = months[i % 12 + 1][0]
        text = f"परिचय वाक्य आहे. हा सण {month} महिन्यात साजरा होतो."
        passages.append(Passage(pid, "mr", f"लेख {i}", text))
        start = text.index(month)
        questions.append(
            QAPair(
                f"mr-q{i:06d}",
                "mr",
                f"सण {i} कधी साजरा होतो?",
                pid,
                "SHORT",
                True,
                "unique",
                month,
                start,
                start + len(month),
                start,
            )
        )
    return IndicQA("mr", passages, questions)


def test_the_pilot_injects_the_dataset_language_months():
    ds = _marathi_ds()
    split = split_dataset(ds, SplitConfig(13, {Split.TRAIN: 0.6, Split.VAL: 0.2, Split.TEST: 0.2}))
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
    records, stats = build_pilot(ds, split, retrieved)
    marathi = {n for names in month_forms("mr").values() for n in names}
    hallucinated = [r for r in records if r.id.endswith("-h")]
    assert hallucinated and len(hallucinated) == stats["injected TEMPORAL"]
    for h in hallucinated:
        (span,) = h.labels.spans
        assert h.answer[span.start : span.end] in marathi
        assert month_at(h.answer, "mr", span.start, span.end) is not None


def _coverage_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "injection_coverage.py"
    spec = importlib.util.spec_from_file_location("injection_coverage", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_coverage_counts_add_up_and_cover_val_only():
    ds = _marathi_ds()
    c = _coverage_script().coverage(ds, seed=13)
    skipped = sum(v for k, v in c.items() if k.startswith("skipped"))
    assert 0 < c["answer sentences"] == c["val questions"] - skipped
    assert c["val questions"] < len(ds.questions)
    # every answer sentence has one whole-word month and no other number
    assert c["months read by the verifier"] == c["months injection may swap"]
    assert c["TEMPORAL injectable"] == c["injectable (either)"] == c["answer sentences"]
    assert c["with a year"] == c["NUMERICAL injectable"] == 0


def test_coverage_refuses_unknown_language_codes():
    with pytest.raises(SystemExit):
        _coverage_script().main(["--langs", "xx"])
