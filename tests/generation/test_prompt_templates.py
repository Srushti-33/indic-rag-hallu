"""T52 / D-041: one prompt template per language, parallel to the approved Hindi one."""

import re
from pathlib import Path

import pytest
import yaml

from indichallu.data.schema import RetrievedPassage
from indichallu.detection.refusal import is_refusal_sentence
from indichallu.generation.prompts import PROMPTS_DIR, build_prompt, load_template
from indichallu.languages import load_languages

ROOT = Path(__file__).resolve().parents[2]
REVIEW = yaml.safe_load((ROOT / "configs" / "generation" / "prompt_review.yaml").read_text("utf-8"))
LANGS = list(load_languages())
DANDA = {"।", "॥"}  # shared by Devanagari, Bengali and Gurmukhi text


def refusal_sentence(lang):
    """The fixed sentence the template tells the model to write (the quoted one)."""
    [sentence] = re.findall(r'"([^"]+)"', load_template(lang))
    return sentence


def test_every_language_has_a_template_and_a_review_status():
    assert sorted(p.stem for p in PROMPTS_DIR.glob("*.txt")) == sorted(LANGS)
    assert set(REVIEW) == set(LANGS)
    for lang, entry in REVIEW.items():
        assert entry["status"] in {"approved", "pending", "unreviewed"}, lang
        assert entry["status"] == "unreviewed" or entry.get("reviewer"), lang
    assert REVIEW["hi"]["status"] == "approved"
    # D-037: no native reviewer for these three
    assert {lg for lg, e in REVIEW.items() if e["status"] == "unreviewed"} == {"bn", "kn", "ml"}


@pytest.mark.parametrize("lang", LANGS)
def test_template_has_the_hindi_layout(lang):
    """Same lines as hi.txt: instruction, rules (three bullets), passages, question, answer."""
    shape = [
        "-" if ln.startswith("- ") else ("{p}" if ln == "{passages}" else bool(ln))
        for ln in load_template(lang).splitlines()
    ]
    hindi = [
        "-" if ln.startswith("- ") else ("{p}" if ln == "{passages}" else bool(ln))
        for ln in load_template("hi").splitlines()
    ]
    assert shape == hindi
    assert load_template(lang).rstrip().endswith(":")  # ends with the "Answer:" label
    assert re.search(r": \{question\}$", load_template(lang), re.M)


@pytest.mark.parametrize("lang", LANGS)
def test_template_is_written_in_the_language_script(lang):
    first, last = load_languages()[lang].unicode_block
    letters = {c for c in load_template(lang) if not c.isascii()}
    outside = {c for c in letters if not first <= ord(c) <= last} - DANDA
    assert not outside, sorted(f"U+{ord(c):04X}" for c in outside)


@pytest.mark.parametrize("lang", LANGS)
def test_the_template_refusal_sentence_is_detected_as_a_refusal(lang):
    assert is_refusal_sentence(refusal_sentence(lang), lang)
    # the instruction line mentions the passages but refuses nothing
    first_line = load_template(lang).splitlines()[0]
    assert not is_refusal_sentence(first_line, lang)


@pytest.mark.parametrize(
    "lang,sentence",
    [
        # "According to the given passages' information, Surat is not Gujarat's capital."
        ("gu", "આપેલા ફકરાઓની માહિતી મુજબ સુરત ગુજરાતની રાજધાની નથી."),
        # "According to the information in the given passages, Pune is not Maharashtra's capital."
        ("mr", "दिलेल्या उताऱ्यांमधील माहितीनुसार पुणे ही महाराष्ट्राची राजधानी नाही."),
    ],
)
def test_a_negative_answer_citing_the_passages_is_not_a_refusal(lang, sentence):
    """CodeRabbit on #63: the negation must belong to "answer"/"information", not to a fact."""
    assert not is_refusal_sentence(sentence, lang)


@pytest.mark.parametrize("lang", LANGS)
def test_prompt_is_built_in_every_language(lang):
    passages = [
        RetrievedPassage(passage_id=f"{lang}-p{i}", text=f"P{i}", score=0.5, rank=i, is_gold=False)
        for i in (2, 1)
    ]
    prompt = build_prompt(lang, " Q? ", passages)
    assert "[1] P1\n\n[2] P2" in prompt and ": Q?\n" in prompt
    assert "{passages}" not in prompt and "{question}" not in prompt
