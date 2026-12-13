"""T46 / D-030: the typed NUMERICAL verifier compares values, not strings."""

import importlib.util
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from indichallu.detection.typed.numeric import check_numbers, extract_numbers, fold, lexicon

ROOT = Path(__file__).resolve().parents[2]


def values(text, lang="hi"):
    return [(m.text, m.value) for m in extract_numbers(text, lang)]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("आयु 21 वर्ष", [("21", 21)]),
        ("आयु २१ वर्ष", [("२१", 21)]),  # Devanagari digits
        ("১৯৪৭ সালে", [("১৯৪৭", 1947)]),  # Bengali digits
        ("1,00,000 लोग", [("1,00,000", 100000)]),  # Indian grouping
        ("100,000 people", [("100,000", 100000)]),  # Western grouping
        ("12.5% वृद्धि", [("12.5", Decimal("12.5"))]),
        ("3 लाख रुपये", [("3 लाख", 300000)]),  # digits + scale word
        ("1.5 करोड़", [("1.5 करोड़", 15000000)]),
        ("दो लाख पचास हज़ार तीन सौ बारह", [("दो लाख पचास हज़ार तीन सौ बारह", 250312)]),
        ("तीन सौ", [("तीन सौ", 300)]),
        ("इक्कीस वर्ष", [("इक्कीस", 21)]),  # irregular 0-99 word from CLDR
        ("20वीं सदी", [("20", 20)]),  # digits inside a word
        ("1,2 या 3", [("1", 1), ("2", 2), ("3", 3)]),  # not a grouping: separate numbers
    ],
)
def test_values_and_original_offsets(text, expected):
    got = extract_numbers(text, "hi")
    assert [(m.text, m.value) for m in got] == [(t, Decimal(v)) for t, v in expected]
    for m in got:
        assert text[m.start : m.end] == m.text  # offsets into the original text


def test_spelling_variants_fold_to_the_cldr_words():
    # CLDR writes पाँच / हज़ार / पन्द्रह; Wikipedia often has पांच / हजार / पंद्रह
    assert values("पांच हजार और पंद्रह") == [("पांच हजार", 5000), ("पंद्रह", 15)]
    assert fold("पाँच") == fold("पांच") and fold("हज़ार") == fold("हजार")
    assert fold("पन्द्रह") == fold("पंद्रह")


@pytest.mark.parametrize(
    "text, value",
    [
        ("3 लाख 50 हज़ार", 350000),
        ("दो लाख 50 हज़ार", 250000),
        ("3 लाख पचास हज़ार", 350000),
        ("1 करोड़ 20 लाख", 12000000),
        ("3 सौ 12", 312),
    ],
)
def test_mixed_digit_and_word_amounts_compose(text, value):
    """Codex on #35: "3 लाख 50 हज़ार" is one amount, 350000, not 300000 and 50000."""
    assert values(text) == [(text, Decimal(value))]
    assert check_numbers(text, [f"कुल {value:,} रुपये"], "hi").result == "match"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("तापमान -5 डिग्री", [("-5", -5)]),
        ("तापमान −5 डिग्री", [("−5", -5)]),  # U+2212 minus sign
        ("(-12.5)", [("-12.5", Decimal("-12.5"))]),
        ("ऋण पाँच", [("ऋण पाँच", -5)]),  # CLDR negative word
        ("1990-1995 के बीच", [("1990", 1990), ("1995", 1995)]),  # a range, not -1995
    ],
)
def test_signs_are_kept_but_ranges_are_not_negative(text, expected):
    """Codex on #35: −5 must not match 5."""
    assert values(text) == [(t, Decimal(v)) for t, v in expected]
    assert check_numbers("तापमान -5 डिग्री", ["तापमान 5 डिग्री"], "hi").result == "mismatch"


@pytest.mark.parametrize(
    "text, value",
    [
        ("तीन दशमलव पाँच", "3.5"),
        ("तीन दशमलव एक चार", "3.14"),  # CLDR reads the fraction digit by digit
        ("एक दशमलव पाँच", "1.5"),  # not the bare article: it has a fraction
        ("तीन सौ दशमलव पाँच", "300.5"),  # after a hundred
        ("दो हज़ार दशमलव पाँच", "2000.5"),  # after a scale
        ("तीन सौ बारह दशमलव पाँच", "312.5"),
        ("3 लाख दशमलव 5", "300000.5"),
    ],
)
def test_cldr_decimal_words_compose(text, value):
    """Codex on #35: "तीन दशमलव पाँच" is 3.5, matching "3.5" in the evidence."""
    assert values(text) == [(text, Decimal(value))]
    assert check_numbers(text, [f"दर {value} प्रतिशत"], "hi").result == "match"


def test_an_explicit_zero_coefficient_stays_zero():
    """Codex on #35: "0 लाख" is 0, but a scale with no coefficient is one (लाख = 100000)."""
    assert values("0 लाख") == [("0 लाख", 0)]
    assert values("लाख लोग") == [("लाख", 100000)]
    assert check_numbers("0 लाख", ["1 लाख"], "hi").result == "mismatch"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("-5kg", [("-5", -5)]),
        ("तापमान −12.5°C था", [("−12.5", Decimal("-12.5"))]),
        ("ऋण 5kg", [("ऋण 5", -5)]),
        ("1990-95kg", [("1990", 1990), ("95", 95)]),  # glued on the left: not a sign
        ("-1,000kg", [("-1,000", -1000)]),  # Codex on #36: the grouping stays together
        ("-1,00,000रु", [("-1,00,000", -100000)]),  # Indian grouping
        ("1,000kg", [("1,000", 1000)]),
        ("1,2kg", [("1", 1), ("2", 2)]),  # not a grouping: separate numbers
        ("1,0005kg", [("1", 1), ("0005", 5)]),  # a broken group is not read as 1,000
    ],
)
def test_signs_on_numbers_glued_to_a_unit(text, expected):
    """Codex on #35: in "-5kg" the digits and the unit are one token; keep the sign."""
    assert values(text) == [(t, Decimal(v)) for t, v in expected]
    assert check_numbers("-5kg", ["5kg"], "hi").result == "mismatch"
    assert check_numbers("-5kg", ["-5 kg"], "hi").result == "match"


def test_adjacent_digit_numbers_stay_separate():
    assert values("1947 1948") == [("1947", 1947), ("1948", 1948)]


def test_bare_ek_is_the_article_but_ek_lakh_is_a_number():
    assert values("एक व्यक्ति ने एक लाख रुपये दिए") == [("एक लाख", 100000)]


def test_a_sign_makes_bare_ek_a_number():
    """Codex on #35: "ऋण एक" is -1, so it must not match 1 in the evidence."""
    assert values("ऋण एक") == [("ऋण एक", -1)]
    assert values("-एक") == [("-एक", -1)]
    assert check_numbers("ऋण एक", ["1"], "hi").result == "mismatch"
    assert check_numbers("ऋण एक", ["-1"], "hi").result == "match"
    assert values("एक व्यक्ति") == []  # unsigned, still the article


def test_adjacent_unit_words_are_separate_numbers():
    assert values("दो तीन दिन") == [("दो", 2), ("तीन", 3)]  # not 23


def test_languages_without_a_lexicon_still_read_digits():
    # all nine languages have a number lexicon since T54; Odia (not in scope) has none
    assert lexicon("or") is None
    odia = "".join(chr(0x0B66 + d) for d in (2, 0, 2, 6))
    assert values(f"{odia} x", "or") == [(odia, 2026)]
    assert values("௨௦௨௬ ஆம் ஆண்டு", "ta") == [("௨௦௨௬", 2026)]  # native digits, with a lexicon


def test_check_flags_a_changed_number_with_its_span():
    claim = "इस क्षेत्र का सर्वप्रथम उत्खनन 1804 ई. में हुआ"
    c = check_numbers(claim, ["उत्खनन 1815 ई. में हुआ था"], "hi")
    assert c.result == "mismatch" and [m.text for m in c.mismatched] == ["1804"]
    m = c.mismatched[0]
    assert claim[m.start : m.end] == "1804"  # token-level span for D-028


def test_check_matches_across_scripts_and_words():
    assert check_numbers("वेद चार प्रकार के होते हैं", ["वेदों की संख्या 4 है"], "hi").result == "match"
    assert check_numbers("आयु 21 वर्ष", ["आयु २१ वर्ष होनी चाहिए"], "hi").result == "match"
    assert check_numbers("1,00,000 लोग", ["एक लाख लोग आए"], "hi").result == "match"
    assert check_numbers("राज्य सरकार योजना चलाती है", ["कोई भी पाठ"], "hi").result is None


def test_lexicon_is_cldr_with_provenance():
    raw = yaml.safe_load((ROOT / "configs" / "numbers" / "hi.yaml").read_text("utf-8"))
    assert "release-49" in raw["url"] and len(raw["sha256"]) == 64
    assert raw["licence"] == "Unicode-DFS-2016"
    assert sorted(raw["units"].values()) == list(range(100))
    assert raw["units"]["पाँच"] == 5 and raw["units"]["निन्यानबे"] == 99
    assert raw["scales"] == {
        "सौ": 100,
        "हज़ार": 1000,
        "लाख": 100000,
        "करोड़": 10000000,
        "अरब": 1000000000,
        "खरब": 100000000000,
    }


def test_the_lexicon_builder_parses_cldr_spellout_rules(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "bnl", ROOT / "scripts" / "build_number_lexicon.py"
    )
    bnl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bnl)
    xml = (
        "<ldml><rbnf><rbnfRules><![CDATA[\n%spellout-numbering:\n0: =%spellout-cardinal=;\n"
        "%spellout-cardinal:\n-x: ऋण >>;\nx.x: << दशमलव >>;\n0: शून्य;\n1: एक;\n2: दो;\n"
        "100: << सौ[ >>];\n1000: << हज़ार[ >>];\n%spellout-ordinal:\n1: पहला;\n]]></rbnfRules>"
        "</rbnf></ldml>"
    )
    lex = bnl.parse_cardinal(xml)
    assert lex == {
        "units": {"शून्य": 0, "एक": 1, "दो": 2},
        "scales": {"सौ": 100, "हज़ार": 1000},
        "negative": "ऋण",
        "decimal": "दशमलव",
    }
    (tmp_path / "x.xml").write_text(xml, "utf-8")
    out = tmp_path / "x.yaml"
    assert (
        bnl.main(
            ["--xml", str(tmp_path / "x.xml"), "--lang", "xx", "--release", "r1", "--out", str(out)]
        )
        == 0
    )
    built = yaml.safe_load(out.read_text("utf-8"))
    assert built["url"].endswith("/r1/common/rbnf/xx.xml") and built["units"]["दो"] == 2
