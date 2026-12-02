"""T47 / D-030: the typed TEMPORAL verifier compares date fields, not strings."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from indichallu.detection.typed.numeric import fold
from indichallu.detection.typed.temporal import check_dates, date_lexicon, extract_dates

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("hi", "bn", "ta", "te", "mr", "kn", "ml", "gu", "pa")


def fields(text, lang="hi"):
    return [(m.text, {f.name: f.value for f in m.fields}) for m in extract_dates(text, lang)]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("10 मई, 1857 को", [("10 मई, 1857", {"day": 10, "month": 5, "year": 1857})]),
        ("24 जनवरी सन 1950 को", [("24 जनवरी सन 1950", {"day": 24, "month": 1, "year": 1950})]),
        ("१९ मई १९३५ को", [("१९ मई १९३५", {"day": 19, "month": 5, "year": 1935})]),
        ("अक्तूबर 1935", [("अक्तूबर 1935", {"month": 10, "year": 1935})]),  # CLDR variant
        ("सितम्बर में", [("सितम्बर", {"month": 9})]),  # folds to CLDR's सितंबर
        ("फरवरी में", [("फरवरी", {"month": 2})]),  # folds to CLDR's फ़रवरी
        ("सन् 1947 में", [("1947", {"year": 1947})]),
        ("1857 के बाद", [("1857", {"year": 1857})]),  # plain four-digit year
        ("300 ई.पू. में", [("300 ई.पू.", {"year": 300, "era": "bce"})]),
        ("३०५ ईसापूर्व", [("३०५ ईसापूर्व", {"year": 305, "era": "bce"})]),
        ("3000 ई. पूर्व", [("3000 ई. पूर्व", {"year": 3000, "era": "bce"})]),
        ("1804 ई॰ में", [("1804 ई॰", {"year": 1804, "era": "ce"})]),
        ("६७५ ई. में", [("६७५ ई.", {"year": 675, "era": "ce"})]),
        ("उन्नीस सौ सैंतालीस ईस्वी", [("उन्नीस सौ सैंतालीस ईस्वी", {"year": 1947, "era": "ce"})]),
        ("17वीं सदी", [("17वीं सदी", {"century": 17})]),
        ("१७ वीं सदी", [("१७ वीं सदी", {"century": 17})]),
        ("अठारहवीं सदी", [("अठारहवीं सदी", {"century": 18})]),  # CLDR cardinal + वीं
        ("बीसवी सदी", [("बीसवी सदी", {"century": 20})]),
        ("पहली सदी", [("पहली सदी", {"century": 1})]),  # CLDR irregular ordinal
        (
            "पाँचवीं शताब्दी ई. पू.",
            [("पाँचवीं शताब्दी ई. पू.", {"century": 5, "era": "bce"})],
        ),
        ("15/08/1947", [("15/08/1947", {"day": 15, "month": 8, "year": 1947})]),
        ("1947-08-15", [("1947-08-15", {"day": 15, "month": 8, "year": 1947})]),
        ("मंगलवार को", [("मंगलवार", {"weekday": 2})]),
    ],
)
def test_fields_and_original_offsets(text, expected):
    got = extract_dates(text, "hi")
    assert fields(text) == expected
    for m in got:
        assert text[m.start : m.end] == m.text
        for f in m.fields:
            assert m.start <= f.start < f.end <= m.end


@pytest.mark.parametrize(
    "text",
    [
        "ईसाई धर्म",  # ई is not an era when it starts a word
        "जूनियर टीम",  # Hindi month names match whole words only
        "300 लोग",  # a three-digit number with no era or marker is not a year
        "२००८ करोड़ रु.",  # an amount, not the year 2008
        "65 सदी के लोग",  # no ordinal suffix: not a century
        "1500 लोग आए",  # Codex on #37: a count, not the year 1500
        "1500 वर्ग मीटर",
        "1500kg",  # a glued unit is not a year follower
        "कुल संख्या 1500।",  # Codex on #37: a sentence end is no year cue
        "संख्या 1500, जो",  # nor is a comma
        "वर्ष 1947",  # nor the end of the text
        "1400-1500 लोग",  # a range of counts: judged by what follows the whole range
        "(1500 लोग)",  # brackets count only around the number alone
        "1500 से अधिक लोग",  # Codex on #37: से + comparative is "more than", a count
        "1500 से ज्यादा",  # folds to ज़्यादा
        "1500 से भी कम लोग",  # a particle in between
        "1500 से कुछ ऊपर",
        "1500 के करीब लोग",  # a genitive before no period word: "about 1500"
        "1500 का आंकड़ा",  # Codex on #37: genitive count phrases
        "1500 की आबादी",
        "1857 का विद्रोह",  # an event noun: left to the numeric check
        "1500 में से 10",  # out of 1500
        "1500 के लगभग",
        "1500 और 3000 लोग",  # Codex on #37: coordinated counts
        "1500 और लोग आए",  # और before a word is no cue
    ],
)
def test_non_dates(text):
    assert fields(text) == []


@pytest.mark.parametrize(
    "text, years",
    [
        ("1857 में", [1857]),
        ("1990 के दशक में", [1990]),  # a genitive before a period word
        ("1947 के दौरान", [1947]),
        ("1857में", [1857]),  # a follower glued to the number
        ("(1857)", [1857]),  # brackets around the number alone (Wikipedia style)
        ("(1067-1070)", [1067, 1070]),  # ... or around a range
        ("( 1869 – 1948 )", [1869, 1948]),
        ("1990-1995 में", [1990, 1995]),  # a range takes the cue after the whole range
        ("1500 लोग और 1947 में", [1947]),
        ("1857 से पहले", [1857]),  # से without a comparative: "since / before 1857"
        ("1857 से भी पहले", [1857]),
        ("1990 से 1995 तक", [1990, 1995]),
        ("1857 के बाद", [1857]),
        ("1947 और 1950 में", [1947, 1950]),  # the coordinated year decides
        (
            "1947 तथा 1950 और 1962 में",
            [1947, 1950, 1962],
        ),  # के without an approximator stays a year cue
    ],
)
def test_a_plain_four_digit_year_needs_a_date_cue(text, years):
    assert [f["year"] for _, f in fields(text)] == years


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "सोमवार, 10 मई 2020 को",
            [("सोमवार, 10 मई 2020", {"weekday": 1, "day": 10, "month": 5, "year": 2020})],
        ),
        (
            "10 मई 2020 मंगलवार था",
            [("10 मई 2020 मंगलवार", {"day": 10, "month": 5, "year": 2020, "weekday": 2})],
        ),
        (
            "15/08/1947 (शुक्रवार)",
            [("15/08/1947 (शुक्रवार", {"day": 15, "month": 8, "year": 1947, "weekday": 5})],
        ),
        (  # each weekday goes to the date it follows without a comma
            "10 मई सोमवार, 11 मई मंगलवार",
            [
                ("10 मई सोमवार", {"day": 10, "month": 5, "weekday": 1}),
                ("11 मई मंगलवार", {"day": 11, "month": 5, "weekday": 2}),
            ],
        ),
        (  # a word or a sentence end between them: not bound
            "सोमवार को 10 मई। मंगलवार",
            [
                ("सोमवार", {"weekday": 1}),
                ("10 मई", {"day": 10, "month": 5}),
                ("मंगलवार", {"weekday": 2}),
            ],
        ),
        ("मई 2020 सोमवार", [("मई 2020", {"month": 5, "year": 2020}), ("सोमवार", {"weekday": 1})]),
    ],
)
def test_a_weekday_is_bound_to_the_date_next_to_it(text, expected):
    assert fields(text) == expected


def test_a_weekday_must_agree_with_the_same_evidence_date():
    """Codex on #37: the weekday and the date it names are supported together or not at all."""
    claim = "सोमवार, 10 मई 2020 को"
    check = check_dates(claim, ["सोमवार को बैठक हुई; 10 मई 2020 मंगलवार था"], "hi")
    assert check.result == "mismatch"
    (bad,) = check.mismatched
    assert bad.fields == ("weekday",) and claim[bad.start : bad.end] == "सोमवार"
    assert check_dates(claim, ["10 मई 2020, सोमवार को बैठक हुई"], "hi").result == "match"


def test_a_count_is_not_a_temporal_mismatch():
    """Codex on #37: 1500 vs 1400 people is a NUMERICAL change, not a TEMPORAL one."""
    assert check_dates("1500 लोग आए", ["1400 लोग आए"], "hi").result is None
    assert check_dates("1500 में", ["1400 में"], "hi").result == "mismatch"
    assert check_dates("1500 से अधिक लोग", ["1400 से अधिक लोग"], "hi").result is None
    assert check_dates("1500 और 3000 लोग", ["1400 और 3000 लोग"], "hi").result is None


def test_without_year_followers_only_months_and_brackets_count():
    """Bengali has no year_followers yet (Phase B): a plain number is a year only before a
    month name or inside brackets."""
    assert fields("১৫০০ জন", "bn") == []
    assert fields("১৯৪৭, ১৯৫০।", "bn") == []
    assert fields("১৯৪৭ আগস্ট", "bn") == [("১৯৪৭ আগস্ট", {"year": 1947, "month": 8})]
    assert [f["year"] for _, f in fields("(১৯৪৭-১৯৫০)", "bn")] == [1947, 1950]


def test_other_languages_use_their_cldr_names():
    assert fields("১৫ আগস্ট ১৯৪৭ সালে", "bn") == [
        ("১৫ আগস্ট ১৯৪৭", {"day": 15, "month": 8, "year": 1947})
    ]
    # Marathi attaches case suffixes to the word: जानेवारीत = "in January"
    assert fields("१५ ऑगस्ट १९४७ रोजी, जानेवारीत", "mr") == [
        ("१५ ऑगस्ट १९४७", {"day": 15, "month": 8, "year": 1947}),
        ("जानेवारीत", {"month": 1}),
    ]
    assert fields("मार्चमध्ये", "mr") == [("मार्चमध्ये", {"month": 3})]
    assert fields("ஜனவரியில்", "ta") == [("ஜனவரியில்", {"month": 1})]  # in January
    # Codex on #37: a suffix starts a new syllable; a vowel sign or virama after the name
    # makes another word ("मार्चिंग" = marching), not the month + a case suffix
    assert fields("मार्चिंग बँड", "mr") == []
    assert check_dates("मार्चिंग बँड वाजला", ["एप्रिलमध्ये बँड वाजला"], "mr").result is None
    assert fields("கி.மு. 300", "ta") == []  # era before the year: not read (yet)
    assert fields("300 கி.மு.", "ta") == [("300 கி.மு.", {"year": 300, "era": "bce"})]


def test_zero_width_joiners_do_not_change_a_match():
    """Malayalam CLDR writes ഒക്<ZWNJ>ടോബർ (October); running text often omits the ZWNJ."""
    zwnj = chr(0x200C)
    raw = (ROOT / "configs" / "dates" / "ml.yaml").read_text("utf-8")
    assert "\\u200C" in raw and zwnj not in raw  # escaped in the file (source hygiene)
    with_zwnj = "ഒക്" + zwnj + "ടോബർ"
    assert date_lexicon("ml").months[fold(with_zwnj)] == 10
    for word in (with_zwnj, with_zwnj.replace(zwnj, "")):
        assert fields(f"1947 {word}", "ml") == [(f"1947 {word}", {"year": 1947, "month": 10})]


def test_a_swapped_month_flags_only_the_month():
    claim = "10 मई 1857 को"
    c = check_dates(claim, ["विद्रोह 10 जून 1857 को हुआ"], "hi")
    assert c.result == "mismatch"
    (x,) = c.mismatched
    assert x.fields == ("month",) and claim[x.start : x.end] == "मई"


def test_month_and_year_must_come_from_the_same_evidence_date():
    """Numbers alone cannot see this: 1950 and मई both occur, but not together."""
    c = check_dates("मई 1950", ["जून 1950 में", "मई 1948 में"], "hi")
    assert c.result == "mismatch" and c.mismatched[0].fields == ("month",)


@pytest.mark.parametrize(
    "claim, evidence, result",
    [
        ("अगस्त 1947", ["15 अगस्त 1947 को"], "match"),  # less specific claim: supported
        ("15 अगस्त 1947", ["अगस्त 1947 में"], "mismatch"),  # the day is not in the evidence
        ("1947 में", ["15/08/1947"], "match"),
        ("20वीं सदी", ["1947 में"], "match"),  # a year supports its century
        ("1947 में", ["20वीं सदी में"], "mismatch"),  # a century does not support a year
        ("300 में", ["300 ईसा पूर्व"], None),  # three digits, no era: not a date
        ("1500 ई.", ["1500 में"], "match"),  # an unwritten era counts as CE
        ("1500 ई.पू.", ["1500 में"], "mismatch"),
        ("मंगलवार को", ["सोमवार को"], "mismatch"),
        ("राज्य सरकार", ["कुछ भी"], None),
    ],
)
def test_check(claim, evidence, result):
    assert check_dates(claim, evidence, "hi").result == result


def test_a_flipped_era_flags_only_the_era():
    claim = "300 ई.पू. में"
    c = check_dates(claim, ["300 ई. में"], "hi")
    (x,) = c.mismatched
    assert x.fields == ("era",) and claim[x.start : x.end] == "ई.पू."


def test_a_changed_day_is_temporal():
    c = check_dates("11 अक्टूबर 1935 को", ["10 अक्टूबर 1935 को"], "hi")
    assert [(m.fields, m.start, m.end) for m in c.mismatched] == [(("day",), 0, 2)]


@pytest.mark.parametrize("lang", LANGS)
def test_lexicons_come_from_cldr_with_provenance(lang):
    raw = yaml.safe_load((ROOT / "configs" / "dates" / f"{lang}.yaml").read_text("utf-8"))
    main = raw["sources"][0]
    assert raw["release"] == "release-49" and "/release-49/common/main/" in main["url"]
    assert len(main["sha256"]) == 64 and main["licence"] == "Unicode-3.0"
    assert sorted(raw["months"]) == list(range(1, 13)) and all(raw["months"].values())
    assert len(raw["weekdays"]) == 7 and raw["eras"]["bce"] and raw["eras"]["ce"]
    lex = date_lexicon(lang)
    assert sorted(set(lex.months.values())) == list(range(1, 13))


def test_hindi_ordinals_and_manual_forms():
    raw = yaml.safe_load((ROOT / "configs" / "dates" / "hi.yaml").read_text("utf-8"))
    rbnf = raw["sources"][1]
    assert "/common/rbnf/hi.xml" in rbnf["url"] and rbnf["licence"] == "Unicode-DFS-2016"
    assert raw["ordinals"]["words"]["पहली"] == 1 and "वी" in raw["ordinals"]["suffixes"]
    assert raw["months"][10] == ["अक्टूबर", "अक्तूबर"]
    manual = yaml.safe_load((ROOT / "configs" / "dates" / "manual.yaml").read_text("utf-8"))
    assert set(manual) == {"hi"} and manual["hi"]["suffixing"] is False


def test_languages_without_a_lexicon_still_read_numeric_dates():
    assert date_lexicon("xx") is None
    assert fields("15/08/1947 और (1857)", "xx") == [  # no lexicon: brackets are the cue
        ("15/08/1947", {"day": 15, "month": 8, "year": 1947}),
        ("1857", {"year": 1857}),
    ]


def test_the_builder_parses_cldr_calendar_and_ordinal_rules(tmp_path):
    spec = importlib.util.spec_from_file_location("bdl", ROOT / "scripts" / "build_date_lexicon.py")
    bdl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bdl)
    months = "".join(f'<month type="{n}">m{n}</month>' for n in range(1, 13))
    days = "".join(f'<day type="{d}">{d}-day</day>' for d in bdl.WEEKDAYS)
    xml = (
        "<!-- SPDX-License-Identifier: Unicode-3.0 -->"
        "<ldml><dates><calendars><calendar type='gregorian'>"
        f"<months><monthContext type='format'><monthWidth type='wide'>{months}</monthWidth>"
        "<monthWidth type='abbreviated'><month type='1'>abbr</month></monthWidth></monthContext>"
        "<monthContext type='stand-alone'><monthWidth type='wide'>"
        "<month type='1'>↑↑↑</month><month type='2'>m2-alt</month></monthWidth></monthContext>"
        f"</months><days><dayContext type='format'><dayWidth type='wide'>{days}</dayWidth>"
        "</dayContext></days><eras><eraAbbr><era type='0'>BC</era><era type='0' alt='variant'>"
        "BCE</era><era type='1'>AD</era></eraAbbr></eras></calendar></calendars></dates></ldml>"
    )
    lex = bdl.parse_calendar(xml)
    assert lex["months"][1] == ["m1"] and lex["months"][2] == ["m2", "m2-alt"]
    assert lex["weekdays"]["mon"] == ["mon-day"]
    assert lex["eras"] == {"bce": ["BC", "BCE"], "ce": ["AD"]}
    rbnf = (
        "<!-- SPDX-License-Identifier: Unicode-DFS-2016 --><![CDATA[\n"
        "%spellout-ordinal-feminine:\n-x: ऋण >>;\n0: शून्यवी;\n1: पहली;\n7: =%spellout-cardinal=वी;\n"
        "]]><![CDATA[\n%digits-ordinal-feminine:\n0: =#,##,##0=$(ordinal,one{ली}other{वीँ})$;\n]]>"
    )
    assert bdl.parse_ordinals(rbnf) == {
        "words": {"पहली": 1},
        "suffixes": ["वी"],
        "digit_suffixes": ["ली", "वीँ"],
    }
    (tmp_path / "m.xml").write_text(xml, "utf-8")
    (tmp_path / "r.xml").write_text(rbnf, "utf-8")
    out = tmp_path / "xx.yaml"
    argv = ["--xml", str(tmp_path / "m.xml"), "--rbnf", str(tmp_path / "r.xml")]
    assert bdl.main(argv + ["--lang", "xx", "--release", "r1", "--out", str(out)]) == 0
    built = yaml.safe_load(out.read_text("utf-8"))
    assert [s["licence"] for s in built["sources"]] == ["Unicode-3.0", "Unicode-DFS-2016"]
    assert built["sources"][0]["url"].endswith("/r1/common/main/xx.xml")
    with pytest.raises(ValueError, match="SPDX"):
        bdl.spdx("<ldml/>")


def test_a_year_before_a_month_is_one_date():
    """Codex on #37: a year-first date ("১৯৪৭ আগস্ট", Malayalam "1947 ഒക്ടോബർ 26") is one
    mention, so evidence with 1947 and August in different dates does not support it."""
    assert check_dates("১৯৪৭ আগস্ট", ["১৯৪৭ এপ্রিল; ২০২০ আগস্ট"], "bn").result == "mismatch"
    assert check_dates("১৯৪৭ আগস্ট", ["১৯৪৭ আগস্ট মাসে"], "bn").result == "match"
    october = "ഒക്" + chr(0x200C) + "ടോബർ"
    assert fields(f"1947 {october} 26", "ml") == [
        (f"1947 {october} 26", {"year": 1947, "month": 10, "day": 26})
    ]  # 26 is the day, not a year
    assert fields("1500 लोग मई में", "hi") == [("मई", {"month": 5})]  # a count, not a year


@pytest.mark.parametrize(
    "claim, evidence, result",
    [
        # Codex on #37 asked for an era-aware formula, but BCE centuries also run
        # 1-100, 101-200, ...: the 3rd century BCE is 300-201 BCE, so 300 BCE is in it.
        ("तीसरी सदी ई.पू. में", "300 ई.पू. में", "match"),
        ("चौथी सदी ई.पू. में", "300 ई.पू. में", "mismatch"),
        ("चौथी सदी ई.पू. में", "301 ई.पू. में", "match"),
        ("पहली सदी ई.पू. में", "100 ई.पू. में", "match"),
        ("तीसरी सदी में", "300 ई. में", "match"),  # CE: 201-300
        ("तीसरी सदी ई.पू. में", "250 ई. में", "mismatch"),  # same century number, other era
    ],
)
def test_a_year_supports_its_century_in_either_era(claim, evidence, result):
    assert check_dates(claim, [evidence], "hi").result == result


def test_month_first_dates_read_the_day_and_the_year():
    """Codex on #37: in "আগস্ট ১৫, ১৯৪৭" 15 is the day, not the year."""
    assert fields("আগস্ট ১৫, ১৯৪৭ তারিখে", "bn") == [
        ("আগস্ট ১৫, ১৯৪৭", {"month": 8, "day": 15, "year": 1947})
    ]
    assert check_dates("আগস্ট ১৫, ১৯৪৭", ["১৫ আগস্ট ১৯৪৭ তারিখে"], "bn").result == "match"
    assert fields("अगस्त 15, 1947 को", "hi") == [
        ("अगस्त 15, 1947", {"month": 8, "day": 15, "year": 1947})
    ]
    assert fields("मई 15 को", "hi") == [("मई 15", {"month": 5, "day": 15})]
    assert fields("मई 1857 में", "hi") == [("मई 1857", {"month": 5, "year": 1857})]
    assert fields("मार्च 30 ई.पू. में", "hi") == [  # an era makes a small number a year
        ("मार्च 30 ई.पू.", {"month": 3, "year": 30, "era": "bce"})
    ]
