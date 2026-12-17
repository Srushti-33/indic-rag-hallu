"""T03: configs/languages.yaml matches the Stage I deck and the Unicode standard."""

import unicodedata
from pathlib import Path

import pytest
from pydantic import ValidationError

from indichallu.languages import Family, enabled_languages, load_languages

ROOT = Path(__file__).resolve().parents[1]

# Deck slide 5, in slide order.
DECK_LANGUAGES = ["hi", "bn", "ta", "te", "mr", "kn", "ml", "gu", "pa"]
DECK_ENDONYMS = {
    "hi": "हिन्दी",
    "bn": "বাংলা",
    "ta": "தமிழ்",
    "te": "తెలుగు",
    "mr": "मराठी",
    "kn": "ಕನ್ನಡ",
    "ml": "മലയാളം",
    "gu": "ગુજરાતી",
    "pa": "ਪੰਜਾਬੀ",
}

LANGS = load_languages()


def test_exactly_the_nine_deck_languages():
    assert list(LANGS) == DECK_LANGUAGES


def test_m0_enables_hindi_only():
    assert list(enabled_languages()) == ["hi"]


@pytest.mark.parametrize("code", DECK_LANGUAGES)
def test_endonym_matches_deck(code):
    assert LANGS[code].native_name == DECK_ENDONYMS[code]


@pytest.mark.parametrize("code", DECK_LANGUAGES)
def test_digits_are_the_scripts_digits_0_to_9(code):
    lang = LANGS[code]
    for value, ch in enumerate(lang.digits):
        assert unicodedata.digit(ch) == value
        assert unicodedata.name(ch).startswith(f"{lang.unicode_script} DIGIT ")


@pytest.mark.parametrize("code", DECK_LANGUAGES)
def test_endonym_is_written_in_the_configured_block(code):
    lang = LANGS[code]
    first, last = lang.unicode_block
    for ch in lang.native_name:
        assert first <= ord(ch) <= last, f"{ch!r} U+{ord(ch):04X} outside block"
        assert unicodedata.name(ch).startswith(lang.unicode_script + " ")


@pytest.mark.parametrize("code", DECK_LANGUAGES)
def test_block_start_belongs_to_the_script(code):
    """The first assigned code point of each Indic block names its script."""
    lang = LANGS[code]
    first, last = lang.unicode_block
    names = (unicodedata.name(chr(cp), "") for cp in range(first, last + 1))
    first_named = next(n for n in names if n)
    assert first_named.startswith(lang.unicode_script + " ")


def test_families():
    dravidian = {c for c, lang in LANGS.items() if lang.family is Family.DRAVIDIAN}
    assert dravidian == {"ta", "te", "kn", "ml"}


def test_indicqa_files_follow_repo_naming():
    for code, lang in LANGS.items():
        assert lang.indicqa_file == f"data/indicqa.{code}.json"


# Joshi et al. (2020) classes, read from the authors' lang2tax.txt (D-055); the network
# test below checks them against that file.
JOSHI_URL = "https://microsoft.github.io/linguisticdiversity/assets/lang2tax.txt"
JOSHI_SHA256 = "2e182e8f4bd9adb0bc04af2f74852d770581ac0b5a3609224ced7b08266d6dd2"
JOSHI_NAMES = {"pa": "eastern punjabi"}  # every other language: its English name, lower case
RESOURCE_LEVELS = {"hi": 4, "bn": 3, "ta": 3, "mr": 2, "pa": 2, "te": 1, "kn": 1, "ml": 1, "gu": 1}


@pytest.mark.parametrize("code", DECK_LANGUAGES)
def test_resource_level_is_valid_for_every_language(code):
    level = LANGS[code].resource_level
    assert type(level) is int
    assert 0 <= level <= 5


def test_resource_levels_are_the_cited_joshi_classes():
    assert {code: lang.resource_level for code, lang in LANGS.items()} == RESOURCE_LEVELS
    header = (ROOT / "configs" / "languages.yaml").read_text("utf-8")
    assert JOSHI_URL in header and "10.18653/v1/2020.acl-main.560" in header
    # the hash is wrapped over two comment lines: join them without the "#" and spaces
    joined = "".join(line.lstrip("#").strip() for line in header.splitlines())
    assert JOSHI_SHA256 in joined


@pytest.mark.network
def test_resource_levels_match_the_authors_file():
    import hashlib
    import urllib.request

    raw = urllib.request.urlopen(JOSHI_URL, timeout=60).read()
    assert hashlib.sha256(raw).hexdigest() == JOSHI_SHA256
    table = dict(line.rsplit(",", 1) for line in raw.decode("utf-8").splitlines() if line)
    for code, lang in LANGS.items():
        assert int(table[JOSHI_NAMES.get(code, lang.name.lower())]) == lang.resource_level, code


@pytest.mark.parametrize("bad", ["6", "-1", "null", '"3"', "3.0", "true", "false"])
def test_resource_level_is_a_joshi_class(tmp_path, bad):
    entry = GOOD_ENTRY.replace("resource_level: 4", f"resource_level: {bad}")
    with pytest.raises(ValidationError, match="resource_level"):
        load_languages(_write(tmp_path, "languages:\n  hi:" + entry))


def test_resource_level_is_required(tmp_path):
    entry = GOOD_ENTRY.replace("    resource_level: 4\n", "")
    with pytest.raises(ValidationError, match="resource_level"):
        load_languages(_write(tmp_path, "languages:\n  hi:" + entry))


@pytest.mark.parametrize("level", range(6))
def test_resource_level_accepts_all_valid_classes(tmp_path, level):
    entry = GOOD_ENTRY.replace("resource_level: 4", f"resource_level: {level}")
    langs = load_languages(_write(tmp_path, "languages:\n  hi:" + entry))
    assert langs["hi"].resource_level == level


# --- the loader rejects malformed configs ---------------------------------------------


def _write(tmp_path, text):
    p = tmp_path / "languages.yaml"
    p.write_text(text, encoding="utf-8")
    return p


GOOD_ENTRY = """
    name: Hindi
    native_name: हिन्दी
    iso639_3: hin
    script: Deva
    unicode_script: DEVANAGARI
    unicode_block: [0x0900, 0x097F]
    digit_zero: 0x0966
    family: indo-aryan
    indictrans2_code: hin_Deva
    indicqa_file: data/indicqa.hi.json
    resource_level: 4
    enabled: true
"""


def test_loader_accepts_good_entry(tmp_path):
    langs = load_languages(_write(tmp_path, "languages:\n  hi:" + GOOD_ENTRY))
    assert langs["hi"].digits == "०१२३४५६७८९"


def test_loader_rejects_unknown_key(tmp_path):
    bad = "languages:\n  hi:" + GOOD_ENTRY + "    typo_field: 1\n"
    with pytest.raises(ValidationError):
        load_languages(_write(tmp_path, bad))


def test_loader_rejects_inconsistent_indictrans2_code(tmp_path):
    bad = "languages:\n  hi:" + GOOD_ENTRY.replace("hin_Deva", "hin_Beng")
    with pytest.raises(ValidationError):
        load_languages(_write(tmp_path, bad))


def test_loader_rejects_digits_outside_block(tmp_path):
    bad = "languages:\n  hi:" + GOOD_ENTRY.replace("0x0966", "0x09E6")
    with pytest.raises(ValidationError):
        load_languages(_write(tmp_path, bad))


def test_loader_rejects_wrong_top_level(tmp_path):
    with pytest.raises(ValueError):
        load_languages(_write(tmp_path, "langs: {}\n"))
