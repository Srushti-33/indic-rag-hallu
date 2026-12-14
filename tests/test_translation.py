"""T60 / D-036: the IndicTrans2 subprocess translator, its cache and the side-env runner."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from indichallu.translation import IT2_TAGS, SubprocessTranslator, TranslationCache, cache_key

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("it2", ROOT / "scripts" / "it2_translate.py")
it2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(it2)


def fake_runner(log):
    """Stands in for the subprocess: reads the request file, writes "EN(<text>)" lines."""

    def run(cmd):
        log.append(cmd)
        req = Path(cmd[cmd.index("--requests") + 1])
        out = Path(cmd[cmd.index("--out") + 1])
        rows = [json.loads(x) for x in req.read_text("utf-8").split("\n") if x.strip()]
        assert {r["src_lang"] for r in rows} == {"hin_Deva"}
        assert {r["tgt_lang"] for r in rows} == {"eng_Latn"}
        out.write_text(
            "".join(
                # unescaped, as the real runner writes it, so U+2028 reaches the reader raw
                json.dumps({"key": r["key"], "translation": f"EN({r['text']})"}, ensure_ascii=False)
                + "\n"
                for r in rows
            ),
            "utf-8",
        )

    return run


def test_translates_once_and_reuses_the_disk_cache(tmp_path):
    log = []
    t = SubprocessTranslator("m/x", "rev123", "py", cache_dir=tmp_path, runner=fake_runner(log))
    assert t.translate(["एक", "दो", "एक", " "], "hi") == ["EN(एक)", "EN(दो)", "EN(एक)", ""]
    assert len(log) == 1  # one call; the duplicate and the blank text are not sent
    cmd = log[0]
    assert cmd[0] == "py" and cmd[1].endswith("it2_translate.py")
    assert cmd[cmd.index("--revision") + 1] == "rev123"
    assert t.translate(["दो"], "hi") == ["EN(दो)"] and len(log) == 1  # in-memory hit
    again = SubprocessTranslator("m/x", "rev123", "py", cache_dir=tmp_path, runner=fake_runner(log))
    assert again.translate(["एक", "तीन"], "hi") == ["EN(एक)", "EN(तीन)"]
    assert len(log) == 2  # only तीन was new; एक came from the file
    other = SubprocessTranslator("m/x", "rev999", "py", cache_dir=tmp_path, runner=fake_runner(log))
    other.translate(["एक"], "hi")
    assert len(log) == 3  # another revision never reuses a cached translation


def test_cache_keys_depend_on_model_revision_languages_and_text():
    base = cache_key("m", "r", "hi", "en", "एक")
    assert base != cache_key("m", "r2", "hi", "en", "एक")
    assert base != cache_key("m", "r", "mr", "en", "एक")
    assert base != cache_key("m", "r", "hi", "en", "एक ")
    assert base == cache_key("m", "r", "hi", "en", "एक")


def test_cache_file_round_trips(tmp_path):
    c = TranslationCache(tmp_path / "c.jsonl")
    c.add([{"key": "k", "translation": "t", "text": "x"}])
    assert TranslationCache(tmp_path / "c.jsonl")["k"] == "t"


def test_unknown_language_and_lost_translations_raise(tmp_path):
    t = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, runner=lambda cmd: None)
    with pytest.raises(ValueError, match="no IndicTrans2 tag"):
        t.translate(["x"], "xx")

    def drops_all(cmd):
        Path(cmd[cmd.index("--out") + 1]).write_text("", "utf-8")

    t = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, runner=drops_all)
    with pytest.raises(RuntimeError, match="no translation"):
        t.translate(["एक"], "hi")


def test_tags_match_the_languages_config():
    import yaml

    langs = yaml.safe_load((ROOT / "configs" / "languages.yaml").read_text("utf-8"))["languages"]
    assert {code: x["indictrans2_code"] for code, x in langs.items()} == {
        code: IT2_TAGS[code] for code in langs
    }


def test_real_subprocess_with_a_stand_in_script(tmp_path):
    """The command line the translator builds is accepted by a script with the same CLI."""
    script = tmp_path / "fake_it2.py"
    script.write_text(
        "import argparse, json, pathlib\n"
        "p = argparse.ArgumentParser()\n"
        "for a in ('--model', '--revision', '--requests', '--out', '--device'):\n"
        "    p.add_argument(a)\n"
        "for a in ('--batch-size', '--num-beams', '--max-length', '--seed'):\n"
        "    p.add_argument(a, type=int)\n"
        "a = p.parse_args()\n"
        "lines = pathlib.Path(a.requests).read_text('utf-8').split(chr(10))\n"
        "rows = [json.loads(x) for x in lines if x.strip()]\n"
        "pathlib.Path(a.out).write_text(''.join(json.dumps({'key': r['key'],"
        " 'translation': r['text'][::-1]}) + '\\n' for r in rows), 'utf-8')\n",
        "utf-8",
    )
    t = SubprocessTranslator(
        "m", "r", sys.executable, cache_dir=tmp_path / "cache", device="cpu", script=script
    )
    assert t.translate(["abc"], "hi") == ["cba"] and t.calls == 1


def test_runner_batches_by_language_pair_longest_first():
    rows = [
        {"key": "a", "src_lang": "hin_Deva", "tgt_lang": "eng_Latn", "text": "x"},
        {"key": "b", "src_lang": "mar_Deva", "tgt_lang": "eng_Latn", "text": "yyy"},
        {"key": "c", "src_lang": "hin_Deva", "tgt_lang": "eng_Latn", "text": "zzz"},
    ]
    got = [[r["key"] for r in b] for b in it2.batches(rows, 1)]
    assert got == [["c"], ["a"], ["b"]]
    with pytest.raises(ValueError):
        list(it2.batches(rows, 0))


def test_runner_returns_request_order_and_checks_counts():
    rows = [
        {"key": k, "src_lang": "hin_Deva", "tgt_lang": "eng_Latn", "text": t}
        for k, t in (("a", "x"), ("b", "yyyy"), ("c", "zz"))
    ]
    out = it2.translate_all(rows, lambda texts, s, t: [x.upper() for x in texts], batch_size=2)
    assert out == [
        {"key": "a", "translation": "X", "pieces": 1, "capped": False},
        {"key": "b", "translation": "YYYY", "pieces": 1, "capped": False},
        {"key": "c", "translation": "ZZ", "pieces": 1, "capped": False},
    ]
    with pytest.raises(RuntimeError):
        it2.translate_all(rows, lambda texts, s, t: texts[:1], batch_size=2)


def test_runner_rejects_incomplete_requests(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"key": "a", "text": "x"}) + "\n", "utf-8")
    with pytest.raises(ValueError, match="lacks"):
        it2.read_requests(p)


def test_runner_imports_only_the_standard_library_at_module_level():
    import ast

    tree = ast.parse((ROOT / "scripts" / "it2_translate.py").read_text("utf-8"))
    names = set()
    for node in tree.body:  # module level only; main() imports the heavy packages
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    allowed = {"__future__", "argparse", "json", "sys", "unicodedata", "collections", "pathlib"}
    assert names <= allowed


def test_texts_with_line_separators_survive_the_round_trip(tmp_path):
    """CodeRabbit on #50: str.splitlines breaks JSONL lines at U+2028 inside a string."""
    log = []
    text = "योजना राज्य की है।"
    t = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, runner=fake_runner(log))
    assert t.translate([text], "hi") == [f"EN({text})"]
    again = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, runner=fake_runner(log))
    assert again.translate([text], "hi") == [f"EN({text})"] and len(log) == 1
    req = tmp_path / "req.jsonl"
    req.write_text(
        json.dumps({"key": "a", "src_lang": "x", "tgt_lang": "y", "text": text}, ensure_ascii=False)
        + "\n",
        "utf-8",
    )
    assert it2.read_requests(req)[0]["text"] == text


def test_a_cut_off_last_cache_line_is_dropped_and_complete_entries_kept(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"key": "a", "translation": "A"}\n{"key": "b", "transl', "utf-8")
    c = TranslationCache(p)
    assert c["a"] == "A" and "b" not in c
    assert p.read_text("utf-8") == '{"key": "a", "translation": "A"}\n'
    c.add([{"key": "b", "translation": "B"}])
    assert TranslationCache(p)["b"] == "B"
    p.write_text('{"key": "a", "transl\n{"key": "b", "translation": "B"}\n', "utf-8")
    with pytest.raises(json.JSONDecodeError):  # damage before the end is not a cut-off append
        TranslationCache(p)


def test_an_append_cut_inside_a_utf8_character_is_recovered(tmp_path):
    p = tmp_path / "c.jsonl"
    whole = b'{"key": "a", "translation": "A"}\n'
    cut = '{"key": "b", "translation": "एक"}'.encode()[:-4]  # ends inside the क bytes
    p.write_bytes(whole + cut)
    c = TranslationCache(p)
    assert c["a"] == "A" and "b" not in c
    assert p.read_bytes() == whole
    assert not list(tmp_path.glob("*.tmp"))  # replaced atomically, nothing left behind


def test_a_last_record_without_its_newline_is_kept_and_not_glued_to_the_next(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"key": "a", "translation": "A"}', "utf-8")  # complete, no newline
    c = TranslationCache(p)
    assert c["a"] == "A"
    c.add([{"key": "b", "translation": "B"}])
    again = TranslationCache(p)
    assert again["a"] == "A" and again["b"] == "B"


def test_decoding_settings_are_part_of_the_cache_identity(tmp_path):
    log = []
    a = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, runner=fake_runner(log))
    a.translate(["एक"], "hi")
    b = SubprocessTranslator(
        "m", "r", "py", cache_dir=tmp_path, num_beams=4, runner=fake_runner(log)
    )
    b.translate(["एक"], "hi")
    c = SubprocessTranslator(
        "m", "r", "py", cache_dir=tmp_path, max_length=512, runner=fake_runner(log)
    )
    c.translate(["एक"], "hi")
    assert len(log) == 3
    d = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, runner=fake_runner(log))
    d.translate(["एक"], "hi")
    assert len(log) == 3  # same settings: reused


def test_the_run_seed_reaches_the_subprocess(tmp_path):
    log = []
    t = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, seed=7, runner=fake_runner(log))
    t.translate(["एक"], "hi")
    assert log[0][log[0].index("--seed") + 1] == "7"


def test_fit_pieces_splits_long_texts_at_whitespace_in_order():
    def n_tokens(text):
        return len(text.split())

    assert it2.fit_pieces("a b c", n_tokens, 3) == ["a b c"]
    assert it2.fit_pieces("a b c d e", n_tokens, 2) == ["a b", "c", "d e"]


def test_an_over_long_single_word_is_split_between_letters_not_truncated():
    """CodeRabbit on #50: a single word past the limit must not reach the tokenizer whole."""
    assert it2.fit_pieces("abcdef", len, 2) == ["a", "bc", "d", "ef"]
    # never between a letter and its vowel sign: कि = क + ि
    assert it2.fit_pieces("किकिकि", len, 4) == ["कि", "किकि"]
    with pytest.raises(ValueError, match="cannot split"):
        it2.fit_pieces("कि", len, 1)  # one letter with its mark cannot fit: an error, not a cut


def test_conjuncts_are_never_split_and_errors_name_the_request():
    """CodeRabbit on #50: no cut right after a virama or a ZWJ/ZWNJ."""
    virama, zwj = chr(0x094D), chr(0x200D)
    joined = "क" + virama + zwj + "ष"  # explicitly joined (ZWJ)
    conjunct = "क" + virama + "ष"  # क्ष
    with pytest.raises(ValueError, match="request 'r7': cannot split"):
        it2.fit_pieces(joined, len, 3, name="r7")  # the only cuts would break the join
    with pytest.raises(ValueError, match="cannot split"):
        it2.fit_pieces(conjunct, len, 2)
    assert it2.fit_pieces(conjunct + "क", len, 3) == [conjunct, "क"]
    assert it2.fit_pieces("क" + joined, len, 4) == ["क", joined]


def test_long_texts_are_translated_in_pieces_and_joined():
    rows = [
        {"key": "a", "src_lang": "hin_Deva", "tgt_lang": "eng_Latn", "text": "x y z w"},
        {"key": "b", "src_lang": "hin_Deva", "tgt_lang": "eng_Latn", "text": "q"},
    ]
    out = it2.translate_all(
        rows,
        lambda texts, s, t: [x.upper() for x in texts],
        batch_size=8,
        pieces=lambda r: it2.fit_pieces(r["text"], lambda x: len(x.split()), 2),
    )
    assert out == [
        {"key": "a", "translation": "X Y Z W", "pieces": 2, "capped": False},
        {"key": "b", "translation": "Q", "pieces": 1, "capped": False},
    ]


def test_rows_cut_at_the_length_limit_are_flagged():
    eos, pad = 2, 1
    rows = [
        [eos, 7, 8, eos, pad, pad],  # ended early, padded
        [eos, 7, 8, 9, 10, 11],  # cut: no EOS at all
        [eos, 7, 8, 9, 10, eos],  # cut, EOS forced at the cap
    ]
    assert it2.capped_rows(rows, 6, {eos}) == [False, True, True]
    assert it2.capped_rows([[eos, 7, 8]], 6, {eos}) == [False]  # shorter than the cap
    assert it2.capped_rows([[eos, 7, eos, eos]], 4, {eos}) == [False]  # pad == eos


def test_a_cut_piece_flags_the_whole_text():
    rows = [
        {"key": "a", "src_lang": "hin_Deva", "tgt_lang": "eng_Latn", "text": "x LONG z w"},
        {"key": "b", "src_lang": "hin_Deva", "tgt_lang": "eng_Latn", "text": "q"},
    ]
    out = it2.translate_all(
        rows,
        lambda texts, s, t: [(x.upper(), "LONG" in x) for x in texts],
        batch_size=8,
        pieces=lambda r: it2.fit_pieces(r["text"], lambda x: len(x.split()), 2),
    )
    assert [(r["translation"], r["pieces"], r["capped"]) for r in out] == [
        ("X LONG Z W", 2, True),
        ("Q", 1, False),
    ]


def test_a_cache_version_keeps_older_entries_from_being_reused(tmp_path):
    log = []
    old = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, runner=fake_runner(log))
    old.translate(["एक"], "hi")
    new = SubprocessTranslator(
        "m", "r", "py", cache_dir=tmp_path, runner=fake_runner(log), cache_version=2
    )
    new.translate(["एक"], "hi")
    assert len(log) == 2  # translated again under the versioned key
    again = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, runner=fake_runner(log))
    again.translate(["एक"], "hi")
    assert len(log) == 2  # unversioned callers (B5) keep their entries


def test_the_capped_flag_is_cached_and_reported(tmp_path):
    def runner(cmd):
        req = Path(cmd[cmd.index("--requests") + 1])
        out = Path(cmd[cmd.index("--out") + 1])
        rows = [json.loads(x) for x in req.read_text("utf-8").split("\n") if x.strip()]
        out.write_text(
            "".join(
                json.dumps({"key": r["key"], "translation": "T", "capped": r["text"] == "लंबा"})
                + "\n"
                for r in rows
            ),
            "utf-8",
        )

    t = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, runner=runner)
    t.translate(["लंबा", "छोटा", ""], "hi")
    assert t.capped(["लंबा", "छोटा", ""], "hi") == [True, False, False]
    again = SubprocessTranslator("m", "r", "py", cache_dir=tmp_path, runner=runner)
    assert again.capped(["लंबा", "छोटा"], "hi") == [True, False]  # read back from the file
    with pytest.raises(KeyError):
        again.capped(["नया"], "hi")
