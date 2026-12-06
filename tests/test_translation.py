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
        rows = [json.loads(x) for x in req.read_text("utf-8").splitlines()]
        assert {r["src_lang"] for r in rows} == {"hin_Deva"}
        assert {r["tgt_lang"] for r in rows} == {"eng_Latn"}
        out.write_text(
            "".join(
                json.dumps({"key": r["key"], "translation": f"EN({r['text']})"}) + "\n"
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
        "for a in ('--batch-size', '--num-beams', '--max-length'):\n"
        "    p.add_argument(a, type=int)\n"
        "a = p.parse_args()\n"
        "rows = [json.loads(x) for x in pathlib.Path(a.requests).read_text('utf-8').splitlines()]\n"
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
        {"key": "a", "translation": "X"},
        {"key": "b", "translation": "YYYY"},
        {"key": "c", "translation": "ZZ"},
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
    assert names <= {"__future__", "argparse", "json", "sys", "collections", "pathlib"}
