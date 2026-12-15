"""scripts/free_model_cache.py removes exactly one model's cache folder (T56, D-051)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "free_model_cache.py"


def load():
    spec = importlib.util.spec_from_file_location("free_model_cache", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_only_the_named_model_is_removed(tmp_path, capsys):
    mod = load()
    qwen = tmp_path / "models--Qwen--Qwen2.5-7B-Instruct" / "blobs"
    llama = tmp_path / "models--meta-llama--Llama-3.1-8B-Instruct" / "blobs"
    for d in (qwen, llama):
        d.mkdir(parents=True)
        (d / "w").write_bytes(b"x" * 1000)
    assert mod.main(["Qwen/Qwen2.5-7B-Instruct", "--cache-dir", str(tmp_path)]) == 0
    assert not qwen.parent.exists() and llama.exists()
    assert "freed 0.00 GB" in capsys.readouterr().out
    assert mod.free(tmp_path, "Qwen/Qwen2.5-7B-Instruct") == 0  # already gone: a no-op


@pytest.mark.parametrize("bad", ["../x", "Qwen", "a/b/c", "/etc", "a/..", ""])
def test_anything_but_a_repo_id_is_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="repo id"):
        load().model_dir(tmp_path, bad)
