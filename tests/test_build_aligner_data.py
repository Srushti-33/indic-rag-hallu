"""scripts/build_aligner_data.py: config checks and the pinned IndicXNLI files (T63, D-053)."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from indichallu.data.download import INDICXNLI_CONFIG, load_pinned_dataset

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bad", ROOT / "scripts" / "build_aligner_data.py")
bad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bad)


def test_committed_config_matches_inference_windows_and_d053():
    cfg = bad.load_config()
    det = yaml.safe_load((ROOT / "configs" / "detection" / "m1.yaml").read_text("utf-8"))
    nli = det["nli"]
    assert (cfg["window_sentences"], cfg["window_stride"]) == (
        nli["window_sentences"],
        nli["window_stride"],
    )
    assert cfg["xnli_train_per_label"] == 3000 and cfg["seed"] == 13
    assert cfg["langs"] == ["hi", "bn", "ta", "te", "mr", "kn", "ml", "gu", "pa"]


def test_config_needs_a_positive_sample_size(tmp_path):
    path = tmp_path / "data.yaml"
    raw = yaml.safe_load(bad.CONFIG.read_text("utf-8"))
    for value in ("XNLI_PER_LABEL", 0, None):
        path.write_text(yaml.safe_dump({**raw, "xnli_train_per_label": value}), "utf-8")
        with pytest.raises(ValueError, match="positive int"):
            bad.load_config(path)


def test_unknown_language_is_refused():
    with pytest.raises(SystemExit):
        bad.main(["build", "--langs", "xx"])


def test_repeated_language_is_refused(capsys, tmp_path):
    # empty data root and a temporary summary: a regression fails fast, never rebuilds
    args = ["--data-root", str(tmp_path), "--summary", str(tmp_path / "s.json")]
    with pytest.raises(SystemExit):
        bad.main(["build", "--langs", "hi", "mr", "hi", *args])
    assert "more than once: ['hi']" in capsys.readouterr().err


def test_indicxnli_is_pinned_for_train_and_dev_of_every_language():
    ds = load_pinned_dataset(INDICXNLI_CONFIG)
    langs = bad.load_config()["langs"]
    assert set(ds.files) == {f"{s}.{lang}" for s in ("train", "dev") for lang in langs}
    assert ds.licence == "CC-BY-NC-4.0" and ds.keep_paths  # the card's text, not its metadata
    # split folders reuse file names, so the repository path is kept on disk
    train, dev = ds.local_path("train.hi", "/r"), ds.local_path("dev.hi", "/r")
    assert train != dev and train.as_posix().endswith("forward/train/xnli_hi.json")
