"""T77: the paper's LaTeX tables come only from results/, and never land in this public repo."""

import copy
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_paper", ROOT / "scripts" / "export_paper.py")
ep = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ep  # its dataclass looks its own module up
spec.loader.exec_module(ep)


def body(text):
    """The rows of a rendered table: {first cell: other cells}."""
    lines = [ln.removesuffix(r" \\") for ln in text.splitlines() if ln.endswith(r" \\")]
    return {cells[0]: cells[1:] for cells in (ln.split(" & ") for ln in lines)}


@pytest.fixture
def sources(tmp_path, monkeypatch):
    """Copies of the committed sources that a test may edit: edit(table, change)."""
    folder = tmp_path / "sources"
    folder.mkdir()
    tables = {}
    for name, (path, build) in ep.TABLES.items():
        (folder / path.name).write_text(path.read_text("utf-8"), "utf-8")
        tables[name] = (folder / path.name, build)
    monkeypatch.setattr(ep, "TABLES", tables)

    def edit(name, change):
        path = tables[name][0]
        data = json.loads(path.read_text("utf-8"))
        change(data)
        path.write_text(json.dumps(data), "utf-8")
        return path

    return edit


def run(out, *flags):
    return ep.main(["--out", str(out), *flags])


@pytest.mark.parametrize("name", list(ep.TABLES))
def test_every_table_is_a_bare_tabular_with_its_origin(name):
    path, build = ep.TABLES[name]
    src = ep.Source(path)
    text = ep.render_table(src, build)
    comments = [ln for ln in text.splitlines() if ln.startswith("%")]
    latex = text.splitlines()[len(comments) :]
    assert latex[0].startswith(r"\begin{tabular}") and latex[-1] == r"\end{tabular}"
    assert latex[1] == r"\toprule" and latex[-2] == r"\bottomrule"
    assert not re.search(r"\\(caption|label|begin\{table)", text)
    head = "\n".join(comments)
    assert f"% Source: {path.relative_to(ROOT).as_posix()}" in head
    assert ep.mt.summary_sha256(src.data) in head and "% Command: python scripts/" in head
    assert f"% Data: {src.data['label']}" in head and "% Data: val" in head
    assert all(ln.isascii() for ln in latex)


def test_cells_are_the_source_values_rounded_as_in_the_readme():
    path, build = ep.TABLES["detection_val_hi"]
    det = json.loads(path.read_text("utf-8"))["detection_val"]
    rows = body(ep.render_table(ep.Source(path), build))
    assert len(rows) == 1 + len(det)  # the header and every system
    for name, thresholds, res in (
        ("Ours + C2", "5-fold CV", det["ours_c2"]["cross_validated"]),
        ("B2 LettuceDetect v2 mmBERT", "zero-shot", det["b2_lettucedetect"]["zero_shot"]),
    ):
        r, s = res["response"]["pooled"], res["spans"]["pooled"]
        values = [r[m] for m in ("precision", "recall", "f1", "balanced_accuracy", "auroc")]
        values += [s[m] for m in ("span_f1", "token_iou", "exact_f1")]
        assert rows[name] == [thresholds, *map(ep.mt.f, values)]


def test_retrieval_rows_per_language_pooled_macro_and_worst():
    path, build = ep.TABLES["retrieval_val"]
    data = json.loads(path.read_text("utf-8"))
    chosen = data["embedders"][data["chosen"]]
    rows = body(ep.render_table(ep.Source(path), build))
    assert len(rows) == 1 + len(data["languages"]) + 3
    hindi, worst = chosen["per_language"]["hi"], chosen["worst"]["mrr"]
    assert rows["Hindi"][0] == str(hindi["n_queries"])
    assert rows["Hindi"][-1] == ep.mt.f(hindi["mrr"])
    assert rows["Pooled"][1] == ep.mt.f(chosen["pooled"]["recall@1"])
    assert rows["Macro average"][0] == "--"
    assert rows["Worst language"][-1] == f"{ep.mt.f(worst['value'])} ({worst['lang']})"


def test_systems_without_error_types_are_named_not_shown_as_dashes():
    path, build = ep.TABLES["span_types_val_hi"]
    text = ep.render_table(ep.Source(path), build)
    assert "B2 LettuceDetect v2 mmBERT" not in body(text)
    assert "Left out, they predict no error type: B2 LettuceDetect v2 mmBERT" in text


def test_tex_escapes_specials_once():
    assert ep.tex(r"a_b & 5% #1 $x {y} \z") == r"a\_b \& 5\% \#1 \$x \{y\} \textbackslash{}z"
    assert ep.tex("~^<>| [a] → —") == (
        r"\textasciitilde{}\textasciicircum{}\textless{}\textgreater{}\textbar{} {[}a] "
        r"$\rightarrow$ --"
    )


def pooled(data):
    return data["detection_val"]["ours"]["cross_validated"]["response"]["pooled"]


def test_null_is_a_dash_and_a_gap_or_a_wrong_type_is_an_error(sources, tmp_path, capsys):
    out = tmp_path / "out"
    path = sources("detection_val_hi", lambda d: pooled(d).update(auroc=None))
    assert run(out) == 0
    assert body((out / "detection_val_hi.tex").read_text("utf-8"))["Ours"][5] == "--"
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    for bad in ("0.9", True, float("nan"), [0.9]):
        sources("detection_val_hi", lambda d, bad=bad: pooled(d).update(auroc=bad))
        capsys.readouterr()
        assert run(out) == 2
        err = capsys.readouterr().err
        assert path.name in err and "auroc is not a number" in err
    sources("detection_val_hi", lambda d: pooled(d).pop("auroc"))
    assert run(out) == 2
    assert "pooled > auroc is missing" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before  # nothing half-written


@pytest.mark.parametrize(
    ("table", "change", "message"),
    [
        ("detection_val_hi", lambda d: d.update(label=""), "label is not"),
        (
            "detection_val_hi",
            lambda d: d["detection_val"].update(new=copy.deepcopy(d["detection_val"]["ours"])),
            "no name in make_tables.M1_SYSTEMS for ['new']",
        ),
        ("retrieval_val", lambda d: d["languages"].pop(), "list different languages"),
        ("retrieval_val", lambda d: d.update(languages=None), "list different languages"),
        (
            "injection_coverage_val",
            lambda d: d["per_language"].update(xx=d["per_language"]["hi"]),
            "language 'xx' is not in",
        ),
        (
            "injection_coverage_val",
            lambda d: d["per_language"]["hi"].update({"answer sentences": 1.5}),
            "answer sentences is not a count",
        ),
    ],
)
def test_malformed_sources_are_named(sources, tmp_path, capsys, table, change, message):
    path = sources(table, change)
    assert run(tmp_path / "out") == 2
    err = capsys.readouterr().err
    assert path.name in err and message in err
    assert not (tmp_path / "out").exists()


def test_missing_and_broken_files_are_named(sources, tmp_path, capsys):
    path = sources("retrieval_val", lambda d: None)
    path.write_text("{", "utf-8")
    assert run(tmp_path / "out") == 2
    assert f"{path.name}: not valid JSON" in capsys.readouterr().err
    path.unlink()
    assert run(tmp_path / "out") == 2
    assert f"{path.name}: cannot be read" in capsys.readouterr().err


def test_check_finds_stale_missing_edited_and_left_over_files(sources, tmp_path, capsys):
    out = tmp_path / "out"
    assert run(out, "--check") == 1 and not out.exists()
    assert run(out) == 0 and run(out, "--check") == 0
    prov = json.loads((out / ep.PROVENANCE).read_text("utf-8"))
    assert set(prov["tables"]) == {f"{n}.tex" for n in ep.TABLES} and len(prov["git_commit"]) == 40
    prov["git_commit"] = "0" * 40  # another commit with the same results is still current
    (out / ep.PROVENANCE).write_text(json.dumps(prov), "utf-8")
    (out / "by_hand.tex").write_text("the paper's own file", "utf-8")
    assert run(out, "--check") == 0

    (out / "old.tex").write_text(ep.MARKER + "\n", "utf-8")
    capsys.readouterr()
    assert run(out, "--check") == 1 and "old.tex is no longer a table" in capsys.readouterr().out
    (out / "old.tex").unlink()

    table = out / "retrieval_val.tex"
    table.write_text(table.read_text("utf-8").replace("0.", "1.", 1), "utf-8")
    assert run(out, "--check") == 1 and "retrieval_val.tex is out of" in capsys.readouterr().out
    assert run(out) == 0
    (out / ep.PROVENANCE).unlink()
    assert run(out, "--check") == 1
    assert run(out) == 0
    # a source that changes in a value no table shows is still a different source
    sources("retrieval_val", lambda d: d.update(k=99))
    assert run(out, "--check") == 1


def test_refuses_folders_of_this_repo_that_git_would_track(tmp_path, capsys):
    if subprocess.run(["git", "-C", str(ROOT), "rev-parse"], capture_output=True).returncode:
        pytest.skip("not a git checkout")
    link = tmp_path / "link"
    link.symlink_to(ROOT / "docs", target_is_directory=True)
    for out in (ROOT, ROOT / "docs" / "new", ROOT / "results" / "m1", link):
        assert run(out) == 2
        assert "refusing to write" in capsys.readouterr().err
    assert not list((ROOT / "docs").rglob("*.tex")) and not (ROOT / "docs" / "new").exists()
    ep.refuse_tracked((ROOT / "paper" / "generated").resolve(), ["a.tex"])  # gitignored: fine
