import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pytest

from indichallu.annotate import core
from indichallu.data.schema import Record, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "export_annotations", ROOT / "scripts" / "export_annotations.py"
)
export_annotations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_annotations)

H3 = "छोटे किसानों को हर साल 8,000 रुपये तीन किस्तों में मिलते हैं।"
NOW = datetime(2026, 12, 15, tzinfo=UTC)


def record(rid="hi-000001"):
    return Record.model_validate(
        {
            "id": rid,
            "lang": "hi",
            "split": "test",
            "source": "natural",
            "question": "किसान सहायता योजना में किसानों को कितनी राशि मिलती है?",
            "retrieved": [
                {
                    "passage_id": "p1",
                    "text": "किसान सहायता योजना की शुरुआत 2019 में हुई थी।",
                    "score": 0.9,
                    "rank": 1,
                    "is_gold": True,
                }
            ],
            "generator": {
                "model": "m",
                "revision": "r",
                "decoding": {"temperature": 0.0, "max_new_tokens": 8},
            },
            "answer": H3,
        }
    )


def setup_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(export_annotations, "ROOT", tmp_path)
    data_dir = tmp_path / "data" / "annotations"
    data_dir.mkdir(parents=True)
    items_path = tmp_path / "items.jsonl"
    saves_path = tmp_path / "saves.jsonl"
    out_path = data_dir / "export.jsonl"
    write_jsonl([record()], items_path)
    return items_path, saves_path, out_path


def test_labelled_save_is_exported(tmp_path, monkeypatch):
    items_path, saves_path, out_path = setup_paths(tmp_path, monkeypatch)

    it = core.blind_item(record())
    spans = core.new_span(it, [], *core.find_text(H3, "8,000"), "NUMERICAL", "conflict")
    core.Store(saves_path).save(
        core.make_annotation(it, "a1", "hallucinated", spans, guidelines="0.1", now=NOW)
    )

    export_annotations.main(
        ["--items", str(items_path), "--saves", str(saves_path), "--out", str(out_path)]
    )

    (exported,) = list(read_jsonl(out_path))
    assert exported.labels.response.value == "hallucinated"
    assert exported.claims == []


def test_flagged_save_without_labels_is_skipped_and_counted(tmp_path, monkeypatch, capsys):
    items_path, saves_path, out_path = setup_paths(tmp_path, monkeypatch)

    it = core.blind_item(record())
    core.Store(saves_path).save(
        core.make_annotation(it, "a1", None, [], True, "unclear", "0.1", NOW)
    )

    export_annotations.main(
        ["--items", str(items_path), "--saves", str(saves_path), "--out", str(out_path)]
    )

    assert list(read_jsonl(out_path)) == []

    output = capsys.readouterr().out
    assert "Wrote 0 labelled records" in output
    assert "omitted 1 flagged items without labels" in output


def test_flagged_save_with_labels_is_exported_not_counted(tmp_path, monkeypatch, capsys):
    items_path, saves_path, out_path = setup_paths(tmp_path, monkeypatch)

    it = core.blind_item(record())
    spans = core.new_span(it, [], *core.find_text(H3, "8,000"), "NUMERICAL", "conflict")

    core.Store(saves_path).save(
        core.make_annotation(it, "a1", "hallucinated", spans, True, "unclear", "0.1", NOW)
    )

    export_annotations.main(
        ["--items", str(items_path), "--saves", str(saves_path), "--out", str(out_path)]
    )

    exported = list(read_jsonl(out_path))

    assert len(exported) == 1
    assert exported[0].labels.response.value == "hallucinated"

    output = capsys.readouterr().out
    assert "Wrote 1 labelled records" in output
    assert "omitted 0 flagged items without labels" in output


def test_unknown_item_id_stops_export(tmp_path, monkeypatch, capsys):
    items_path, saves_path, out_path = setup_paths(tmp_path, monkeypatch)

    unknown = core.blind_item(record("hi-999999"))
    core.Store(saves_path).save(
        core.make_annotation(unknown, "a1", "faithful", [], guidelines="0.1", now=NOW)
    )

    with pytest.raises(SystemExit) as exc:
        export_annotations.main(
            [
                "--items",
                str(items_path),
                "--saves",
                str(saves_path),
                "--out",
                str(out_path),
            ]
        )

    assert exc.value.code == 2
    assert "not found in the items file" in capsys.readouterr().err
    assert not out_path.exists()


def test_output_outside_data_is_refused(tmp_path, monkeypatch, capsys):
    items_path, saves_path, _ = setup_paths(tmp_path, monkeypatch)
    outside_path = tmp_path / "private-export.jsonl"

    with pytest.raises(SystemExit) as exc:
        export_annotations.main(
            [
                "--items",
                str(items_path),
                "--saves",
                str(saves_path),
                "--out",
                str(outside_path),
            ]
        )

    assert exc.value.code == 2
    assert "annotations are private" in capsys.readouterr().err
    assert not outside_path.exists()


def test_changed_answer_stops_export(tmp_path, monkeypatch, capsys):
    items_path, saves_path, out_path = setup_paths(tmp_path, monkeypatch)

    original = record()
    it = core.blind_item(original)

    core.Store(saves_path).save(
        core.make_annotation(it, "a1", "faithful", [], guidelines="0.1", now=NOW)
    )

    changed = original.model_copy(update={"answer": "यह किसानों के लिए एक अलग उत्तर है।"})
    write_jsonl([changed], items_path)

    with pytest.raises(SystemExit) as exc:
        export_annotations.main(
            [
                "--items",
                str(items_path),
                "--saves",
                str(saves_path),
                "--out",
                str(out_path),
            ]
        )

    assert exc.value.code == 2
    assert "hi-000001: the answer changed since it was annotated" in (capsys.readouterr().err)
    assert not out_path.exists()


def run(items_path, saves_path, out_path):
    export_annotations.main(
        ["--items", str(items_path), "--saves", str(saves_path), "--out", str(out_path)]
    )


def test_output_in_data_but_outside_the_ignored_folder_is_refused(tmp_path, monkeypatch, capsys):
    # data/ is not gitignored as a whole, only data/annotations/ and a few other folders
    items_path, saves_path, _ = setup_paths(tmp_path, monkeypatch)
    out_path = tmp_path / "data" / "export.jsonl"

    with pytest.raises(SystemExit) as exc:
        run(items_path, saves_path, out_path)

    assert exc.value.code == 2
    assert "annotations are private" in capsys.readouterr().err
    assert not out_path.exists()


def test_an_existing_file_is_never_overwritten(tmp_path, monkeypatch, capsys):
    items_path, saves_path, _ = setup_paths(tmp_path, monkeypatch)
    it = core.blind_item(record())
    core.Store(saves_path).save(
        core.make_annotation(it, "a1", "faithful", [], guidelines="0.1", now=NOW)
    )
    # all inside data/annotations/, so only the overwrite check can refuse them
    inside_saves = tmp_path / "data" / "annotations" / "saves.jsonl"
    inside_items = tmp_path / "data" / "annotations" / "items.jsonl"
    saves_path.replace(inside_saves)
    write_jsonl([record()], inside_items)
    other_saves = tmp_path / "data" / "annotations" / "saves-a2.jsonl"
    other_saves.write_bytes(inside_saves.read_bytes())
    targets = (inside_saves, inside_items, other_saves)
    before = [t.read_bytes() for t in targets]

    for target in targets:
        with pytest.raises(SystemExit) as exc:
            run(inside_items, inside_saves, target)
        assert exc.value.code == 2
        assert "already exists" in capsys.readouterr().err

    assert [t.read_bytes() for t in targets] == before


def test_the_backup_of_an_interrupted_save_is_not_overwritten(tmp_path, monkeypatch, capsys):
    items_path, _, _ = setup_paths(tmp_path, monkeypatch)
    saves_path = tmp_path / "data" / "annotations" / "saves.jsonl"
    saves_path.write_bytes(b'{"item_id": "hi-0')  # cut mid-save: Store moves it to .torn
    torn = saves_path.with_name("saves.jsonl.torn")

    with pytest.raises(SystemExit) as exc:
        run(items_path, saves_path, torn)

    assert exc.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert torn.read_bytes() == b'{"item_id": "hi-0\n'


def test_a_missing_saves_file_is_refused(tmp_path, monkeypatch, capsys):
    items_path, saves_path, out_path = setup_paths(tmp_path, monkeypatch)

    with pytest.raises(SystemExit) as exc:
        run(items_path, saves_path, out_path)

    assert exc.value.code == 2
    assert "saves file not found" in capsys.readouterr().err
    assert not out_path.exists()


def test_an_empty_saves_file_gives_an_empty_export(tmp_path, monkeypatch):
    items_path, saves_path, out_path = setup_paths(tmp_path, monkeypatch)
    saves_path.touch()

    run(items_path, saves_path, out_path)

    assert list(read_jsonl(out_path)) == []
