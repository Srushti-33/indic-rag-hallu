"""Every model a config names is recorded in docs/RESOURCES.md (CLAUDE.md §2).

A config that names a new model, or moves a model to a new revision, must come
with its row in RESOURCES (HF ID, revision, licence, gating). The revision is
looked for in a table row that names the model, so a revision recorded for a
different model does not count. RESOURCES writes revisions shortened to 12
characters, so that is what is looked for.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
RESOURCES = ROOT / "docs" / "RESOURCES.md"
SHORT_REVISION = 12


def _model_refs(node, source: str, found: list[tuple[str, str | None, str]]) -> None:
    """Collect (model_id, revision or None, config file) from any depth of a YAML tree."""
    if isinstance(node, dict):
        model_id = node.get("model_id")
        if isinstance(model_id, str) and model_id.strip():
            revision = node.get("revision")
            found.append((model_id.strip(), str(revision).strip() if revision else None, source))

        for key in ("model", "hf_source"):
            model_id = node.get(key)
            if isinstance(model_id, str) and re.fullmatch(r"[\w.-]+/[\w.-]+", model_id.strip()):
                revision = node.get("hf_revision")
                found.append(
                    (model_id.strip(), str(revision).strip() if revision else None, source)
                )

        for value in node.values():
            _model_refs(value, source, found)
    elif isinstance(node, list):
        for value in node:
            _model_refs(value, source, found)


def collect_model_refs(configs: Path = CONFIGS) -> list[tuple[str, str | None, str]]:
    found: list[tuple[str, str | None, str]] = []
    for path in sorted([*configs.rglob("*.yaml"), *configs.rglob("*.yml")]):
        with path.open(encoding="utf-8") as handle:
            for document in yaml.safe_load_all(handle):
                _model_refs(document, path.relative_to(configs.parent).as_posix(), found)
    return found


def _rows_naming(model_id: str, resources_text: str) -> list[str]:
    """Return revision cells for table rows naming the model."""
    model_cell = f"`{model_id}`"
    model_index = revision_index = None
    revisions = []

    for line in resources_text.splitlines():
        if not line.strip().startswith("|"):
            model_index = revision_index = None
            continue

        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]

        if "Revision" in cells or "HF revision" in cells:
            revision_header = "HF revision" if "HF revision" in cells else "Revision"
            revision_index = cells.index(revision_header)
            model_index = revision_index - 1
            continue

        if (
            model_index is not None
            and revision_index is not None
            and 0 <= model_index < len(cells)
            and revision_index < len(cells)
            and model_cell in cells[model_index]
        ):
            revisions.append(cells[revision_index])

    return revisions


def missing_from_resources(refs, resources_text: str) -> list[str]:
    problems = []
    for model_id, revision, source in refs:
        rows = _rows_naming(model_id, resources_text)
        if not rows:
            problems.append(f"{source}: model_id {model_id} has no row in docs/RESOURCES.md")
        elif revision and not any(f"`{revision[:SHORT_REVISION]}`" in cell for cell in rows):
            # Match the revision cell, not the model name or other row text.
            problems.append(
                f"{source}: {model_id} revision {revision[:SHORT_REVISION]} "
                "is not in its docs/RESOURCES.md row"
            )
    return problems


def test_configs_name_at_least_one_model():
    # Guards the walk itself: if it found nothing, the check below would pass vacuously.
    assert collect_model_refs()


def test_every_config_model_is_recorded_in_resources():
    problems = missing_from_resources(collect_model_refs(), RESOURCES.read_text(encoding="utf-8"))
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    ("yaml_text", "expected"),
    [
        (
            "model_id: example/missing-model\n",
            ["model_id example/missing-model has no row"],
        ),
        (
            "embedders:\n  - name: x\n"
            "    model_id: example/encoder\n"
            "    revision: deadbeefdeadbeef\n",
            ["example/encoder revision deadbeefdead is not in"],
        ),
        (
            # A revision recorded for another model is rejected.
            "model_id: example/encoder\nrevision: bbbbbbbbbbbbbbbb\n",
            ["example/encoder revision bbbbbbbbbbbb is not in its docs/RESOURCES.md row"],
        ),
        (
            "outer:\n  inner:\n    model_id: example/encoder\n    revision: aaaaaaaaaaaaaaaa\n",
            [],
        ),
        (
            "model: example/generator\nhf_revision: cccccccccccccccc\n",
            [],
        ),
        (
            "model: example/missing-model\nhf_revision: cccccccccccccccc\n",
            ["model_id example/missing-model has no row"],
        ),
        (
            "model: example/generator\nhf_revision: deadbeefdeadbeef\n",
            ["example/generator revision deadbeefdead is not in"],
        ),
        (
            "model: local-model:latest\n",
            [],
        ),
        (
            "model: local-model:latest\n"
            "hf_source: example/generator\n"
            "hf_revision: cccccccccccccccc\n",
            [],
        ),
        (
            "model: local-model:latest\n"
            "hf_source: example/missing-model\n"
            "hf_revision: cccccccccccccccc\n",
            ["model_id example/missing-model has no row"],
        ),
        (
            "hf_source: example/generator\nhf_revision: deadbeefdeadbeef\n",
            ["example/generator revision deadbeefdead is not in"],
        ),
        (
            # Text in the model name must not count as a revision.
            "model: example/generator\nhf_revision: example\n",
            ["example/generator revision example is not in"],
        ),
        (
            # A partial revision must not count as an exact match.
            "model: example/generator\nhf_revision: cccc\n",
            ["example/generator revision cccc is not in"],
        ),
    ],
)
def test_check_catches_unrecorded_models_and_revisions(tmp_path, yaml_text, expected):
    resources_text = """
| Model | Revision |
|---|---|
| `example/encoder` | `aaaaaaaaaaaa` |
| `example/other-model` | `bbbbbbbbbbbb` |
| `example/generator` | `cccccccccccc` |
"""
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "x.yaml").write_text(yaml_text, encoding="utf-8")
    refs = collect_model_refs(configs)
    problems = missing_from_resources(refs, resources_text)
    assert len(problems) == len(expected)
    for problem, fragment in zip(problems, expected, strict=True):
        assert fragment in problem
