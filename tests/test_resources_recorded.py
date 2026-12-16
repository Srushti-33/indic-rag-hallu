"""Every model a config names is recorded in docs/RESOURCES.md (CLAUDE.md §2).

A config that names a new model, or moves a model to a new revision, must come
with its row in RESOURCES (HF ID, revision, licence, gating). The revision is
looked for in a table row that names the model, so a revision recorded for a
different model does not count. RESOURCES writes revisions shortened to 12
characters, so that is what is looked for.
"""

from __future__ import annotations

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
    """Table rows of RESOURCES that name `model_id` in backticks."""
    cell = f"`{model_id}`"
    return [
        line
        for line in resources_text.splitlines()
        if line.lstrip().startswith("|") and cell in line
    ]


def missing_from_resources(refs, resources_text: str) -> list[str]:
    problems = []
    for model_id, revision, source in refs:
        rows = _rows_naming(model_id, resources_text)
        if not rows:
            problems.append(f"{source}: model_id {model_id} has no row in docs/RESOURCES.md")
        elif revision and not any(revision[:SHORT_REVISION] in row for row in rows):
            # The revision must sit in a row for this model, not anywhere in the file:
            # another model's revision does not count.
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
        ("model_id: org/made-up-model\n", ["model_id org/made-up-model has no row"]),
        (
            "embedders:\n  - name: x\n    model_id: BAAI/bge-m3\n    revision: deadbeefdeadbeef\n",
            ["BAAI/bge-m3 revision deadbeefdead is not in"],
        ),
        (
            # A revision recorded for a different model (multilingual-e5-large) is rejected.
            "model_id: BAAI/bge-m3\nrevision: 3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3\n",
            ["BAAI/bge-m3 revision 3d7cfbdacd47 is not in its docs/RESOURCES.md row"],
        ),
        ("outer:\n  inner:\n    model_id: BAAI/bge-m3\n    revision: 5617a9f61b028005\n", []),
    ],
)
def test_check_catches_unrecorded_models_and_revisions(tmp_path, yaml_text, expected):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "x.yaml").write_text(yaml_text, encoding="utf-8")
    problems = missing_from_resources(
        collect_model_refs(configs), RESOURCES.read_text(encoding="utf-8")
    )
    assert len(problems) == len(expected)
    for problem, fragment in zip(problems, expected, strict=True):
        assert fragment in problem
