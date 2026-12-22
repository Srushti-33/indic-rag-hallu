"""Validate the GPU notebook's settings on CPU without running its GPU jobs."""

import ast
import json
import shlex
from pathlib import Path

import pytest

from indichallu.runs import _NAME_RE

NAMES = {"BRANCH", "REPO_URL", "INDICQA_LANGS", "COMMANDS", "EXTRA_OUTPUTS", "ZIP_NAME"}


def settings_tree():
    path = Path(__file__).parents[1] / "notebooks/gpu_runner.ipynb"
    notebook = json.loads(path.read_text("utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    first = next(c for c in notebook["cells"] if c["cell_type"] == "code")
    return ast.parse("".join(first["source"]))


def setting_assignment(node, name):
    return isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == name for target in node.targets
    )


def test_settings_cell_defines_every_setting(monkeypatch):
    tree = settings_tree()
    assert all(any(setting_assignment(node, name) for node in tree.body) for name in NAMES)
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "test")
    exec(compile(tree, "<notebook settings>", "exec"), {})


@pytest.mark.parametrize("name", sorted(NAMES))
def test_deleted_setting_fails_in_the_settings_cell(monkeypatch, name):
    tree = settings_tree()
    tree.body = [node for node in tree.body if not setting_assignment(node, name)]
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "test")
    with pytest.raises(ValueError, match=f"{name} is missing"):
        exec(compile(tree, "<notebook settings>", "exec"), {})


@pytest.mark.parametrize(
    "name,value",
    [
        ("BRANCH", " "),
        ("BRANCH", 42),
        ("REPO_URL", "http://example.invalid/repo"),
        ("REPO_URL", None),
        ("INDICQA_LANGS", [""]),
        ("INDICQA_LANGS", "hi"),
        ("INDICQA_LANGS", [1]),
        ("COMMANDS", []),
        ("COMMANDS", "python script.py"),
        ("COMMANDS", [""]),
        ("EXTRA_OUTPUTS", "results"),
        ("EXTRA_OUTPUTS", [1]),
        ("ZIP_NAME", "results"),
        ("ZIP_NAME", 42),
    ],
)
def test_wrong_setting_names_the_setting(monkeypatch, name, value):
    tree = settings_tree()
    for node in tree.body:
        if setting_assignment(node, name):
            node.value = ast.parse(repr(value), mode="eval").body
    ast.fix_missing_locations(tree)
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "test")
    with pytest.raises(ValueError, match=f"{name} is invalid"):
        exec(compile(tree, "<notebook settings>", "exec"), {})


def test_empty_languages_allow_jobs_without_dataset_downloads(monkeypatch):
    tree = settings_tree()
    for node in tree.body:
        if setting_assignment(node, "INDICQA_LANGS"):
            node.value = ast.parse("[]", mode="eval").body
    ast.fix_missing_locations(tree)
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "test")
    settings = {}
    exec(compile(tree, "<notebook settings>", "exec"), settings)
    assert settings["INDICQA_LANGS"] == []


def test_every_run_name_in_the_commands_is_accepted(monkeypatch):
    """start_run rejects e.g. an underscore, after the session is already set up (#164)."""
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "test")
    settings = {}
    exec(compile(settings_tree(), "<notebook settings>", "exec"), settings)
    for command in settings["COMMANDS"]:
        args = shlex.split(command)
        if "--name" in args:
            name = args[args.index("--name") + 1]
            assert _NAME_RE.match(name), f"{name!r} in: {command}"
