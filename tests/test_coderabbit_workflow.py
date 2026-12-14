"""D-043: the workflow that asks CodeRabbit to review outside contributors' pull requests.

It runs on ``pull_request_target`` with a maintainer's token, so it must never run code
from the pull request or put text the PR author controls into a command."""

import re
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "coderabbit-request.yml"

# The only values the step may take from the event: the repository and the PR number.
ALLOWED_ENV = {
    "GH_TOKEN": "${{ secrets.CODERABBIT_TRIGGER_TOKEN }}",
    "REPO": "${{ github.repository }}",
    "PR_NUMBER": "${{ github.event.pull_request.number }}",
}


def load():
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    wf["on"] = wf.pop(True, wf.get("on"))  # YAML 1.1 reads the key `on` as True
    return wf


def test_runs_only_when_a_pull_request_is_opened_or_becomes_ready():
    wf = load()
    assert set(wf["on"]) == {"pull_request_target"}
    assert set(wf["on"]["pull_request_target"]["types"]) == {
        "opened",
        "reopened",
        "ready_for_review",
    }
    assert wf["permissions"] == {}  # GITHUB_TOKEN gets nothing; the secret does the posting


def test_skips_drafts_and_collaborators():
    [job] = wf_jobs = list(load()["jobs"].values())
    assert len(wf_jobs) == 1
    cond = job["if"]
    assert "github.event.pull_request.draft == false" in cond
    for association in ("OWNER", "MEMBER", "COLLABORATOR"):
        assert association in cond


def test_never_runs_pull_request_code_or_author_text():
    [job] = load()["jobs"].values()
    for step in job["steps"]:
        assert "uses" not in step  # no checkout, no third-party actions
        assert "${{" not in step["run"]  # event values reach the script only through env
        assert step.get("env", {}) == ALLOWED_ENV
    text = WORKFLOW.read_text(encoding="utf-8")
    for field in ("title", "body", "head_ref", "head.ref", "head.label", "user.login"):
        assert not re.search(rf"\$\{{\{{[^}}]*pull_request\.{re.escape(field)}", text), field


def test_posts_exactly_the_review_request_and_skips_without_the_secret():
    [job] = load()["jobs"].values()
    [step] = job["steps"]
    script = step["run"]
    assert "-f body='@coderabbitai review'" in script
    assert 'if [ -z "$GH_TOKEN" ]' in script and "exit 0" in script
