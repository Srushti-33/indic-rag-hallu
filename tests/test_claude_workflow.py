"""D-045: the "@claude" workflow stays review-only, pinned, and limited to write access.

It reads pull requests from forks, so it must never push, never check out a pull
request's code itself, and never let people without write access or bots trigger it."""

import re
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "claude.yml"
SHA = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")


def load():
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    wf["on"] = wf.pop(True, wf.get("on"))  # YAML 1.1 reads the key `on` as True
    return wf


def job():
    [j] = load()["jobs"].values()
    return j


def action_step():
    [step] = [s for s in job()["steps"] if s.get("uses", "").startswith("anthropics/")]
    return step


def test_runs_only_on_comments_that_mention_claude():
    wf = load()
    assert set(wf["on"]) == {"issue_comment", "pull_request_review_comment", "pull_request_review"}
    assert "pull_request_target" not in wf["on"] and "issues" not in wf["on"]
    cond = job()["if"]
    assert cond.count("contains(") == 3 and cond.count("'@claude'") == 3


def test_review_events_skip_fork_pull_requests():
    """GitHub gives review events on fork pull requests no secrets and a read-only token,
    so they could only fail; on forks, "@claude" goes in a conversation comment."""
    same_repo = "github.event.pull_request.head.repo.full_name == github.repository"
    clauses = job()["if"].split("||")
    assert len(clauses) == 3
    for clause in clauses:
        assert (same_repo in clause) == ("'issue_comment'" not in clause), clause


def test_permissions_are_review_only():
    assert load()["permissions"] == {}
    assert job()["permissions"] == {
        "contents": "read",
        "pull-requests": "write",
        "issues": "write",
        "actions": "read",
    }
    args = action_step()["with"]["claude_args"]
    assert '"Bash(git push:*)"' in args and '"mcp__github_file_ops"' in args


def test_the_review_model_and_effort_are_fixed():
    args = action_step()["with"]["claude_args"]
    lines = [line.strip() for line in args.splitlines()]
    assert "--model claude-sonnet-5-6" in lines and "--effort medium" in lines


def test_every_action_is_pinned_to_a_commit():
    for step in job()["steps"]:
        if "uses" in step:
            assert SHA.match(step["uses"]), step["uses"]


def test_checkout_is_the_default_branch_not_the_pull_request():
    [checkout] = [s for s in job()["steps"] if s.get("uses", "").startswith("actions/checkout@")]
    # Review events would otherwise check out the pull request's merge commit
    assert checkout["with"]["ref"] == "${{ github.event.repository.default_branch }}"


def test_only_people_with_write_access_can_trigger_it():
    """The action's defaults refuse commenters without write access and all bots; these
    inputs would weaken that and must stay unset."""
    w = action_step()["with"]
    for risky in ("allowed_non_write_users", "allowed_bots", "anthropic_api_key"):
        assert risky not in w, risky
    # GitHub access is the job's own token, limited to the permissions above: not the Claude
    # app's installation token (which can write code) and never a personal access token
    assert w["github_token"] == "${{ secrets.GITHUB_TOKEN }}"
    assert w.get("restrict_untrusted_prs", "true") == "true"
    assert w["allow_fork_prs"] == "true"  # outside contributors' PRs can be reviewed
    assert w["claude_code_oauth_token"] == "${{ secrets.CLAUDE_CODE_OAUTH_TOKEN }}"
