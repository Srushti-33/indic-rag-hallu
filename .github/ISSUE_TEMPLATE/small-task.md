---
name: Small task
about: A focused task suitable for a new contributor.
labels: good first issue
---

## Context

<!-- Explain why this task is needed. -->

## Task

<!-- Describe the changes required. -->

## Done when

<!-- List the acceptance criteria. -->

---

**How to work on this** (applies to every small issue)

- Read `CLAUDE.md` first: it is the project's standing brief.
- Make a feature branch from `main` (never commit to `main`), and open a PR with `gh pr create` that says what changed and how it was tested. One issue per PR, and write `Closes #<this issue>` in the PR description.
- Run the tests in Docker: `docker compose run --rm dev python -m pytest -q`, and also `ruff check .` and `ruff format --check .`. CI runs the same.
- Never type a number, citation, model ID or dataset ID that you have not checked at its source. Do not regenerate or edit anything under `results/`.
- No AI co-author lines (`Co-Authored-By: …`) in commit messages.
- The PR is reviewed (CodeRabbit or Claude, then the maintainer) before merging. Answer every review comment, by a fix or a short reply.