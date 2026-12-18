# Contributing

Read [CLAUDE.md](CLAUDE.md) first. It is the standing brief for the research contract,
current plan and project rules. Pick one task and check for an existing claim or PR.

Clone the repository and start Docker with Compose v2. From the repository root, build
the pinned CPU environment and run the same checks as CI:

```bash
docker compose build dev
docker compose run --rm dev python -m pytest -q
docker compose run --rm dev ruff check .
docker compose run --rm dev ruff format --check .
```

The source is bind-mounted, so edits take effect without rebuilding. Rebuild after
changing dependencies. The default test configuration excludes slow, GPU and network
experiments. Real model runs follow the separate compute rules in CLAUDE.md.

Create a feature branch from `main` and keep one task per PR. Use small commits with
clear messages and no AI co-author lines. Describe the change and its verification in
the PR, and link the issue with `Closes #123`. Address every CodeRabbit and maintainer
comment with a fix or a short reply. Maintainers may also ask Claude for a review by
commenting `@claude review` (on a PR from a fork, in the conversation tab). The
maintainer reviews and merges the PR.

Use the pull request and issue templates provided in `.github/` when opening a PR or an issue.

The research requirements apply to code and documentation alike:

- Generate research numbers from files in `results/`, using scripts such as
  [make_tables.py](scripts/make_tables.py). Do not hand-type results into reports.
- Verify citations and model or dataset identifiers at their sources. Record new models
  and datasets, with revisions and licences, in [RESOURCES.md](docs/RESOURCES.md).
- Record non-obvious choices in [DECISIONS.md](docs/DECISIONS.md) and completed work,
  verification and remaining work in [PROGRESS.md](docs/PROGRESS.md).
- Keep span offsets tied to the original text. Normalisation needs an offset map back
  to the original character positions.

Code lives in `src/indichallu/`, with tests in `tests/` and configuration in `configs/`.
Runnable commands live in `scripts/`. The plan and research records are in `docs/`.
The full layout is in [CLAUDE.md, section 5](CLAUDE.md#5-repository-layout).
