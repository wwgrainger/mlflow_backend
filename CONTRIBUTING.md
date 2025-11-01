# Contributing to mlflow_backend

Welcome! `mlflow_backend` is a young project that bridges MLflow models with Triton Inference Server. We are still shaping our processes, so early contributions have an outsized impact. This guide explains how to help us grow the project while keeping quality high.

## Let's Collaborate
- Start a GitHub issue (or comment on an existing one) before building anything substantial so we can refine scope together.
- Unsure where to begin? Look for issues tagged `good first issue` or `help wanted`, or open a draft proposal describing the idea you have in mind.
- We are happy to review or brainstorm implementation details—just ask in the issue or discussion thread.

## Local Setup
- Use Poetry to install dependencies: `poetry install`.
- Explore the available `nox` sessions with `poetry run nox -l` so you know which tests exist.
- When in doubt, run `poetry run nox -s unit_tests` before committing changes.

## Working on a Change
- Keep pull requests focused and bite-sized; smaller reviews move faster.
- Update docs, examples, and configuration notes whenever behavior changes.
- For performance-sensitive tweaks, share quick benchmarks or reasoning in the PR description so we understand the trade-offs.

## Commit Messages
We use [Conventional Commits](https://www.conventionalcommits.org/) because they feed semantic releases and release notes. Format every commit as `<type>: <description>`, for example:
- `feat: add artifact manifest builder`
- `fix: handle missing signature names`

Common types: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `ci`. Add `BREAKING CHANGE` in the commit body if you introduce a breaking API change.

## Tests Are Mandatory
The backend aims to support many different types of models and various MLFlow schemas, so every feature or bug fix must ship with tests:
- Support for new MLFlow flavors or bug fixes for existing likely need additions to the [e2e testing suite](./tests/e2e/README.md).
- Bug fixes or improvements for the `mlflow_backend_utils` package should include unit tests or integration tests
  - Unit tests go in the `tests/unit/` directory and should use mocks to isolate behavior and avoid external dependencies.
  - Integration tests go in the `tests/integration/` directory and can use real dependencies, there is a kind k8s cluster available for testing purposes. Please see the [conftest.py](./tests/integration/conftest.py) for available fixtures.
- Ensure tests cover edge cases and error conditions, not just the happy path.
- Please run the relevant `nox` sessions locally and record the results in your PR.

## Pull Requests
Before requesting a review:
1. Rebase on `main` and resolve conflicts.
2. Ensure each commit follows Conventional Commits.
3. Run the appropriate `nox` sessions (at minimum `unit_tests`).
4. Fill in the pull request template so reviewers understand the motivation and coverage.

While waiting for review:
- Keep discussion on the PR to preserve context for future readers.
- Respond to feedback with follow-up commits (also using Conventional Commits) and mark threads resolved once addressed.

## Need Help?
Drop a comment on your issue or PR if you get stuck. Because the project is still new, maintainers may need a little time to respond, but we will do our best to unblock you quickly. We are grateful for every contribution that helps establish a solid foundation for the Triton + MLflow community.

We appreciate your contribution and support as we build this project together!
