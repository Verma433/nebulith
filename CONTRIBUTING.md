# Contributing to Nebulith

## Setup

Requirements are listed in [docs/02-design/dev-environment.md](docs/02-design/dev-environment.md).

```bash
uv sync                 # create .venv with Python 3.12 and all dev tools
uv run nebulith --help  # run the CLI from source
```

## Quality gate

Every change must pass the same checks CI runs:

```bash
uv run ruff format .    # format
uv run ruff check .     # lint
uv run pyright          # strict type check
uv run lint-imports     # architecture layer contracts
uv run pytest           # tests; GPU tests run automatically when an NVIDIA GPU is present
```

## Conventions

- **Design first.** Changes to behavior or architecture start with an update to the SRS, the architecture document or a new ADR in `docs/`.
- **Self-explanatory code.** Prefer clear names and small functions over comments. Comment only on the non-obvious *why*.
- **Typed and validated.** `src/` is checked with Pyright strict. User input crosses into the system only through Pydantic models.
- **Layering.** `spec` imports nothing internal; `hardware` may import `spec`; `cli` sits on top. `lint-imports` enforces this.
- **Tests.** Every bug fix comes with a test that fails without it. Mark tests that need hardware with `gpu` or `remote`.
- **Commits.** Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`) and sign off (`git commit -s`) to certify the [DCO](https://developercertificate.org/).
