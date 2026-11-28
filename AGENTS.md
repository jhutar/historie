# AGENTS.md

Guidance for AI coding agents working in this repo.

## Project

Tools for transcribing/translating scanned handwritten historical documents
(16.-17. c. Czech lands) via multimodal LLMs. Full design: `docs/tool-design.md`
— read it before changing tool behavior.

## Layout

- `tools/` — uv-managed Python project. Shared lib in `tools/historie/`,
  CLIs as `tools/*.py`, tests in `tools/tests/`.
- `glossary/glossary.json` — historical→modern name mappings, injected into
  prompts. Edit data only, keep schema `[{old, modern, note}]`.
- `transcribed/` — generated output. Never hand-edit; regenerate instead.
- `docs/` — design docs. Keep `tool-design.md` in sync with code changes.

## Commands (run from `tools/`)

```bash
uv sync                 # install deps
uv run pytest           # run tests
uv run prepare.py --help
uv run transcribe.py --help
uv run translate.py --help
```

## Conventions

- Commits: Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`,
  `chore:`), English, imperative mood.
- Python 3.14+, type hints on public functions, docstring on every function.
- Logging via `logging` module only (no print). Use `logsetup.configure()`;
  log split decisions, token estimates, retries at INFO/DEBUG.
- Fail fast. Only API calls retry (3×, exponential backoff).
- Provider code: keep `BaseProvider` interface stable; new backend =
  one class + one registry entry. Lazy-import SDKs inside provider classes.
- Prompts live in `historie/prompts.py`, written in Czech, domain-tuned for
  chancery script. Don't scatter prompt strings in CLIs.
- No new runtime deps without updating `docs/tool-design.md` Dependencies
  section.

## Do not

- Commit scan images or large binaries (they stay untracked in repo root /
  are supplied by the user).
- Commit API keys. Keys come from env: `AIROUTER_API_KEY`, `GEMINI_API_KEY`.
- Add ML models or heavy deps for detection — OpenCV heuristics only.
- Silently change output Markdown structure (frontmatter keys) — downstream
  MD→HTML pipeline depends on it.
