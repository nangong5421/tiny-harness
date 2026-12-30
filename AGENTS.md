# AGENTS.md

tiny-harness: a lightweight agent harness in Python. It lets a model call Python functions written by the user, and is extended with hooks.

## Commands

- Install: `uv sync --locked`
- Before merging: `uv run scripts/check.py`, the exit code must be 0.
- One test file: `uv run pytest tests/test_core.py`

## Structure

| File | Responsibility |
|---|---|
| `tiny/core.py` | The loop and running tools |
| `tiny/schema.py` | Type hints to JSON Schema, checking and converting arguments; must not import `core.py` |
| `tiny/models.py` | OpenAI-compatible servers |
| `tiny/risk.py`, `tiny/plugins.py` | Risk marks, approval, limits on context and output |
| `tiny/chats.py` | Saving chats and reading them back |
| `tiny/text.py` | How tool calls are shown as text |
| `tiny/__main__.py` | Command line, plain text chat, packing |
| `tiny/ui.py`, `tiny/view.py` | Full-screen chat; `ui` imports `view`, never the other way round |

## Rules

- Branch from `develop` as `<account>/<type>/<topic>`. Commit as `<Type>: <description>`, with the description in Traditional Chinese. Type is one of `Feat`, `Fix`, `Refactor`, `Docs`, `Test` or `Chore`.
- Do not add agent attribution to commits or pull requests. Ask before pushing, releasing or rewriting history.
- Do not read or print `.env`, `.env.*` or credentials. The exception is `.env.development.example`, which holds no real values.
- Ask before adding dependencies or changing settings or permissions.
- The core only has the loop, tools, hooks and the model interface. Specific tools, storage and multiple agents are built by users on these interfaces.
- `tiny/` uses functions only and defines no classes. It supports Python 3.9.
- Only `ui.py` and `view.py` may import prompt_toolkit. If another file does, exclude it in `pack()`.
- Keep `README.md`, `README.zh-TW.md`, `README.zh-CN.md` and `README.ja.md` in sync.
- Write everything else in the repository in English.
