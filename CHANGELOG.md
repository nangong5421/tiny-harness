# Changelog

## 0.2.0 (2026-12-30)

### Breaking

- `run()` refuses every tool that `approve` does not cover, unless it is marked only `@safe`. Before, only `@danger` tools were refused. Mark harmless tools `@safe`, or add the `approve` plugin. A `before_tool` hook of your own needs the names it covers in its attribute `approves`.

### Added

- `tiny --version`.
- A warning for the author of a tools file when a function has no docstring or type hints.
- Errors in a tools file or a tool show the file name and line.
- Type information for type checkers (`py.typed`).
- Packed files include the license.
- README in Simplified Chinese and Japanese.

## 0.1.0 (2026-12-28)

First release.
