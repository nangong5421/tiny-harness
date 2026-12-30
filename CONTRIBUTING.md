# Contributing

See the [README](README.md) for how to install and run tiny-harness. Everyone who takes part must follow the [Code of Conduct](CODE_OF_CONDUCT.md). Report security issues privately, as described in [SECURITY.md](SECURITY.md).

Issues and pull requests can be in English or Traditional Chinese.

## Workflow

1. Create a branch named `<account>/<type>/<topic>` from the latest `develop`, such as `member-a/feat/chat-search` or `member-b/fix/resume-last`.
2. Add tests for the change. For a bug fix, include the failing result before the change and the passing result after it.
3. Before merging, run `uv run scripts/check.py`. The exit code must be 0.
4. Open a pull request against `develop` and fill in every field of the template.
5. Once CI passes and the maintainer approves, it is merged with "Rebase and merge".

`main` holds stable releases only. The maintainer fast-forwards it from `develop`; nobody else pushes to it.

## Commit messages

The format is `<Type>: <description>`, with the description in Traditional Chinese. Type is one of `Feat`, `Fix`, `Refactor`, `Docs`, `Test` or `Chore`.

```text
Fix: 修正空的存檔使 --resume last 失效
Docs: 補齊本機安裝步驟
```

## Environment variables

The program reads the server address and key from `API_URL` and `API_KEY` in the environment. It does not load `.env` files. When a variable is added or removed, update `.env.development.example` as well. Never commit real `.env.*` files, credentials or personal settings.

## Releases

Versions follow SemVer, and `VERSION` is the only source. During `0.x`, breaking changes raise MINOR. Before a release, add the version and date to `CHANGELOG.md`. Stable tags are named `vX.Y.Z` and are never moved or reused.

When a stable tag is pushed, `publish.yml` checks it and publishes to PyPI. The tag must match `VERSION`, and its commit must already be on `main`.

## License

Contributions are covered by the [LICENSE](LICENSE).
