# Contributing

## Commits

- Conventional Commits: `type: description` (`feat`, `fix`, `perf`, `refactor`, `revert`, `docs`, `style`, `test`, `build`, `ci`, `chore`). Use `!` before `:` for breaking changes.
- One line only, imperative, lowercase after `:`, plain ASCII, max 72 chars. No body, emojis, or co-author/generated-by trailers.
- Keep `main` linear: rebase, no merge commits.

## Code

- Keep the core engine-agnostic; engine-specific code belongs in `crates/ctx-adapters` behind `ctx-engine`.
- Do not bump engine pins alongside unrelated changes.
- No drive-by refactors, speculative abstractions, dead code, lint suppressions, or unverified generated code.
- Pass before opening a PR:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --no-fail-fast
```

## PRs and prose

- Short, factual PR descriptions: what changed, why, how it was tested.
- No filler, fluff, emojis, or smart punctuation (plain ASCII `-`, `'`, `"`, `...`).
- Comment only non-obvious invariants or workarounds; never narrate code or change history.
