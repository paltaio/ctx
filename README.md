# ctx

ctx runs coding-agent CLIs (Claude Code, Codex, opencode, Grok Build, Google
Antigravity) inside Docker sandboxes and exposes their sessions and events
through one JSONL API.

## Engines

| Engine id | CLI | Pinned version |
|---|---|---|
| `claude` | Claude Code | 2.1.358 |
| `codex` | Codex | 0.180.0 |
| `opencode` | opencode | 2.6.7 |
| `grok` | Grok Build | 1.0.116 |
| `antigravity` | Google Antigravity | 1.6.4 |

`ctx image fetch` downloads the pinned versions. The pin is also the oldest
version ctx runs: a lower `version` under `[engines.<id>]` in `config.toml` is
refused. `antigravity` runs only at its pinned version.

For an `antigravity` profile that signs in with a Google account:

- One Google login must not be shared between people.
- Google may use the prompts of a consumer account unless the account's
  telemetry setting is off.

## Requirements

- x86_64 Linux
- Nix with flakes, for the dev shell
- Docker, reached through `DOCKER_HOST` or the default local socket

## Build

Run from the repository root:

```sh
nix develop -c cargo build --release -p ctx --target x86_64-unknown-linux-musl
nix develop -c cargo build --release -p ctx-shim --target x86_64-unknown-linux-musl
target/x86_64-unknown-linux-musl/release/ctx image build
```

`ctx image build` builds `image/Dockerfile` with the musl shim and tags the
result `ctx-sandbox:latest`.

## Run

- `ctx serve --socket PATH` serves the API on a unix socket; `--ws ADDR[:PORT]`
  adds a WebSocket listener.
- `ctx stdio` serves one connection over stdin and stdout. Beside a running
  daemon it needs a `--state-dir` of its own.

State and `config.toml` live in `~/.local/state/ctx` unless `--state-dir` or
`--config` say otherwise. `ctx` with no arguments prints the full usage.

## Test

```sh
nix develop -c cargo test --workspace
```

Tests that need Docker or a real engine are `#[ignore]`d. To run one suite,
build the fake engine first, since `-p ctx` does not build it:

```sh
nix develop -c cargo build -p ctx-fake-engine
nix develop -c cargo test -p ctx --test NAME -- --ignored --test-threads 1
```
