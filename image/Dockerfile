ARG CLAUDE_VERSION=2.1.201

FROM debian:stable-slim AS fetch
ARG CLAUDE_VERSION
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl jq \
    && rm -rf /var/lib/apt/lists/*
RUN set -eu; \
    base="https://downloads.claude.ai/claude-code-releases/${CLAUDE_VERSION}"; \
    curl -fsSL "${base}/manifest.json" -o /tmp/manifest.json; \
    curl -fsSL "${base}/linux-x64/claude" -o /tmp/claude; \
    echo "$(jq -r '.platforms["linux-x64"].checksum' /tmp/manifest.json)  /tmp/claude" | sha256sum -c; \
    chmod 0755 /tmp/claude

FROM debian:stable-slim
ARG CLAUDE_VERSION
LABEL ctx.claude.version=${CLAUDE_VERSION}
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git ripgrep jq \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home --shell /bin/bash agent
COPY --from=fetch /tmp/claude /usr/local/bin/claude
COPY ctx-shim /usr/local/bin/ctx-shim
RUN ln -s /usr/local/bin/ctx-shim /usr/local/bin/ctx
