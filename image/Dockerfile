FROM debian:stable-slim
LABEL ctx.image.version=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git ripgrep jq \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home --shell /bin/bash agent
COPY ctx-shim /usr/local/bin/ctx-shim
RUN ln -s /usr/local/bin/ctx-shim /usr/local/bin/ctx
