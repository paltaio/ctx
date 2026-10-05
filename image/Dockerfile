FROM debian:stable-slim
LABEL ctx.image.version=7
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/ctx/bin
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git ripgrep jq curl wget python3 unzip xz-utils \
       openssh-client gnupg procps psmisc file tree patch zip bzip2 zstd iproute2 iputils-ping dnsutils netcat-openbsd \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home --shell /bin/bash agent
COPY ctx-shim /usr/local/bin/ctx-shim
RUN ln -s /usr/local/bin/ctx-shim /usr/local/bin/ctx \
    && mkdir -p /usr/local/lib/ctx/guard \
    && ln -s /usr/local/bin/ctx-shim /usr/local/lib/ctx/guard/rm
