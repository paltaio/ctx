# A login shell reads /etc/profile, which sets PATH anew and drops the
# command-guard directory. CTX_GUARD=1 marks an exec that runs under the
# guard; the directory goes back first there.
if [ "${CTX_GUARD:-}" = 1 ]; then
    case "${PATH:-}" in
        /usr/local/lib/ctx/guard | /usr/local/lib/ctx/guard:*) ;;
        *) export PATH="/usr/local/lib/ctx/guard${PATH:+:$PATH}" ;;
    esac
fi
