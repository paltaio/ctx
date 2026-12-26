#!/bin/bash
# release.sh <source dir> <triple> <target dir> <output file>
#
# Builds the stripped release binary of ctx-agent, and writes the unstripped one
# next to it as <output file>.sym. Triples: mipsel-unknown-linux-musl,
# mips-unknown-linux-musl, x86_64-unknown-linux-musl,
# armv7-unknown-linux-musleabihf, aarch64-unknown-linux-musl.
#
# Environment:
#   IMMEDIATE_ABORT=1  panics end the process without a message
#   SHALLOW_DEBUG=1    {:?} of a struct or enum prints its name alone
#   EXTRA              more flags for rustc
#   CARGO_ARGS         more arguments for cargo
#
# Needs the pinned nightly with rust-src and llvm-tools, cargo-zigbuild and zig.
set -euo pipefail

toolchain=nightly-2026-10-17
sysroot=$(rustc "+$toolchain" --print sysroot)
host=$(rustc "+$toolchain" -vV | sed -n 's/^host: //p')
tools=$sysroot/lib/rustlib/$host/bin

# Called as the linker: zig compiles its libc and works out the link command,
# which then runs once more with what zig cc refuses or leaves out.
if [ "${1:-}" = --link ]; then
  shift
  args=("$@")
  for ((i = 0; i < $#; i++)); do
    [ "${args[i]}" = -o ] && out=${args[i + 1]}
  done
  log=$out.link.log
  # -Os also selects a libc built for size.
  # shellcheck disable=SC2086
  cargo-zigbuild zig cc -- $LINK_TARGET "$@" -Os -v >"$log" 2>&1 || {
    cat "$log" >&2
    exit 1
  }
  read -r -a command < <(grep '^ld.lld ' "$log" | tail -n 1)
  for i in "${!command[@]}"; do
    case ${command[i]} in
      */libunwind.a) command[i]=$LINK_DIR/stubs.o ;;
      --eh-frame-hdr) command[i]=--no-eh-frame-hdr ;;
    esac
  done
  case " ${command[*]} " in *"/stubs.o "*) ;; *)
    echo "release.sh: the link command names no libunwind.a" >&2
    exit 1
    ;;
  esac
  exec "$tools/gcc-ld/ld.lld" "${command[@]:1}" --icf=all --no-eh-frame-hdr -T "$LINK_DIR/discard.ld"
fi

src=$(realpath "$1") triple=$2 target=$3 output=$4
mkdir -p "$target" "$(dirname "$output")"
target=$(realpath "$target") output=$(realpath "$(dirname "$output")")/$(basename "$output")

llvm=(-apply-ext-tsp-for-size)
flags=(-Zlocation-detail=none -Cforce-unwind-tables=no -Clink-arg=-Os)
case $triple in
  mipsel-unknown-linux-musl | mips-unknown-linux-musl)
    LINK_TARGET="-g -fno-sanitize=all -target ${triple%%-*}-linux-musleabi"
    flags+=(-Ctarget-feature=+crt-static -Clink-self-contained=no -Crelocation-model=static)
    llvm+=(-disable-mips-df-succbb-search=false -mips-tail-calls -min-jump-table-entries=8)
    ;;
  x86_64-unknown-linux-musl)
    LINK_TARGET="-g -fno-sanitize=all -target x86_64-linux-musl"
    flags+=(-Crelocation-model=static)
    llvm+=(-enable-machine-outliner -min-jump-table-entries=8 -tail-merge-size=2)
    ;;
  armv7-unknown-linux-musleabihf)
    LINK_TARGET="-g -fno-sanitize=all -mcpu=generic+v7a+vfp3-d32+thumb2-neon -target arm-linux-musleabihf"
    flags+=(-Crelocation-model=static -Ctarget-feature=+thumb-mode)
    llvm+=(-enable-machine-outliner)
    ;;
  aarch64-unknown-linux-musl)
    LINK_TARGET="-g -fno-sanitize=all -target aarch64-linux-musl"
    llvm+=(-enable-machine-outliner)
    ;;
  *)
    echo "release.sh: no recipe for $triple" >&2
    exit 1
    ;;
esac
for option in "${llvm[@]}"; do flags+=("-Cllvm-args=$option"); done
build_std=std,panic_abort
[ -z "${IMMEDIATE_ABORT:-}" ] || flags+=(-Zunstable-options -Cpanic=immediate-abort)
[ -z "${SHALLOW_DEBUG:-}" ] || flags+=(-Zfmt-debug=shallow)

LINK_DIR=$target/link-$triple
mkdir -p "$LINK_DIR"
cat >"$LINK_DIR/discard.ld" <<'LD'
SECTIONS {
  /DISCARD/ : { *(.eh_frame) *(.ARM.exidx*) *(.ARM.extab*) *(.comment) *(.pdr) }
} INSERT AFTER .bss;
LD
# Linked ahead of the libraries that hold these functions, so that what they
# pull in stays out. Nothing unwinds: panics abort and there are no unwind
# tables, and std still names the unwinder for a backtrace, which is empty with
# libunwind too. std names only the calling thread; musl's version can also name
# another one, through printf.
cat >"$LINK_DIR/stubs.c" <<'C'
#include <errno.h>
#include <pthread.h>
#include <sys/prctl.h>
int pthread_setname_np(pthread_t thread, const char *name) {
  if (thread != pthread_self()) return ENOSYS;
  return prctl(PR_SET_NAME, (unsigned long)name, 0UL, 0UL, 0UL) ? errno : 0;
}
typedef int (*trace_fn)(void *, void *);
int _Unwind_Backtrace(trace_fn f, void *a) { (void)f; (void)a; return 5; }
unsigned long _Unwind_GetIP(void *c) { (void)c; return 0; }
unsigned long _Unwind_GetIPInfo(void *c, int *b) { (void)c; *b = 0; return 0; }
unsigned long _Unwind_GetCFA(void *c) { (void)c; return 0; }
unsigned long _Unwind_GetGR(void *c, int r) { (void)c; (void)r; return 0; }
void *_Unwind_FindEnclosingFunction(void *p) { (void)p; return 0; }
#ifdef __arm__
int _Unwind_VRS_Get(void *c, int k, unsigned r, int t, void *v) {
  (void)c; (void)k; (void)r; (void)t; *(unsigned *)v = 0; return 0;
}
int _Unwind_VRS_Set(void *c, int k, unsigned r, int t, void *v) {
  (void)c; (void)k; (void)r; (void)t; (void)v; return 0;
}
int __aeabi_unwind_cpp_pr0(void) { return 9; }
int __aeabi_unwind_cpp_pr1(void) { return 9; }
#endif
C
export CFLAGS="-fno-pic -fno-asynchronous-unwind-tables -fno-unwind-tables"
# shellcheck disable=SC2086
cargo-zigbuild zig cc -- $LINK_TARGET -Oz -ffunction-sections $CFLAGS \
  -c "$LINK_DIR/stubs.c" -o "$LINK_DIR/stubs.o"

linker=$LINK_DIR/linker.sh
printf '#!/bin/sh\nexec "%s" --link "$@"\n' "$(realpath "$0")" >"$linker"
chmod +x "$linker"
variable=CARGO_TARGET_$(tr 'a-z-' 'A-Z_' <<<"$triple")_LINKER
export LINK_DIR LINK_TARGET "$variable=$linker"
export CARGO_TARGET_DIR=$target CARGO_PROFILE_RELEASE_STRIP=none
export RUSTFLAGS="${flags[*]} ${EXTRA:-}"

cd "$src"
# shellcheck disable=SC2086
cargo "+$toolchain" zigbuild --release -p ctx-agent --target "$triple" \
  -Zbuild-std=$build_std -Zbuild-std-features=optimize_for_size ${CARGO_ARGS:-}
built=$target/$triple/release/ctx-agent
cp "$built" "$output.sym"
"$tools/llvm-objcopy" --strip-all --remove-section=.pdr "$built" "$output"
stat -c '%s %n' "$output"
