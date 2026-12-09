#!/usr/bin/env bash
# rust/ci.sh : the repo's CI gate.
#   CPU stages (always): pinned-toolchain check, cargo fmt --check, clippy -D warnings, cargo test, cargo deny,
#   src/core/spec_prob_test.cpp (exact speculative sampling law and its negative controls, C++17, CPU),
#   install.sh's NO_COLOR / no-terminal output (tests/install/no-color.sh), its build-failure output, job count and
#   stale build directory handling (tests/install/build-error.sh).
#   Kernel stage (opt-in): TALUS_CI_KERNELS=1 builds libtalus_kernels with ../build.sh (needs a ROCm SDK:
#   ROCM_SDK=<sdk root>, BUILD=<dir> default ../build-ci, TARGETS default talus_kernels, CMAKE_EXTRA passed through).
#   build.sh itself fails if any built target is older than its sources (the stale-build guard), and rebuilds sources
#   whose content changed since the last build even when an object looks newer (tests/install/src-manifest.sh).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Tests make Unix sockets under TMPDIR (SWE bridge: $TMPDIR/tb-bridge-<pid>/model.sock), and a socket path must fit
# sun_path (107 bytes). target/tmp under a deep checkout did not, so a long TMPDIR is replaced by a
# private directory under /tmp, removed on exit.
S="${TMPDIR:-$SCRIPT_DIR/target/tmp}"
if [ "${#S}" -gt 60 ]; then
  echo "ci.sh: TMPDIR $S is too long for Unix socket paths; using a private dir under /tmp"
  S=$(mktemp -d /tmp/talus-ci.XXXXXX)
  trap 'rm -rf "$S"' EXIT
fi
mkdir -p "$S"
export TMPDIR="$S" TMP="$S" TEMP="$S"
export PATH="$HOME/.cargo/bin:$PATH"

# Needs: rustup (the pinned toolchain installs itself), cargo-deny (below), util-linux `script` (installer colour test),
# a C++17 compiler, git, and for two test groups: strace (the SWE audit tests; TALUS_SKIP_STRACE_TESTS=1 skips them on
# purpose) and python3 with jinja2 (the Python/Rust server parity test; TALUS_SKIP_PY_PARITY=1 skips it on purpose).
# Debian/Ubuntu: apt-get install build-essential git util-linux strace python3 python3-jinja2
# cargo-deny (license gate) is a separate install; say how instead of failing on "no such command"
DENY_VERSION=0.20.2
if ! cargo deny --version >/dev/null 2>&1; then
  echo "ci.sh: cargo-deny is not installed; install it with: cargo install cargo-deny --version $DENY_VERSION --locked" >&2
  exit 1
fi

# Pinned toolchain: every cargo call below runs from rust/, so rustup selects rust-toolchain.toml's channel.
# Fail loudly if something (RUSTUP_TOOLCHAIN, a rustup override, a missing rustup) picked another compiler.
PIN=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' rust-toolchain.toml)
[ -n "$PIN" ] || { echo "ci.sh: no channel in rust-toolchain.toml" >&2; exit 1; }
HAVE=$(rustc -V | awk '{print $2}')
[ "$HAVE" = "$PIN" ] || { echo "ci.sh: rustc $HAVE, but rust-toolchain.toml pins $PIN" >&2; exit 1; }
cargo clippy -V >/dev/null
echo "ci.sh: toolchain $HAVE (pinned $PIN)"

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check licenses
# Exact speculative sampling law (src/core/spec_prob_test.cpp, CPU only, ~5 s): chi-square on every drafter case,
# including the --mtp-q4 head, plus negative controls that must fail. Exit status non-zero on any failed case.
CXX_BIN="${CXX:-c++}"
command -v "$CXX_BIN" >/dev/null || { echo "ci.sh: no C++ compiler ($CXX_BIN) for spec_prob_test; set CXX" >&2; exit 1; }
SPEC_PROB_TEST="$SCRIPT_DIR/../src/core/spec_prob_test.cpp"
if [ -f "$SPEC_PROB_TEST" ]; then
  "$CXX_BIN" -O2 -std=c++17 -I"$SCRIPT_DIR/../include" "$SPEC_PROB_TEST" -o "$TMPDIR/spec_prob_test"
  "$TMPDIR/spec_prob_test" > "$TMPDIR/spec_prob_test.out" || { cat "$TMPDIR/spec_prob_test.out"; exit 1; }
  tail -1 "$TMPDIR/spec_prob_test.out"
else
  echo "ci.sh: SKIP spec_prob_test: src/core/spec_prob_test.cpp is not in this tree"
fi
"$SCRIPT_DIR/../tests/install/no-color.sh"
"$SCRIPT_DIR/../tests/install/build-error.sh"
"$SCRIPT_DIR/../tests/install/src-manifest.sh"

if [ "${TALUS_CI_KERNELS:-0}" = 1 ]; then
  echo "ci.sh: kernel build check (build.sh, stale-build guard)"
  BUILD="${BUILD:-$SCRIPT_DIR/../build-ci}" TARGETS="${TARGETS:-talus_kernels}" "$SCRIPT_DIR/../build.sh"
  # GDN prompt-scan kernels: no spills, the production grid resident in one pass on gfx1151 (exit 77 = cannot check here)
  rc=0; ROCM_SDK="${ROCM_SDK:-}" python3 "$SCRIPT_DIR/../tools/check_gdn_occupancy.py" \
    "${BUILD:-$SCRIPT_DIR/../build-ci}/libtalus_kernels.so" || rc=$?
  [ "$rc" = 0 ] || [ "$rc" = 77 ] || exit "$rc"
fi
echo "ci.sh: OK"
