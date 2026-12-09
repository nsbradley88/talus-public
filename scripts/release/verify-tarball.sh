#!/bin/bash
# verify-tarball.sh TARBALL [--rocm-sdk DIR] [--keep]
#   Unpacks a release tarball into a fresh temp prefix and checks it WITHOUT touching a GPU:
#   - the .sha256 next to the tarball (if present) and the SHA256SUMS inside it
#   - every program runs --help (talus-tui: --once against a closed port, must fail cleanly, not crash)
#   - ELF dependencies: only the expected system libraries + the ROCm sonames of the manifest (readelf NEEDED)
#   - no build-machine paths (/home/, /root/) in the binaries
#   - with --rocm-sdk: links PREFIX/rocm-sdk -> DIR and requires `ldd -r` to resolve every library and symbol of
#     libtalus_kernels.so from that SDK (ldd only maps the libraries; no constructors run, no GPU access)
#   Exit 0 = all checks passed.
set -uo pipefail
TB=${1:?usage: verify-tarball.sh TARBALL [--rocm-sdk DIR] [--keep]}; shift
SDK="" KEEP=0
while [ $# -gt 0 ]; do case $1 in --rocm-sdk) SDK=$2; shift 2;; --keep) KEEP=1; shift;; *) echo "unknown $1"; exit 2;; esac; done
FAIL=0; ok() { echo "  ok    $*"; }; bad() { echo "  FAIL  $*"; FAIL=1; }
T=$(mktemp -d "${TMPDIR:-/tmp}/talus-verify.XXXXXX"); [ $KEEP = 1 ] || { trap 'rm -rf "$T"' EXIT; trap 'exit 130' INT TERM; }   # 2.0: also on Ctrl-C / kill (tmpfs /tmp)
echo "verify: $TB -> $T"
if [ -f "$TB.sha256" ]; then
  [ "$(sha256sum "$TB" | cut -d' ' -f1)" = "$(cut -d' ' -f1 "$TB.sha256")" ] && ok "tarball sha256" || bad "tarball sha256 mismatch"
fi
tar -xzf "$TB" -C "$T" || { bad "untar"; exit 1; }
P=$(ls -d "$T"/talus-*/ | head -1); P=${P%/}; echo "  prefix $P"
(cd "$P" && sha256sum --quiet -c SHA256SUMS) && ok "SHA256SUMS ($(wc -l < "$P/SHA256SUMS") files)" || bad "SHA256SUMS"
for f in MANIFEST.json LICENSE THIRD_PARTY_NOTICES.md bin/libtalus_kernels.so bin/talus-cli bin/talus-server bin/talus-tui; do
  [ -e "$P/$f" ] || bad "missing $f"; done
# 2.0 (12-06, export hygiene): no editor / backup / scratch files ship (*.bak*, *.orig, *.orig.*, backups-*)
junk=$(cd "$P" && find . \( -name '*.bak*' -o -name '*.orig' -o -name '*.orig.*' -o -path '*/backups-*' \) -printf '%P\n' | head -20)
[ -z "$junk" ] && ok "no backup / scratch files" || bad "backup / scratch files in the tarball: $(echo $junk)"
# hipBLASLt prefill tuning tables next to the kernel library (talus#50): without them the prompt runs untuned
nt=$(ls "$P"/bin/hip/*-hipblaslt-*.txt 2>/dev/null | wc -l)
[ -f "$P/bin/hip/gfx1151-hipblaslt-100500.txt" ] && ok "bin/hip: $nt hipBLASLt tuning tables (gfx1151 100500 present)" \
  || bad "missing bin/hip/gfx1151-hipblaslt-100500.txt (hipBLASLt tuning table)"
# 2.0: the Qwen4-35B-A3B geometry pair (bin/qwen4/: its own talus-cli + kernel library + tables), when the tarball has one
Q4=""; [ -d "$P/bin/qwen4" ] && Q4="$P/bin/qwen4"
if [ -n "$Q4" ]; then
  for f in talus-cli libtalus_kernels.so hip/gfx1151-hipblaslt-100500.txt; do [ -e "$Q4/$f" ] || bad "missing bin/qwen4/$f"; done
  cmp -s "$P/bin/libtalus_kernels.so" "$Q4/libtalus_kernels.so" && bad "bin/qwen4/libtalus_kernels.so is the default build (same bytes)" \
    || ok "bin/qwen4: second geometry kernel library ($(stat -c%s "$Q4/libtalus_kernels.so") B)"
  v=$(env -u LD_LIBRARY_PATH "$Q4/talus-cli" --version 2>&1); echo "$v" | grep -q 'qwen4_35b' && ok "bin/qwen4/talus-cli --version: $(echo "$v" | head -1 | cut -c1-70)" \
    || bad "bin/qwen4/talus-cli --version does not name geometry qwen4_35b: $(echo "$v" | head -1)"
  v=$(env -u LD_LIBRARY_PATH "$P/bin/talus-cli" --version 2>&1); echo "$v" | grep -q 'qwen4_35b' && bad "bin/talus-cli is the qwen4_35b build" || ok "bin/talus-cli is not the qwen4_35b build"
  # Qwen4's pack exporter must type the reasoning / tool-call markers USER_DEFINED (talus-setup prepares the pack with
  # the tools shipped here; an exporter without the fix makes every reply's content empty)
  if grep -q '^STRUCTURAL_TOKENS = .*"<think>".*"<tool_call>"' "$P/tools/strata_tokenizer.py" 2>/dev/null; then
    ok "tools/strata_tokenizer.py exports the Qwen4 reasoning / tool-call markers (STRUCTURAL_TOKENS)"
  else bad "tools/strata_tokenizer.py lacks STRUCTURAL_TOKENS: Qwen4 packs would type <think> / <tool_call> CONTROL"; fi
fi
# Flash-Next's data files and preparation tools (scripts/release/side-files.txt)
SF=$(dirname "$0")/side-files.txt; miss=""
[ -f "$SF" ] || bad "side-files.txt not next to verify-tarball.sh ($SF): the side-file check cannot run"   # 2.0: fail closed
for f in $(grep -v '^[[:space:]]*#' "$SF" | grep .); do [ -f "$P/$f" ] || miss="$miss $f"; done
[ -z "$miss" ] && ok "side files: $(grep -v '^[[:space:]]*#' "$SF" | grep -c .) (data/, tools/)" || bad "missing side files:$miss"
# 2.0 (R17): everything the shipped talus-setup's run configs and preparation read, for every model (bin/, data/,
# tools/), listed by the shipped binary itself, must be in the tarball; then every local import of a shipped tool must
# be a shipped tool. A side file missing from side-files.txt fails here, not at a user's `talus setup`.
if [ -x "$P/bin/talus-setup" ]; then
  refs=$(env -u LD_LIBRARY_PATH HOME="$T/refs-home" "$P/bin/talus-setup" release-refs "$P" 2>"$T/refs.err" | sed -n 's/^REF //p'); rc=$?
  if [ -z "$refs" ]; then bad "talus-setup release-refs listed nothing (rc=$rc): $(tail -2 "$T/refs.err")"
  else
    miss=""; for f in $refs; do [ -e "$P/$f" ] || miss="$miss $f"; done
    [ -z "$miss" ] && ok "setup references: $(echo "$refs" | wc -l) paths (bin/, data/, tools/), all present" || bad "setup references missing from the tarball:$miss"
  fi
  imiss=$(python3 -I - "$P/tools" <<'PY2'
import ast, os, sys, sysconfig
d = sys.argv[1]; have = {f[:-3] for f in os.listdir(d) if f.endswith(".py")}
# setup's private Python environment (prepare.rs python_env: numpy, regex, pyyaml, tqdm, requests) + gguf-py
std = set(sys.stdlib_module_names) | {"numpy", "regex", "yaml", "tqdm", "requests", "gguf"}
out = []
for f in sorted(os.listdir(d)):
    if not f.endswith(".py"): continue
    for n in ast.walk(ast.parse(open(os.path.join(d, f)).read())):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else ([n.module] if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 else [])
        for m in mods:
            top = m.split(".")[0]
            if top not in have and top not in std and top != "__future__": out.append(f"{f}:{m}")
print(" ".join(sorted(set(out))))
PY2
)
  [ -z "$imiss" ] && ok "tools/: every local import is a shipped tool" || bad "tools/ import modules the tarball lacks: $imiss"
fi

# programs run (no model, no GPU: --help paths do not load HIP)
for b in talus-cli talus-server talus-setup ${Q4:+qwen4/talus-cli}; do
  [ -x "$P/bin/$b" ] || continue
  out=$(env -u LD_LIBRARY_PATH "$P/bin/$b" --help 2>&1); rc=$?
  [ $rc = 0 ] && [ -n "$out" ] && ok "$b --help ($(echo "$out" | head -1 | cut -c1-60))" || bad "$b --help rc=$rc: $(echo "$out" | head -2)"
done
out=$(env -u LD_LIBRARY_PATH "$P/bin/talus-tui" --help 2>&1); rc=$?
[ $rc = 0 ] && ok "talus-tui --help" || bad "talus-tui --help rc=$rc"
out=$(timeout 20 env -u LD_LIBRARY_PATH "$P/bin/talus-tui" --once --server http://127.0.0.1:9 2>&1); rc=$?
if [ $rc -ge 1 ] && [ $rc -le 100 ] && ! echo "$out" | grep -q "panicked"; then ok "talus-tui --once (no server): rc=$rc, '$(echo "$out" | head -1 | cut -c1-70)'"
else bad "talus-tui --once rc=$rc: $out"; fi

# dependencies
SYS="libc.so.6 libm.so.6 libgcc_s.so.1 ld-linux-x86-64.so.2 libstdc++.so.6 libdl.so.2 libpthread.so.0 librt.so.1"
ROCM=$(python3 -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))['runtime']['rocm_sonames']))" "$P/MANIFEST.json")
for f in "$P"/bin/* ${Q4:+"$Q4"/*}; do
  [ -f "$f" ] || continue
  n=$(readelf -d "$f" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | tr '\n' ' ')
  for l in $n; do
    case " $SYS " in *" $l "*) continue;; esac
    if [ "$(basename "$f")" = libtalus_kernels.so ] && [[ " $ROCM " == *" $l "* ]]; then continue; fi
    bad "$(basename "$f") needs unexpected $l"
  done
  ok "$(basename "$f") NEEDED: $n| $(readelf -d "$f" | sed -n 's/.*(\(RUNPATH\|RPATH\)).*\[\(.*\)\]/\1 \2/p')"
  # 2.0 (12-03): `strings | grep -q` under pipefail failed open (strings got SIGPIPE when grep -q exited on the first match,
  # so the if saw 141), which let a private build path through on v0.1.9-rc1. Capture the matches instead. Paths inside the
  # SWE-bench task container (talus-bench-core swe: the agent's own home directory and conda install) are not
  # build-machine paths.
  hp=$(strings -a "$f" | grep -oE '/home/[a-z][A-Za-z0-9._/-]*|/root/[A-Za-z0-9._/-]*' | grep -vE '^/home/(mini)(/|$)|^/root/\.bashrc$|^/root/miniconda3(/|$)' | sort -u)
  if [ -n "$hp" ]; then bad "$(basename "$f") contains build-machine paths: $(echo "$hp" | head -3 | tr '\n' ' ')"; fi
done
g=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['runtime']['glibc_min'])" "$P/MANIFEST.json")
have=$(ldd --version | head -1 | grep -oE '[0-9]+\.[0-9]+$')
python3 -c "import sys; a,b=[tuple(map(int,x.split('.'))) for x in sys.argv[1:]]; sys.exit(0 if b>=a else 1)" "$g" "$have" \
  && ok "glibc $have >= required $g" || bad "glibc $have < required $g"

# ldd: system-only without ROCm; everything resolved (and from the SDK) with it
for k in "$P/bin/libtalus_kernels.so" ${Q4:+"$Q4/libtalus_kernels.so"}; do
  nf=$(env -u LD_LIBRARY_PATH ldd "$k" | grep "not found" | awk '{print $1}' | tr '\n' ' ')
  for l in $nf; do [[ " $ROCM " == *" $l "* ]] || bad "without ROCm: $l not found (not a ROCm library)"; done
  ok "${k#$P/} without ROCm, unresolved = ROCm sonames only: ${nf:-none}"
done
for b in talus-cli talus-server talus-tui ${Q4:+qwen4/talus-cli}; do
  nf=$(env -u LD_LIBRARY_PATH ldd "$P/bin/$b" | grep -c "not found"); [ "$nf" = 0 ] && ok "ldd $b: all resolved" || bad "ldd $b: $nf not found"
done
if [ -n "$SDK" ]; then
  ln -sfn "$(cd "$SDK" && pwd -P)" "$P/rocm-sdk"
  for k in "$P/bin/libtalus_kernels.so" ${Q4:+"$Q4/libtalus_kernels.so"}; do
  out=$(env -u LD_LIBRARY_PATH ldd -r "$k" 2>&1)
  echo "$out" | grep -q "not found\|undefined symbol" && bad "${k#$P/}: ldd -r with rocm-sdk: $(echo "$out" | grep 'not found\|undefined' | head -3)" \
    || ok "${k#$P/}: ldd -r with PREFIX/rocm-sdk -> $SDK: all libraries and symbols resolved"
  for l in $ROCM; do
    w=$(echo "$out" | awk -v l=$l '$1==l {print $3}')
    [[ "$w" == "$P/rocm-sdk/"* || "$w" == "$P/bin/../rocm-sdk/"* || "$w" == "$P/bin/qwen4/../../rocm-sdk/"* ]] && ok "$l -> $w" || bad "$l resolved to '$w', not via PREFIX/rocm-sdk"
  done
  done
fi
[ $FAIL = 0 ] && echo "verify: PASS" || echo "verify: FAIL"
exit $FAIL
