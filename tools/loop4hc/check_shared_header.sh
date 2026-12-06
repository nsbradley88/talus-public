#!/bin/bash
# The Loop4-HC bridge kernels are one file shared by our Talus and Strata forks: check that two copies are identical.
#   check_shared_header.sh <talus checkout> <strata checkout>
set -euo pipefail
a=$1/src/kernels/cuda/loop4hc_bridge.cuh; b=$2/engine/src/q4lite/loop4hc_bridge.cuh
if cmp -s "$a" "$b"; then echo "identical: $(sha256sum "$a" | cut -c1-16)"; else echo "DIFFER: $a $b"; diff "$a" "$b" | head; exit 1; fi
