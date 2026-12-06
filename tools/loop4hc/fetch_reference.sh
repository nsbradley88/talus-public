#!/bin/bash
# Fetch the Loop4-HC reference math (loop4hc/modules.py) at the pinned revision: fetch_reference.sh DIR
set -euo pipefail
REV=4799cbc439b405d1bed9a0762da4fbe05c8da6c2   # 0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B
mkdir -p "$1"
curl -fsSL "https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B/resolve/$REV/loop4hc/modules.py" -o "$1/modules.py"
echo "$1/modules.py (revision $REV)"
