"""tools/mtp_native_experts.py - the MTP drafter's routed experts in the GGUF's OWN format (no requantization), for
the opt-in native drafter expert path (STRATA_MTP_EXPERTS=native, src/core/mtp.cpp).

    python tools/mtp_native_experts.py --gguf <model>-00001-of-0000N.gguf --out <dir>/mtp-rt

Writes <out>/experts.native.bin: per expert one blob [gate rows | up rows | down rows] of raw GGUF blocks (the
NativeExpertLayout of include/strata/kernels/iq_kernels.hpp, what native_expert_grouped reads), and
<out>/experts.native.txt: "gu_type d_type n_embd n_ff n_expert blob_bytes" (ggml type ids).  The shipped Q2_0
experts.bin is left as it is.  Qwen4-35B-A3B blk.40: Q5_K gate/up/down, 2048 x 512, 256 experts -> 2,162,688 B each.
The drafter only proposes tokens; the verify window decides every emitted token (exact), so this changes acceptance only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtp_rt_gguf import Shards  # noqa: E402


def raw(m: Shards, name: str):
    g, t, mm = m.where[name]
    n = t.expected_bytes()
    return np.asarray(mm[g.data_start + t.offset: g.data_start + t.offset + n]), t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = Shards(Path(a.gguf))
    arch = m.meta["general.architecture"]
    n_mtp = int(m.meta.get(f"{arch}.nextn_predict_layers", 0))
    if n_mtp != 1:
        sys.exit(f"{a.gguf}: nextn_predict_layers = {n_mtp}; this tool reads one in-file MTP block")
    L = int(m.meta[f"{arch}.block_count"]) - n_mtp
    p = f"blk.{L}."
    (rg, tg), (ru, tu), (rd, td) = (raw(m, p + f"ffn_{r}_exps.weight") for r in ("gate", "up", "down"))
    if tg.type_id != tu.type_id:
        sys.exit(f"gate {tg.type_name} and up {tu.type_name} differ; the native layout needs one gate/up type")
    # shapes are GGUF order [ne0 = in, ne1 = rows, ne2 = experts]
    H, FF, NE = int(tg.shape[0]), int(tg.shape[1]), int(tg.shape[2])
    assert tuple(td.shape) == (FF, H, NE), td.shape
    ge, ue, de = rg.size // NE, ru.size // NE, rd.size // NE
    assert ge * NE == rg.size and ue == ge and de * NE == rd.size
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    blob = 2 * ge + de
    with open(out / "experts.native.bin", "wb") as f:
        for e in range(NE):
            f.write(rg[e * ge:(e + 1) * ge].tobytes())
            f.write(ru[e * ue:(e + 1) * ue].tobytes())
            f.write(rd[e * de:(e + 1) * de].tobytes())
    (out / "experts.native.txt").write_text(f"{tg.type_id} {td.type_id} {H} {FF} {NE} {blob}\n")
    print(f"experts.native.bin: {NE} x {blob} B ({tg.type_name} gate/up, {td.type_name} down, {H} x {FF})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
