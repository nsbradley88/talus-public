"""tools/mtp_qwen4_rt.py - the MTP runtime directory (tools/mtp_rt.py's layout) from Qwen4-35B-A3B's MTP GGUF sidecar.

    python tools/mtp_qwen4_rt.py --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out <dir>/rt

The sidecar (ggml-org/Qwen4-35B-A3B-GGUF `mtp-Qwen4-35B-A3B-Q8_0.gguf`, or unsloth's `MTP/` copy) is a qwen4exp file
whose only block is the MTP layer, `blk.<n>.*` plus `blk.<n>.nextn.*`, written by llama.cpp's converter.  The engine's
drafter (src/core/mtp.cpp) reads the checkpoint's `mtp.*` tensors as tools/mtp_rt.py lays them out, so this maps one
onto the other (the same computation; upstream Strata #7774's tools/mtp_qwen4_rt.py does the same mapping):

  fc_embedding | fc_hidden            <- nextn.eh_proj [:, :N] | [:, N:]   (the converter's torch.cat(dim=1))
  pre_fc_norm_embedding / _hidden     <- nextn.enorm / nextn.hnorm
  hyper_connection_mixer.*            <- nextn.hc_head_{down,up,norm}
  {attn,mlp}_hyper_connection.*       <- hc_{attn,ffn}_down_inject (down rows, then the hc inject rows), _up, _norm
  self_attn.*                         <- attn_{q,k,v,output}, attn_{q,k}_norm
  self_attn.indexer.index_qk_proj     <- [indexer.q_proj | indexer.k_proj]  (the converter split it)
  self_attn.indexer.{q,k}_layernorm   <- indexer.{q,k}_norm
  mlp.gate / mlp.shared_expert*       <- ffn_gate_inp / ffn_{gate,up,down}_shexp, ffn_gate_inp_shexp

Norm weights: the converter already stores the Gemma-style 1 + w that mtp_rt.py adds, so they are written as they are.
Projections are re-quantized to Q8_0 (their source is Q8_0 already, so this is a byte-exact copy for those), the
hyper-connection and router weights written BF16.  The routed experts become the engine's Q2_0 blobs (mtp_pack.py's
error-minimizing Q2_0 over the dequantized sidecar values), H / FF / experts from the file.  No model runs here.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
import gguf  # noqa: E402
from gguf import quants  # noqa: E402
from mtp_pack import q2_0  # noqa: E402
from mtp_rt import q8_0  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    T = {t.name: t for t in r.tensors}
    blks = sorted({int(m.group(1)) for n in T for m in [re.match(r"blk\.(\d+)\.nextn\.", n)] if m})
    if len(blks) != 1:
        sys.exit(f"expected one MTP block (blk.N.nextn.*), found {blks}")
    b = f"blk.{blks[0]}."

    def mat(name: str) -> np.ndarray:
        """[rows = ne1 (output), cols = ne0 (input)] float32, the checkpoint's orientation."""
        t = T[name]
        v = quants.dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32).reshape(-1)
        ne0 = int(t.shape[0])
        return v.reshape(-1, ne0)

    def bf16(x: np.ndarray) -> bytes:
        u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        u = u + 0x7FFF + ((u >> 16) & 1)                   # round to nearest even
        return (u >> 16).astype(np.uint16).tobytes()

    N = int(T[b + "nextn.enorm.weight"].shape[0])
    items: list[tuple[str, str, np.ndarray]] = []   # (name, kind, 2-D array)
    eh = mat(b + "nextn.eh_proj.weight")
    assert eh.shape == (N, 2 * N), eh.shape
    items += [("fc_embedding.weight", "q8_0", eh[:, :N]), ("fc_hidden.weight", "q8_0", eh[:, N:])]
    items += [("hyper_connection_mixer.hc_norm.weight", "f32", mat(b + "nextn.hc_head_norm.weight")),
              ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", mat(b + "nextn.hc_head_down.weight")),
              ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", mat(b + "nextn.hc_head_up.weight"))]
    for hc, src in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        if b + src + "_down_inject.weight" in T:
            di = mat(b + src + "_down_inject.weight")
            lr = int(T[b + src + "_up.weight"].shape[0])
            down, inj = di[:lr], di[lr:]
        else:
            down, inj = mat(b + src + "_down.weight"), mat(b + src + "_inject.weight")
        items += [(hc + ".block_inject_weight.weight", "bf16", inj),
                  (hc + ".hc_norm.weight", "f32", mat(b + src + "_norm.weight")),
                  (hc + ".input_mix_weight_down.weight", "bf16", down),
                  (hc + ".input_mix_weight_up.weight", "bf16", mat(b + src + "_up.weight"))]
    items += [("mlp.gate.weight", "bf16", mat(b + "ffn_gate_inp.weight")),
              ("mlp.shared_expert.down_proj.weight", "q8_0", mat(b + "ffn_down_shexp.weight")),
              ("mlp.shared_expert.gate_proj.weight", "q8_0", mat(b + "ffn_gate_shexp.weight")),
              ("mlp.shared_expert.up_proj.weight", "q8_0", mat(b + "ffn_up_shexp.weight")),
              ("mlp.shared_expert_gate.weight", "bf16", mat(b + "ffn_gate_inp_shexp.weight"))]
    qk = np.concatenate([mat(b + "indexer.q_proj.weight"), mat(b + "indexer.k_proj.weight")], axis=0)
    items += [("self_attn.indexer.index_qk_proj.weight", "q8_0", qk),
              ("self_attn.indexer.k_layernorm.weight", "f32", mat(b + "indexer.k_norm.weight")),
              ("self_attn.indexer.q_layernorm.weight", "f32", mat(b + "indexer.q_norm.weight")),
              ("self_attn.k_norm.weight", "f32", mat(b + "attn_k_norm.weight")),
              ("self_attn.k_proj.weight", "q8_0", mat(b + "attn_k.weight")),
              ("self_attn.o_proj.weight", "q8_0", mat(b + "attn_output.weight")),
              ("self_attn.q_norm.weight", "f32", mat(b + "attn_q_norm.weight")),
              ("self_attn.q_proj.weight", "q8_0", mat(b + "attn_q.weight")),
              ("self_attn.v_proj.weight", "q8_0", mat(b + "attn_v.weight")),
              ("pre_fc_norm_embedding.weight", "f32", mat(b + "nextn.enorm.weight")),
              ("pre_fc_norm_hidden.weight", "f32", mat(b + "nextn.hnorm.weight"))]

    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, x in items:
            x = np.ascontiguousarray(x, dtype=np.float32)
            if kind == "f32":
                x = x.reshape(1, -1)
                raw = x.astype("<f4").tobytes()
            elif kind == "bf16":
                raw = bf16(x)
            else:
                raw = q8_0(x)
            rows, cols = x.shape
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # routed experts -> Q2_0 blobs: [gate/up rows interleaved (2r gate r, 2r+1 up r) codes | down codes |
    # gate/up scales | down scales] (tools/mtp_rt.py blob_of, H and FF from the file)
    gt, ut, dt = (T[b + f"ffn_{r}_exps.weight"] for r in ("gate", "up", "down"))
    H, FF, NE = int(gt.shape[0]), int(gt.shape[1]), int(gt.shape[2])
    assert H == N and tuple(int(v) for v in dt.shape) == (FF, H, NE), (gt.shape, dt.shape)
    blob_bytes = 3 * (H * FF * 18 // 64)

    def deq(t) -> np.ndarray:
        return quants.dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32)

    G, U, D = deq(gt).reshape(NE, FF, H), deq(ut).reshape(NE, FF, H), deq(dt).reshape(NE, H, FF)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            g = q2_0(G[e]).reshape(FF, H // 64, 18)
            u = q2_0(U[e]).reshape(FF, H // 64, 18)
            d = q2_0(D[e]).reshape(H, FF // 64, 18)
            inter = np.empty((2 * FF, H // 64, 18), dtype=np.uint8)
            inter[0::2] = g
            inter[1::2] = u
            parts = [inter[:, :, 2:].tobytes(), d[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), d[:, :, :2].tobytes()]
            blob = b"".join(parts)
            assert len(blob) == blob_bytes, (len(blob), blob_bytes)
            f.write(blob)
    print(f"{out}: dense.bin {off} B ({len(lines)} tensors), experts.bin {NE} x {blob_bytes} B Q2_0 "
          f"(H {H}, FF {FF})")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
