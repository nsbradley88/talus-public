"""tools/mtp_rt_gguf.py - the MTP draft layer's runtime files (the format tools/mtp_rt.py writes for Flash-Next) from a
model GGUF that carries its MTP block inside (Qwen4-35B-A3B: blk.<n_layer>, `nextn_predict_layers` = 1).

    python tools/mtp_rt_gguf.py --gguf <model>-00001-of-0000N.gguf --out <dir>/mtp-rt

The drafter only proposes tokens; the verify window decides every emitted token (bitwise greedy), so the drafter's
weights change acceptance, never output.  Here they are requantized from the GGUF's (Q5_K) values:
  experts.bin  routed experts -> Q2_0 in the engine's blob layout (mtp_pack.q2_0, error-searched scales)
  dense.bin    large projections -> Q8_0, hyper-connection / router weights -> BF16 (round to nearest even), norms F32
               as stored (the llama.cpp converter already folded the (1 + w) that mtp_rt.py adds to HF weights)
Name map (GGUF blk.L -> Flash-Next runtime name):
  nextn.eh_proj [2N -> N] columns 0..N-1 / N..2N-1   -> fc_embedding / fc_hidden   (llama.cpp: concat(e_norm, h_norm))
  nextn.enorm / nextn.hnorm                           -> pre_fc_norm_embedding / pre_fc_norm_hidden
  nextn.hc_head_{norm,down,up}                        -> hyper_connection_mixer.{hc_norm,input_mix_weight_down,_up}
  hc_{attn,ffn}_{norm,down,up,inject}                 -> {attn,mlp}_hyper_connection.{hc_norm,input_mix_weight_down,
                                                         input_mix_weight_up,block_inject_weight}
  attn_{q,k,v,output} / attn_{q,k}_norm               -> self_attn.{q,k,v,o}_proj / self_attn.{q,k}_norm
  indexer.{q,k}_proj (rows q then k) / {q,k}_norm     -> self_attn.indexer.index_qk_proj / {q,k}_layernorm
  ffn_gate_inp / ffn_gate_inp_shexp / ffn_*_shexp     -> mlp.gate / mlp.shared_expert_gate / mlp.shared_expert.*
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_reader as G  # noqa: E402  (presents the fused hc_*_down_inject under split names)
from mtp_pack import q2_0  # noqa: E402
from mtp_rt import q8_0  # noqa: E402
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
from gguf import quants, GGMLQuantizationType  # noqa: E402


class Shards:
    def __init__(self, first: Path):
        import re
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
        paths = [first] if not m else [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, int(m.group(2))))
                                       for i in range(1, int(m.group(2)) + 1)]
        self.where = {}
        self.meta = {}
        for p in paths:
            g = G.GGUFFile(p)
            self.meta.update(g.metadata)
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for t in g.tensors:
                self.where[t.name] = (g, t, mm)

    def f32(self, name: str) -> np.ndarray:
        """The tensor's values, numpy shape = reversed GGUF shape ([ne1, ne0] for a matrix: rows = outputs)."""
        g, t, mm = self.where[name]
        n = t.expected_bytes()
        raw = np.asarray(mm[g.data_start + t.offset: g.data_start + t.offset + n])
        shape = tuple(reversed(t.shape))
        if t.type_name == "F32":
            return raw.view(np.float32).reshape(shape)
        if t.type_name == "F16":
            return raw.view(np.float16).astype(np.float32).reshape(shape)
        if t.type_name == "BF16":
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        qt = GGMLQuantizationType[t.type_name]
        rows = raw.reshape(int(np.prod(shape[:-1])), -1)
        return quants.dequantize(rows, qt).astype(np.float32).reshape(shape)


def bf16(x: np.ndarray) -> bytes:
    u = x.astype(np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r.tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = Shards(Path(a.gguf))
    arch = m.meta["general.architecture"]
    n_mtp = int(m.meta.get(f"{arch}.nextn_predict_layers", 0))
    L = int(m.meta[f"{arch}.block_count"]) - n_mtp
    if n_mtp != 1:
        sys.exit(f"{a.gguf}: nextn_predict_layers = {n_mtp}; this tool reads one in-file MTP block")
    H = int(m.meta[f"{arch}.embedding_length"])
    p = f"blk.{L}."

    # ---- experts: per expert one blob [gate/up rows interleaved | down rows] (codes plane, then scales plane)
    gate, up, down = (m.f32(p + f"ffn_{r}_exps.weight") for r in ("gate", "up", "down"))
    NE, FF, _ = gate.shape   # (experts, ff, H)
    assert down.shape == (NE, H, FF), down.shape
    blob = 3 * (H * FF * 18 // 64)
    with open(out / "experts.bin", "wb") as f:
        for e in range(NE):
            gu = q2_0(np.concatenate([gate[e], up[e]], axis=0)).reshape(2 * FF, H // 64, 18)
            dn = q2_0(down[e]).reshape(H, FF // 64, 18)
            inter = np.empty_like(gu)
            inter[0::2] = gu[:FF]
            inter[1::2] = gu[FF:]
            b = b"".join([inter[:, :, 2:].tobytes(), dn[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dn[:, :, :2].tobytes()])
            assert len(b) == blob, (len(b), blob)
            f.write(b)
    del gate, up, down

    eh = m.f32(p + "nextn.eh_proj.weight")          # (H, 2H)
    assert eh.shape == (H, 2 * H), eh.shape
    idx = np.concatenate([m.f32(p + "indexer.q_proj.weight"), m.f32(p + "indexer.k_proj.weight")], axis=0)
    dense = [   # (runtime name, kind, values)
        ("fc_embedding.weight", "q8_0", eh[:, :H]),
        ("fc_hidden.weight", "q8_0", eh[:, H:]),
        ("hyper_connection_mixer.hc_norm.weight", "f32", m.f32(p + "nextn.hc_head_norm.weight")),
        ("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", m.f32(p + "nextn.hc_head_down.weight")),
        ("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", m.f32(p + "nextn.hc_head_up.weight")),
    ]
    for hf, gg in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        dense += [
            (f"{hf}.block_inject_weight.weight", "bf16", m.f32(p + f"{gg}_inject.weight")),
            (f"{hf}.hc_norm.weight", "f32", m.f32(p + f"{gg}_norm.weight")),
            (f"{hf}.input_mix_weight_down.weight", "bf16", m.f32(p + f"{gg}_down.weight")),
            (f"{hf}.input_mix_weight_up.weight", "bf16", m.f32(p + f"{gg}_up.weight")),
        ]
    dense += [
        ("mlp.gate.weight", "bf16", m.f32(p + "ffn_gate_inp.weight")),
        ("mlp.shared_expert.down_proj.weight", "q8_0", m.f32(p + "ffn_down_shexp.weight")),
        ("mlp.shared_expert.gate_proj.weight", "q8_0", m.f32(p + "ffn_gate_shexp.weight")),
        ("mlp.shared_expert.up_proj.weight", "q8_0", m.f32(p + "ffn_up_shexp.weight")),
        ("mlp.shared_expert_gate.weight", "bf16", m.f32(p + "ffn_gate_inp_shexp.weight").reshape(1, -1)),
        ("self_attn.indexer.index_qk_proj.weight", "q8_0", idx),
        ("self_attn.indexer.k_layernorm.weight", "f32", m.f32(p + "indexer.k_norm.weight")),
        ("self_attn.indexer.q_layernorm.weight", "f32", m.f32(p + "indexer.q_norm.weight")),
        ("self_attn.k_norm.weight", "f32", m.f32(p + "attn_k_norm.weight")),
        ("self_attn.k_proj.weight", "q8_0", m.f32(p + "attn_k.weight")),
        ("self_attn.o_proj.weight", "q8_0", m.f32(p + "attn_output.weight")),
        ("self_attn.q_norm.weight", "f32", m.f32(p + "attn_q_norm.weight")),
        ("self_attn.q_proj.weight", "q8_0", m.f32(p + "attn_q.weight")),
        ("self_attn.v_proj.weight", "q8_0", m.f32(p + "attn_v.weight")),
        ("pre_fc_norm_embedding.weight", "f32", m.f32(p + "nextn.enorm.weight")),
        ("pre_fc_norm_hidden.weight", "f32", m.f32(p + "nextn.hnorm.weight")),
    ]
    lines, off = [], 0
    with open(out / "dense.bin", "wb") as f:
        for name, kind, x in dense:
            x = np.asarray(x, dtype=np.float32)
            if kind == "f32":
                x = x.reshape(1, -1)
            x = x.reshape(-1, x.shape[-1])
            rows, cols = x.shape
            raw = x.tobytes() if kind == "f32" else bf16(x) if kind == "bf16" else q8_0(x)
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {NE} x {blob} B, dense.bin {off} B, {len(lines)} tensors -> {out}")
    for ln in lines:
        print("  " + ln)
    return 0


if __name__ == "__main__":
    sys.exit(main())
