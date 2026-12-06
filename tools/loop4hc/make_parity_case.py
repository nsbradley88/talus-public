#!/usr/bin/env python3
"""Loop4-HC v3.0 bridge parity: a random Loop4-HC sidecar, random inputs, and the reference outputs computed with the
adapter's own reference math (loop4hc/modules.py: DepthAttnResWorkspaceEntry, DepthAttnResCrossPassMixer).

    make_parity_case.py --modules loop4hc/modules.py --out DIR [--seed 0] [--rows 3,80]

`--modules`: modules.py from 0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B at revision 4799cbc439b405d1bed9a0762da4fbe05c8da6c2
(fetch_reference.sh gets it).  Writes, in DIR:
  l4_random.safetensors + l4_random.json   the sidecar (FP32, the real one's names, shapes and json keys)
  *.bin                                    FP32 row-major inputs and reference outputs, [n, 4 * 2048]
  cases.txt                                one line per case:  T kind pass layer n base.bin ref.bin prev0.bin ...
                                           (kind: entry | mixer; prev: the K - 1 = pass earlier states)
  l4_bad_{missing,extra,shape}.safetensors the same sidecar with one tensor missing / unexpected / of the wrong shape;
  loader_cases.txt                         one line each: file  the tensor the loader must name when it refuses it
Every parameter is random (gates, embeddings and slot biases too, which the real init zeroes), so every term of
both bridges shows in the output.  The engine's test (parity_test.cu in each fork) loads the sidecar, runs each
case through the engine's bridge code and compares.  Needs torch + safetensors (CPU).  This file is shared by the
Talus and Strata forks (tools/loop4hc/ in Talus, tools/loop4hc/ in Strata); keep the copies identical.
"""
import argparse
import importlib.util
import json
import os

import torch
from safetensors.torch import save_file

HC, D, Q, RANK, MAX_EXTRA = 4, 2048, 64, 128, 3
CORE = (12, 28)
MIXERS = (15, 19, 23, 27)
PASSES = (3, 4)   # T values: T=3 covers K = 2, 3; T=4 adds K = 4 (and the slot fold at another T)


def load_modules(path):
    spec = importlib.util.spec_from_file_location("loop4hc_modules", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def randomize(m, g):
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name in ("q_proj", "k_proj", "entry_a", "entry_b", "mix_a", "mix_b"):
                continue   # the module's own random init (scaled)
            if name.endswith("logit_bias"):
                p.copy_(-1.1 + 0.3 * torch.randn(p.shape, generator=g))
            elif name == "slot_bias":
                p.copy_(torch.randn(p.shape, generator=g))
            elif "norm" in name:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
            elif name.startswith("q_pass_emb") or name.startswith("q_rem_emb"):
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
            else:   # the gates: base / pass / rem
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
        for name in ("q_proj", "k_proj"):   # sharper attention than the init, so the softmax weights differ
            getattr(m, name).mul_(4.0)


def states(n, g):
    """A row-scaled random 4-stream state [n, HC * D] (each (row, stream) its own RMS)."""
    x = torch.randn(n, HC, D, generator=g)
    return (x * torch.exp(0.5 * torch.randn(n, HC, 1, generator=g))).reshape(n, HC * D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", default="3,80", help="row counts (80 >= 64 takes an engine's BLAS path where it has one)")
    a = ap.parse_args()
    M = load_modules(a.modules)
    os.makedirs(a.out, exist_ok=True)
    g = torch.Generator().manual_seed(a.seed)
    torch.manual_seed(a.seed)

    entry = M.DepthAttnResWorkspaceEntry(HC, D, rank=RANK, query_dim=Q, max_extra_passes=MAX_EXTRA)
    randomize(entry, g)
    mixers = {}
    for l in MIXERS:
        mixers[l] = M.DepthAttnResCrossPassMixer(HC, D, rank=RANK, query_dim=Q, max_extra_passes=MAX_EXTRA)
        randomize(mixers[l], g)
    tensors = {f"workspace_entry.{k}": v.detach().contiguous().clone() for k, v in entry.state_dict().items()}
    for l, m in mixers.items():
        tensors.update({f"cross_pass_mixers.{l}.{k}": v.detach().contiguous().clone() for k, v in m.state_dict().items()})
    assert len(tensors) == 76, len(tensors)
    save_file(tensors, os.path.join(a.out, "l4_random.safetensors"))
    side = {"version": "loop4-hc-v3.0-zero-lora", "base_model_id": "Qwen/Qwen4-35B-A3B", "num_hidden_layers": 40,
            "hidden_size": D, "hc_count": HC, "num_experts": 256, "core_start": CORE[0], "core_end": CORE[1],
            "coda_lora_layers": 8, "mixer_layers": list(MIXERS), "entry_rank": RANK, "mixer_rank": RANK,
            "query_dim": Q, "max_trained_passes": MAX_EXTRA + 1, "anchor_logit_init": -1.1, "lora_rank": 0,
            "lora_alpha": 32.0, "coda_lora_rank": 0, "router_lora_rank": 0, "router_lora_alpha": 16.0,
            "per_pass_conditioning": True, "rms_eps": 1e-06}
    with open(os.path.join(a.out, "l4_random.json"), "w") as f:
        json.dump(side, f, indent=2)
    # the loader's refusals: one tensor missing, one unexpected, one of the wrong shape (each must be refused BY NAME)
    bad = {"missing": ("workspace_entry.q_rem_emb", None),
           "extra": ("cross_pass_mixers.19.unexpected_bias", torch.zeros(4)),
           "shape": ("cross_pass_mixers.23.k_proj", torch.zeros(4, 2048, 32))}
    with open(os.path.join(a.out, "loader_cases.txt"), "w") as f:
        for kind, (name, t) in bad.items():
            tt = dict(tensors)
            if t is None:
                tt.pop(name)
            else:
                tt[name] = t
            save_file(tt, os.path.join(a.out, f"l4_bad_{kind}.safetensors"))
            with open(os.path.join(a.out, f"l4_bad_{kind}.json"), "w") as jf:
                json.dump(side, jf, indent=2)
            f.write(f"l4_bad_{kind}.safetensors {name}\n")

    def put(name, t):
        t.detach().float().contiguous().numpy().tofile(os.path.join(a.out, name))
        return name

    lines = []
    with torch.no_grad():
        for n in [int(x) for x in a.rows.split(",")]:
            A = states(n, g)
            S = [0.7 * A + 0.5 * states(n, g) for _ in range(MAX_EXTRA)]   # core exits: near the anchor, other scales
            X = states(n, g)
            Mt = [0.6 * X + 0.6 * states(n, g) for _ in range(MAX_EXTRA)]   # a layer's earlier-pass outputs
            fa = put(f"A_{n}.bin", A)
            fs = [put(f"S{k}_{n}.bin", s) for k, s in enumerate(S)]
            fx = put(f"X_{n}.bin", X)
            fm = [put(f"M{k}_{n}.bin", m) for k, m in enumerate(Mt)]
            for T in PASSES:
                for p in range(1, T):
                    if T == 4 and p < 3:
                        continue   # T=4: only K = 4 (pass 3); passes 1, 2 at T=4 add little over T=3
                    ref = entry(A, S[:p], p_idx=p - 1, rem_idx=T - 1 - p)
                    fr = put(f"ref_entry_T{T}_p{p}_{n}.bin", ref)
                    lines.append(f"{T} entry {p} -1 {n} {fa} {fr} " + " ".join(fs[:p]))
                    for l in MIXERS:
                        ref = mixers[l](X, Mt[:p], p_idx=p - 1, rem_idx=T - 1 - p)
                        fr = put(f"ref_mixer{l}_T{T}_p{p}_{n}.bin", ref)
                        lines.append(f"{T} mixer {p} {l} {n} {fx} {fr} " + " ".join(fm[:p]))
    with open(os.path.join(a.out, "cases.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} cases in {a.out}")


if __name__ == "__main__":
    main()
