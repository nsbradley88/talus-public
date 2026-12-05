"""tools/loop_vhead_check.py - which GDN value-head order a looped-Qwen LoRA needs on the llama.cpp GGUF.

    python tools/loop_vhead_check.py --cache DIR [--model flash-next|qwen4]   (numpy; ~200 MB by HTTP range)

flash-next (default): layer 16's GDN tensors from the pinned Unsloth UD-IQ4_XS GGUF (shard 3: Q8_0 / F32), the same
tensors from the original BF16 checkpoint, and both published adapters' core_steps.0 LoRAs.
qwen4: layer 12 (core_start) of Qwen4-35B-A3B from Unsloth's Q8_0 GGUF (shard 1) (llama.cpp's merged attn_qkv_gate and
ssm_beta_alpha are split here as tools/qwen4_unfuse.py does) and the BF16 checkpoint, with xupremix's adapter.
It then
  A. checks that the GGUF holds value heads TILED (llama.cpp's _reorder_v_heads), the F32 tensors exactly;
  B. runs one GDN layer over 12 random tokens: the HF math (grouped heads, LoRA as trained) against the engine's
     (tiled weights, key head v % HK) with the LoRA reordered (loop_adapter.cu's default) and as-is (Strata's port);
  C. checks loop_adapter.cu's vhead_tiled() against the converter's permutation.
See docs/LOOPED.md, "Value-head order".
"""
import argparse
import sys, json, struct, pathlib, urllib.request
import warnings
import numpy as np
# numpy 2.0 on macOS Accelerate flags finite matmuls as overflow / divide by zero; every result here is finite
warnings.filterwarnings("ignore", message=".*encountered in matmul")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile
ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True)
ap.add_argument("--model", choices=["flash-next", "qwen4"], default="flash-next"); args = ap.parse_args()
OUT = pathlib.Path(args.cache) / args.model if args.model != "flash-next" else pathlib.Path(args.cache)
OUT.mkdir(parents=True, exist_ok=True)
CFG = {
    "flash-next": dict(
        gguf="https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/766911a6b7369840a91dbcd95f9f997acaab6cd6/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf",
        hf="https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/de4b8e4d43b917e7706784d8bb445c9af86a3540",
        hf_shards=None, layer=16, HV=48, H=2560,
        adapters=[("alesha", "https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/resolve/main/ckpt_final.safetensors"),
                  ("titus", "https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next/resolve/main/ckpt_final.safetensors")]),
    "qwen4": dict(
        gguf="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
        hf="https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920",
        hf_shards="model.safetensors.index.json", layer=12, HV=32, H=2048,
        adapters=[("xupremix", "https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B/resolve/563e1c1591295459db4050ba9937d5b64eacfbcc/ckpt_final.safetensors")]),
}[args.model]
LAYER = CFG["layer"]
def rng(url, a, b):  # inclusive-exclusive
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b-1}", "User-Agent": "range-fetch"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = r.read()
    assert len(d) == b - a, (url, a, b, len(d)); return d
# --- the GGUF (Flash-Next: shard 3)
GU = CFG["gguf"]
head = OUT / "shard3.head"
if not head.exists(): head.write_bytes(rng(GU, 0, 16 << 20))   # the header (54 KB / ~10 MB with a vocab) and then some
g = GGUFFile(head); ts = {t.name: t for t in (g.tensors if isinstance(g.tensors, list) else g.tensors.values())}
def q8_0(raw, n):
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = blk[:, :2].copy().view(np.float16).astype(np.float32)
    q = blk[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d).reshape(-1)[:n]
need = not (OUT / f"{CFG['adapters'][-1][0]}.out_proj.lora_b.npy").exists()
def gguf_tensor(n):
    t = ts[f"blk.{LAYER}." + n]; ne = t.shape; cnt = int(np.prod(ne))
    assert t.type_name in ("F32", "F16", "BF16", "Q8_0"), (n, t.type_name)
    nb = cnt * 4 if t.type_name == "F32" else cnt * 2 if t.type_name in ("F16", "BF16") else cnt // 32 * 34
    raw = rng(GU, g.data_start + t.offset, g.data_start + t.offset + nb)
    if t.type_name == "F32": arr = np.frombuffer(raw, dtype=np.float32).copy()
    elif t.type_name == "F16": arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif t.type_name == "BF16": arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    else: arr = q8_0(raw, cnt)
    return arr.reshape(list(reversed(ne)))   # ggml ne0 is the fastest axis -> numpy [rows, cols]
# llama.cpp's newer converter (Qwen4) concatenates [a | b] along the rows (tools/qwen4_unfuse.py)
MERGED = {"attn_qkv.weight": ("attn_qkv_gate.weight", 0), "attn_gate.weight": ("attn_qkv_gate.weight", 1),
          "ssm_beta.weight": ("ssm_beta_alpha.weight", 0), "ssm_alpha.weight": ("ssm_beta_alpha.weight", 1)}
SPLIT_ROWS = {"attn_qkv_gate.weight": 2 * 16 * 128 + CFG["HV"] * 128, "ssm_beta_alpha.weight": CFG["HV"]}
for n in [] if not need else ["attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_a", "ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight"]:
    if f"blk.{LAYER}." + n not in ts and n in MERGED:
        m, half = MERGED[n]; arr = gguf_tensor(m); k = SPLIT_ROWS[m]; arr = arr[:k] if half == 0 else arr[k:]
    else:
        arr = gguf_tensor(n)
    np.save(OUT / f"gguf.{n}.npy", arr); print("gguf", n, arr.shape)
# --- HF BF16 (Flash-Next: shard 49; Qwen4: the shards the index names)
def hf_url(name):
    if CFG["hf_shards"] is None: return CFG["hf"] + "/model-00049-of-00131.safetensors"
    global HF_INDEX
    if "HF_INDEX" not in globals():
        req = urllib.request.Request(CFG["hf"] + "/" + CFG["hf_shards"], headers={"User-Agent": "range-fetch"})
        with urllib.request.urlopen(req, timeout=600) as r: HF_INDEX = json.load(r)["weight_map"]
    return CFG["hf"] + "/" + HF_INDEX[name]
HF_HDR = {}
for n in [] if not need else ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "out_proj.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight"]:
    name = f"model.language_model.layers.{LAYER}.linear_attn." + n; HU = hf_url(name)
    if HU not in HF_HDR:
        hl = struct.unpack("<Q", rng(HU, 0, 8))[0]; HF_HDR[HU] = (json.loads(rng(HU, 8, 8 + hl)), 8 + hl)
    hdr, base = HF_HDR[HU]
    e = hdr[name]; a, b = e["data_offsets"]
    raw = rng(HU, base + a, base + b)
    if e["dtype"] == "BF16":
        arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif e["dtype"] == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    else: raise SystemExit("dtype " + e["dtype"])
    arr = arr.reshape(e["shape"]); np.save(OUT / f"hf.{n}.npy", arr); print("hf", n, e["dtype"], arr.shape)
# --- adapters, core_steps.0 (= layer core_start, pass 0)
for who, AU in [] if not need else CFG["adapters"]:
    hl = struct.unpack("<Q", rng(AU, 0, 8))[0]; hdr = json.loads(rng(AU, 8, 8 + hl)); base = 8 + hl
    for k, e in hdr.items():
        if k.startswith("core_steps.0.layer.linear_attn."):
            a, b = e["data_offsets"]; assert e["dtype"] == "F32"
            arr = np.frombuffer(rng(AU, base + a, base + b), dtype=np.float32).reshape(e["shape"])
            np.save(OUT / f"{who}.{k[len('core_steps.0.layer.linear_attn.'):]}.npy", arr)
    print(who, "ok", json.dumps(hdr.get("__metadata__", {}))[:200])

D = OUT; L = lambda n: np.load(D / f"{n}.npy").astype(np.float64)
HK, HV, S, H = 16, CFG["HV"], 128, CFG["H"]; R = HV // HK; KD = HK * S
# converter permutation (conversion/qwen.py _reorder_v_heads): tiled slot t = r*HK + k holds HF grouped head k*R + r
perm = np.arange(HV).reshape(HK, R).T.reshape(-1)            # perm[t] = HF head at tiled slot t
def rows(m, hd, off=0):                                     # reorder a head-blocked row range, HF -> tiled
    idx = (perm[:, None] * hd + np.arange(hd)).reshape(-1) + off
    out = m.copy(); out[off:off + HV * hd] = m[idx]; return out
def corr(a, b): a, b = a.ravel(), b.ravel(); return float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))
print(f"== A. Is the GGUF tiled? (exact F32 tensors and Q8_0 correlation, layer {LAYER})")
dt_h, dt_g = L("hf.dt_bias"), L("gguf.ssm_dt.bias")
print(f"  ssm_dt.bias  max|g - hf|      as-is {np.abs(dt_g - dt_h).max():.3e}   tiled {np.abs(dt_g - dt_h[perm]).max():.3e}")
a_h, a_g = -np.exp(L("hf.A_log")), L("gguf.ssm_a")
print(f"  ssm_a        max|g + exp(A)|  as-is {np.abs(a_g - a_h).max():.3e}   tiled {np.abs(a_g - a_h[perm]).max():.3e}")
for g, h in [("ssm_alpha.weight", "in_proj_a.weight"), ("ssm_beta.weight", "in_proj_b.weight")]:
    G, Hh = L("gguf." + g), L("hf." + h)
    print(f"  {g:17s}max|g - hf|      as-is {np.abs(G - Hh).max():.3e}   tiled {np.abs(G - Hh[perm]).max():.3e}")
Z_g, Z_h = L("gguf.attn_gate.weight"), L("hf.in_proj_z.weight")
print(f"  attn_gate (z) Q8_0 corr       as-is {corr(Z_g, Z_h):.4f}   tiled {corr(Z_g, rows(Z_h, S)):.4f}")
Q_g, Q_h = L("gguf.attn_qkv.weight"), L("hf.in_proj_qkv.weight")
print(f"  attn_qkv V    Q8_0 corr       as-is {corr(Q_g[2*KD:], Q_h[2*KD:]):.4f}   tiled {corr(Q_g[2*KD:], rows(Q_h, S, 2*KD)[2*KD:]):.4f}  (q,k rows: {corr(Q_g[:2*KD], Q_h[:2*KD]):.4f})")
O_g, O_h = L("gguf.ssm_out.weight"), L("hf.out_proj.weight")
print(f"  ssm_out cols  Q8_0 corr       as-is {corr(O_g, O_h):.4f}   tiled {corr(O_g, rows(O_h.T, S).T):.4f}")

print(f"== B. One GDN layer forward (layer {LAYER} + adapter core_steps.0 LoRAs), 12 tokens")
def silu(x): return x / (1 + np.exp(-x))
def softplus(x): return np.log1p(np.exp(x))
def gdn(Wqkv, Wz, Wa, Wb, Wo, conv, A, dt, nw, X, kmap):
    T = X.shape[0]; qkv = X @ Wqkv.T; z = X @ Wz.T; a = X @ Wa.T; b = X @ Wb.T
    pad = np.vstack([np.zeros((3, qkv.shape[1])), qkv]); c = np.stack([(pad[t:t+4] * conv.T).sum(0) for t in range(T)])
    c = silu(c); q, k, v = c[:, :KD].reshape(T, HK, S), c[:, KD:2*KD].reshape(T, HK, S), c[:, 2*KD:].reshape(T, HV, S)
    q = q / np.sqrt((q*q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(S); k = k / np.sqrt((k*k).sum(-1, keepdims=True) + 1e-6)
    beta = 1 / (1 + np.exp(-b)); g = A[None] * softplus(a + dt[None])
    St = np.zeros((HV, S, S)); o = np.zeros((T, HV, S))
    for t in range(T):
        for j in range(HV):
            kh = kmap(j); St[j] *= np.exp(g[t, j]); kv = St[j].T @ k[t, kh]
            St[j] += np.outer(k[t, kh], (v[t, j] - kv) * beta[t, j]); o[t, j] = St[j].T @ q[t, kh]
    o = o / np.sqrt((o*o).mean(-1, keepdims=True) + 1e-6) * nw * silu(z.reshape(T, HV, S))
    return o.reshape(T, -1) @ Wo.T
rng = np.random.default_rng(0); X = rng.standard_normal((12, H))   # RMS-normed-like input
hf_conv = L("hf.conv1d.weight")[:, 0, :]; hf_A = -np.exp(L("hf.A_log")); grouped = lambda j: j // R; tiled = lambda j: j % HK
base_hf = dict(Wqkv=Q_h, Wz=Z_h, Wa=L("hf.in_proj_a.weight"), Wb=L("hf.in_proj_b.weight"), Wo=O_h, conv=hf_conv, A=hf_A, dt=dt_h, nw=L("hf.norm.weight"))
# the converter's tiled copy of the exact HF weights, and the real (Q8_0) GGUF
base_tl = dict(Wqkv=rows(Q_h, S, 2*KD), Wz=rows(Z_h, S), Wa=base_hf["Wa"][perm], Wb=base_hf["Wb"][perm], Wo=rows(O_h.T, S).T,
               conv=rows(hf_conv, S, 2*KD), A=hf_A[perm], dt=dt_h[perm], nw=base_hf["nw"])
base_gg = dict(Wqkv=Q_g, Wz=Z_g, Wa=L("gguf.ssm_alpha.weight"), Wb=L("gguf.ssm_beta.weight"), Wo=O_g,
               conv=L("gguf.ssm_conv1d.weight"), A=L("gguf.ssm_a"), dt=dt_g, nw=L("gguf.ssm_norm.weight"))
y_base = gdn(**base_hf, X=X, kmap=grouped)
def rel(a, b): return float(np.linalg.norm(a - b) / np.linalg.norm(b))
print(f"  sanity: tiled weights + tiled kernel vs HF, no LoRA: exact {rel(gdn(**base_tl, X=X, kmap=tiled), y_base):.2e}, Q8_0 GGUF {rel(gdn(**base_gg, X=X, kmap=tiled), y_base):.2e}")
for who, _ in CFG["adapters"]:
    scale = 32.0 / 16
    dW = {t: L(f"{who}.{t}.lora_b") @ L(f"{who}.{t}.lora_a") * scale for t in ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]}
    def add(base, order):
        d = dict(base)
        r = (lambda m, hd, off=0: rows(m, hd, off)) if order == "tiled" else (lambda m, hd, off=0: m)
        d["Wqkv"] = base["Wqkv"] + r(dW["in_proj_qkv"], S, 2*KD); d["Wz"] = base["Wz"] + r(dW["in_proj_z"], S)
        d["Wa"] = base["Wa"] + r(dW["in_proj_a"], 1); d["Wb"] = base["Wb"] + r(dW["in_proj_b"], 1)
        d["Wo"] = base["Wo"] + (rows(dW["out_proj"].T, S).T if order == "tiled" else dW["out_proj"]); return d
    y_ref = gdn(**add(base_hf, "asis"), X=X, kmap=grouped)                       # HF math: LoRA as trained
    print(f"  {who}: LoRA changes the HF output by {rel(y_base, y_ref):.3e} (rel)")
    for lbl, base in [("exact tiled", base_tl), ("Q8_0 GGUF", base_gg)]:
        e_t = rel(gdn(**add(base, "tiled"), X=X, kmap=tiled), y_ref); e_a = rel(gdn(**add(base, "asis"), X=X, kmap=tiled), y_ref)
        print(f"    {lbl:11s}: error vs HF+LoRA  reordered (Talus default) {e_t:.3e}   as-is (Strata) {e_a:.3e}")
# the C++ loader's map (loop_adapter.cu vhead_tiled): HF head v -> tiled slot r*HK + k, with k = v / R, r = v % R
cpp = np.array([(v % R) * HK + v // R for v in range(HV)])
print("== C. loop_adapter.cu vhead_tiled is the converter's permutation:", bool(np.all(perm[cpp] == np.arange(HV))))
