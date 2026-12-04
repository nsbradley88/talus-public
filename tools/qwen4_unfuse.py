"""tools/qwen4_unfuse.py - a qwen4exp GGUF from llama.cpp's newer converter, rewritten in the layout Talus reads.

    python tools/qwen4_unfuse.py --gguf <model>-00001-of-0000N.gguf --out <model>-talus.gguf

llama.cpp's qwen4exp converter (from Qwen4-35B-A3B, 2026-12) writes matmuls that read the same input as ONE tensor
`[a | b]`, concatenated along the output rows (conversion/qwen4exp.py `_SHARED_INPUT_MERGES`):

    hc_attn_down_inject  = [hc_attn_down | hc_attn_inject]     every layer
    hc_ffn_down_inject   = [hc_ffn_down  | hc_ffn_inject]      every layer
    attn_qkv_gate        = [attn_qkv     | attn_gate]          GDN layers
    ssm_beta_alpha       = [ssm_beta     | ssm_alpha]          GDN layers (plain concat, not qwen3next's grouped ssm_ba)

llama.cpp loads either form (src/models/qwen4exp.cpp `create_merged`), so the two are the same model.  Talus's
pack, its native loader and its kernels read the separate tensors (the Qwen3.8-Flash-Next GGUFs predate the merge),
so this tool splits them back.  A split is a byte copy: every GGML block runs along ne0 (the input), so the rows of a
quantized tensor are contiguous and `[a | b]` is the first rows_a rows, then the rest.  No value changes.

It also writes the MTP block out of the trunk: the file's `blk.<n_layers>` (`nextn_predict_layers` 1, block_count
n_layers + 1) is dropped, `block_count` becomes the trunk depth, and the per-layer arrays are cut to match (the MTP
head is built separately, tools/mtp_fetch.py et al.).  Every shard of a split file is read and one file is written.

No model runs here; nothing but the GGUF header and tensor bytes is touched.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import sys
from pathlib import Path

ALIGN_DEFAULT = 32
# ggml type -> (block elements, block bytes)
BLOCK = {
    0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66),
    17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
    29: (256, 56), 39: (32, 17),
}
# merged name -> (first part, second part, rows of the first part as a function of the metadata)
MERGES = {
    "hc_attn_down_inject.weight": ("hc_attn_down.weight", "hc_attn_inject.weight", "hc_lr"),
    "hc_ffn_down_inject.weight": ("hc_ffn_down.weight", "hc_ffn_inject.weight", "hc_lr"),
    "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight", "conv_channels"),
    "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight", "v_heads"),
}
# GGUF metadata value types
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
SCALAR = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f", T_BOOL: "<?",
          T_U64: "<Q", T_I64: "<q", T_F64: "<d"}


class Reader:
    def __init__(self, path: Path):
        self.path = path
        self.fh = path.open("rb")
        magic, self.version, n_t, n_kv = struct.unpack("<IIQQ", self.fh.read(24))
        if magic != 0x46554747 or self.version != 3:
            sys.exit(f"{path}: not a GGUF v3 file")
        self.kv = []          # (key, type, raw value bytes, decoded value)
        for _ in range(n_kv):
            key = self._str()
            (vt,) = struct.unpack("<I", self.fh.read(4))
            start = self.fh.tell()
            val = self._val(vt)
            end = self.fh.tell()
            self.fh.seek(start)
            raw = self.fh.read(end - start)
            self.kv.append((key, vt, raw, val))
        self.tensors = []     # (name, dims, type, offset)
        for _ in range(n_t):
            name = self._str()
            (nd,) = struct.unpack("<I", self.fh.read(4))
            dims = list(struct.unpack(f"<{nd}Q", self.fh.read(8 * nd)))
            tt, off = struct.unpack("<IQ", self.fh.read(12))
            self.tensors.append((name, dims, tt, off))
        meta = {k: v for k, _, _, v in self.kv}
        self.align = int(meta.get("general.alignment", ALIGN_DEFAULT))
        pos = self.fh.tell()
        self.data = (pos + self.align - 1) // self.align * self.align
        self.meta = meta

    def _str(self) -> str:
        (n,) = struct.unpack("<Q", self.fh.read(8))
        return self.fh.read(n).decode("utf-8")

    def _val(self, vt):
        if vt in SCALAR:
            f = SCALAR[vt]
            return struct.unpack(f, self.fh.read(struct.calcsize(f)))[0]
        if vt == T_STR:
            return self._str()
        if vt == T_ARR:
            (et,) = struct.unpack("<I", self.fh.read(4))
            (n,) = struct.unpack("<Q", self.fh.read(8))
            if et in SCALAR:
                f = SCALAR[et]
                sz = struct.calcsize(f)
                buf = self.fh.read(sz * n)
                return (et, list(struct.unpack(f"<{n}{f[1]}", buf)))
            return (et, [self._val(et) for _ in range(n)])
        raise ValueError(f"metadata type {vt}")


def nbytes(dims, tt) -> int:
    be, bb = BLOCK[tt]
    n = 1
    for d in dims:
        n *= d
    if dims[0] % be:
        raise ValueError(f"ne0 {dims[0]} is not a multiple of type {tt}'s block {be}")
    return n // be * bb


def enc_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def enc_arr(et: int, vals) -> bytes:
    f = SCALAR[et]
    return struct.pack("<IQ", et, len(vals)) + struct.pack(f"<{len(vals)}{f[1]}", *vals)


def shards_of(first: Path) -> list[Path]:
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    n = int(m.group(2))
    out = [first.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]
    for p in out:
        if not p.exists():
            sys.exit(f"missing shard {p}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True, type=Path, help="the model file (shard 1 of a split file)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--keep-mtp", action="store_true", help="keep blk.<n_layers> (the MTP block) in the trunk file")
    a = ap.parse_args()

    readers = [Reader(p) for p in shards_of(a.gguf)]
    r0 = readers[0]
    arch = r0.meta["general.architecture"]
    if arch != "qwen4exp":
        sys.exit(f"general.architecture is {arch}, not qwen4exp")
    P = arch + "."
    blocks = int(r0.meta[P + "block_count"])
    n_mtp = int(r0.meta.get(P + "nextn_predict_layers", 0))
    trunk = blocks - n_mtp
    S = int(r0.meta[P + "ssm.state_size"])
    rows_a = {
        "hc_lr": int(r0.meta[P + "hyper_connection.low_rank"]),
        "conv_channels": 2 * S * int(r0.meta[P + "ssm.group_count"]) + int(r0.meta[P + "ssm.inner_size"]),
        "v_heads": int(r0.meta[P + "ssm.time_step_rank"]),
    }

    # the tensor plan: (out name, dims, type, reader, byte offset in the shard, bytes)
    plan = []
    n_split = n_drop = 0
    for rd in readers:
        for name, dims, tt, off in rd.tensors:
            m = re.match(r"blk\.(\d+)\.(.*)$", name)
            if m and n_mtp and not a.keep_mtp and int(m.group(1)) >= trunk:
                n_drop += 1
                continue
            src = rd.data + off
            if m and m.group(2) in MERGES:
                first, second, key = MERGES[m.group(2)]
                ra = rows_a[key]
                if len(dims) != 2 or dims[1] <= ra:
                    sys.exit(f"{name}: dims {dims}, expected [n_in, {ra} + n_b]")
                da, db = [dims[0], ra], [dims[0], dims[1] - ra]
                ba = nbytes(da, tt)
                plan.append((f"blk.{m.group(1)}.{first}", da, tt, rd, src, ba))
                plan.append((f"blk.{m.group(1)}.{second}", db, tt, rd, src + ba, nbytes(db, tt)))
                n_split += 1
            else:
                plan.append((name, dims, tt, rd, src, nbytes(dims, tt)))

    # metadata: shard 1's, without the split keys; the trunk depth and its per-layer arrays
    kv_out = []
    for key, vt, raw, val in r0.kv:
        if key.startswith("split."):
            continue
        if n_mtp and not a.keep_mtp:
            if key == P + "block_count":
                raw = struct.pack(SCALAR[vt], trunk)
            elif key == P + "nextn_predict_layers":
                continue
            elif vt == T_ARR and isinstance(val, tuple) and len(val[1]) == blocks and val[0] in SCALAR and \
                    key.startswith(P):
                raw = enc_arr(val[0], val[1][:trunk])
        kv_out.append((key, vt, raw))
    align = r0.align

    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".partial")
    with tmp.open("wb") as fo:
        fo.write(struct.pack("<IIQQ", 0x46554747, 3, len(plan), len(kv_out)))
        for key, vt, raw in kv_out:
            fo.write(enc_str(key) + struct.pack("<I", vt) + raw)
        off = 0
        offs = []
        for name, dims, tt, _, _, nb in plan:
            offs.append(off)
            fo.write(enc_str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) +
                     struct.pack("<IQ", tt, off))
            off = (off + nb + align - 1) // align * align
        pos = fo.tell()
        fo.write(b"\0" * ((pos + align - 1) // align * align - pos))
        base = fo.tell()
        CH = 64 << 20
        for (name, dims, tt, rd, src, nb), o in zip(plan, offs):
            fo.seek(base + o)
            rd.fh.seek(src)
            left = nb
            while left:
                buf = rd.fh.read(min(CH, left))
                if not buf:
                    sys.exit(f"{rd.path}: short read in {name}")
                fo.write(buf)
                left -= len(buf)
        end = base + off
        fo.truncate(end)
    os.replace(tmp, a.out)
    print(f"{a.out}: {len(plan)} tensors ({n_split} merged tensors split, {n_drop} MTP tensors dropped), "
          f"block_count {trunk if n_mtp and not a.keep_mtp else blocks}, {a.out.stat().st_size / 2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
