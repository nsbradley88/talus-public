"""tools/make_uniform_profile.py - an expert profile (STRP v1, read by src/core/expert_cache.cpp read_expert_profile)
ranking every (layer, expert) pair, layer-major: for a model whose routed experts all fit in the GPU cache (Qwen4-35B-A3B,
40 x 256 = 20 GB), where the ranking order does not matter.

    python tools/make_uniform_profile.py --layers 40 --experts 256 --out data/expert-profile-qwen4-35b.bin
"""
import argparse
import struct


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--experts", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = a.layers * a.experts
    with open(a.out, "wb") as f:
        f.write(b"STRP")
        f.write(struct.pack("<5I", 1, a.layers, a.experts, n, n))
        for layer in range(a.layers):
            for e in range(a.experts):
                f.write(struct.pack("<2H", layer, e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
