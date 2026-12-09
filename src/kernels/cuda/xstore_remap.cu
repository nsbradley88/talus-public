// Expert store, device side (talus#103 M4; generic, shared with GLM): the remap kernel of the miss-ring protocol,
// the prefill remap2 pass, the gate wait and a byte probe for tests. Host side and protocol:
// rust/crates/talus-xstore/src/ring.rs (the structs below mirror its #[repr(C)] Body / RingSlot / Site / Header;
// both sides assert the sizes). Model-agnostic: expert count, ids per call and the key base are arguments.
//
// Per routed layer (one call site each, all inside the decode graph):
//   talus_xs_remap   sids[i] = slot_of[key_base + eids[i]]; gate = miss ? 0 : 1; post one record (hit or miss)
//   talus_xs_wait    hipStreamWaitValue32(gate, 1, EQ) — constant value, capturable
//   decode: expert kernels read the site's sids (host-patched on a miss); prefill: talus_xs_remap2 (emap lookup)
// If the host failed (header.failed), the kernel posts nothing, clamps sids to slot 0 and opens the gate: the device
// never blocks, and the engine discards the step (fail closed on the host).
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int XS_MAX_IDS = 64;
constexpr int XS_MAX_AHEAD = 32;
constexpr int XS_MAX_EXPERTS = 512;
constexpr uint32_t XS_RING_CAP = 256;

struct XsBody {
    uint16_t layer, site;
    uint8_t phase, miss;
    uint16_t n_ids, n_ahead, ahead_layer;
    uint32_t pad;
    uint64_t bitmap[XS_MAX_EXPERTS / 64];
    uint16_t ids[XS_MAX_IDS];
    uint16_t ahead[XS_MAX_AHEAD];
};
struct XsSlot {
    uint32_t seq, pad;
    XsBody body;
};
struct XsSite {
    uint32_t gate;
    uint32_t miss;  // last record at this site missed (device-written): remap2 reads emap, else slot_of
    uint32_t pad[14];
    int32_t sids[XS_MAX_IDS];
    int32_t emap[XS_MAX_EXPERTS];
};
struct XsHeader {
    uint32_t tail, p0[15];
    uint32_t head, p1[15];
    uint32_t stop, failed, n_sites, magic, p2[12];
};
static_assert(sizeof(XsBody) == 272, "Body layout (ring.rs)");
static_assert(sizeof(XsSlot) == 280, "RingSlot layout (ring.rs)");
static_assert(sizeof(XsSite) == 2368, "Site layout (ring.rs)");
static_assert(sizeof(XsHeader) == 192, "Header layout (ring.rs)");
constexpr size_t XS_RING_OFF = sizeof(XsHeader);
constexpr size_t XS_SITES_OFF = XS_RING_OFF + XS_RING_CAP * sizeof(XsSlot);

__device__ __forceinline__ uint32_t ld_sys(const uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ int32_t ld_sys_i(const int32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void st_sys(uint32_t* p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void st_sys_i(int32_t* p, int32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// One block of 256 threads; n = rows × k ids (any size; ids/sids only kept when n <= XS_MAX_IDS).
__global__ void __launch_bounds__(256) k_xs_remap(const int32_t* __restrict__ eids, int n,
                                                  const int32_t* __restrict__ slot_of, int n_expert, uint8_t* blk,
                                                  int site, int layer, int phase, const int32_t* __restrict__ ahead,
                                                  int n_ahead, int ahead_layer) {
    __shared__ unsigned long long bm[XS_MAX_EXPERTS / 64];
    __shared__ int miss_s, failed_s;
    __shared__ uint32_t head_s;
    XsHeader* h = reinterpret_cast<XsHeader*>(blk);
    XsSite* st = reinterpret_cast<XsSite*>(blk + XS_SITES_OFF) + site;
    const int t = threadIdx.x;
    if (t < XS_MAX_EXPERTS / 64) bm[t] = 0;
    if (t == 0) {
        miss_s = 0;
        failed_s = ld_sys(&h->failed) != 0;
    }
    __syncthreads();
    int miss = 0;
    for (int i = t; i < n; i += blockDim.x) {
        int e = eids[i];
        e = e < 0 ? 0 : (e >= n_expert ? n_expert - 1 : e);
        int32_t s = ld_sys_i(slot_of + e);
        if (failed_s && s < 0) s = 0;
        if (n <= XS_MAX_IDS) st_sys_i(&st->sids[i], s);
        miss |= s < 0;
        atomicOr(&bm[e >> 6], 1ull << (e & 63));
    }
    if (miss) atomicOr(&miss_s, 1);
    __syncthreads();
    if (failed_s) {
        if (t == 0) {
            st_sys(&st->miss, 0u);
            __threadfence_system();
            st_sys(&st->gate, 1);
        }
        return;
    }
    if (t == 0) {
        st_sys(&st->miss, miss_s ? 1u : 0u);
        st_sys(&st->gate, miss_s ? 0u : 1u);
        __threadfence_system();
        const uint32_t i = ld_sys(&h->head);
        // ring full: wait for the host (bail out if it failed meanwhile)
        while (i - ld_sys(&h->tail) >= XS_RING_CAP) {
            if (ld_sys(&h->failed)) {
                failed_s = 1;
                break;
            }
            __builtin_amdgcn_s_sleep(2);
        }
        head_s = i;
    }
    __syncthreads();
    if (failed_s) {
        if (t == 0) st_sys(&st->gate, 1);
        return;
    }
    XsSlot* sl = reinterpret_cast<XsSlot*>(blk + XS_RING_OFF) + (head_s % XS_RING_CAP);
    XsBody* b = &sl->body;
    if (t < XS_MAX_EXPERTS / 64) b->bitmap[t] = bm[t];
    if (n <= XS_MAX_IDS && t < n) b->ids[t] = (uint16_t)eids[t];
    const int na = n_ahead < XS_MAX_AHEAD ? n_ahead : XS_MAX_AHEAD;
    if (t < na) b->ahead[t] = (uint16_t)ahead[t];
    if (t == 0) {
        b->layer = (uint16_t)layer;
        b->site = (uint16_t)site;
        b->phase = (uint8_t)phase;
        b->miss = (uint8_t)miss_s;
        b->n_ids = n <= XS_MAX_IDS ? (uint16_t)n : (uint16_t)0xFFFF;
        b->n_ahead = (uint16_t)na;
        b->ahead_layer = (uint16_t)ahead_layer;
        b->pad = 0;
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        st_sys(&sl->seq, head_s + 1);
        st_sys(&h->head, head_s + 1);
        __threadfence_system();
    }
}

// Windows above XS_MAX_IDS ids (prefill), after the wait: sids[i] = emap[e] when the record missed (the host wrote
// emap for every expert of the window; staged experts never enter slot_of), else slot_of[e] (all resident, pinned).
__global__ void k_xs_remap2(const int32_t* __restrict__ eids, int n, const int32_t* __restrict__ slot_of,
                            int n_expert, const uint8_t* blk, int site, int32_t* __restrict__ sids) {
    const XsSite* st = reinterpret_cast<const XsSite*>(blk + XS_SITES_OFF) + site;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int e = eids[i];
    e = e < 0 ? 0 : (e >= n_expert ? n_expert - 1 : e);
    const bool miss = ld_sys(&st->miss) != 0;
    const int32_t s = miss ? ld_sys_i(&st->emap[e]) : ld_sys_i(slot_of + e);
    sids[i] = s < 0 ? 0 : s;
}

// Test probe: out[i] = (first u32, last u32) of the part at base + sids[i] * stride.
__global__ void k_xs_probe(const int32_t* sids, int n, const uint8_t* base, long long stride, long long bytes,
                           uint32_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t s = ld_sys_i(sids + i);
    const uint8_t* p = base + (long long)(s < 0 ? 0 : s) * stride;
    uint32_t a = 0, z = 0;
    for (int j = 0; j < 4; ++j) {
        a |= (uint32_t)p[j] << (8 * j);
        z |= (uint32_t)p[bytes - 4 + j] << (8 * j);
    }
    out[2 * i] = a;
    out[2 * i + 1] = s < 0 ? 0xFFFFFFFFu : z;
}

// Memory probe: wrapping u32 sum of `n` uint4 (bandwidth / staleness checks of pool memory kinds).
__global__ void k_xs_sum(const uint4* __restrict__ p, long long n, uint32_t* out) {
    uint32_t acc = 0;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    atomicAdd(out, acc);
}

}  // namespace

extern "C" {

// Byte offsets inside the shared block (the Rust side checks them against its own layout).
int talus_xs_layout(long long* out4) {
    out4[0] = (long long)XS_RING_OFF;
    out4[1] = (long long)XS_SITES_OFF;
    out4[2] = (long long)sizeof(XsSite);
    out4[3] = (long long)offsetof(XsSite, sids);
    return 0;
}

// blk = device address of the shared block; slot_of = device address of slot_of + the layer's key base.
int talus_xs_remap(const int32_t* eids, int n, const int32_t* slot_of, int n_expert, void* blk, int site, int layer,
                   int phase, const int32_t* ahead, int n_ahead, int ahead_layer, void* stream) {
    if (n <= 0 || n_expert <= 0 || n_expert > XS_MAX_EXPERTS || site < 0 || (n_ahead > 0 && !ahead)) return -1;
    k_xs_remap<<<1, 256, 0, static_cast<hipStream_t>(stream)>>>(eids, n, slot_of, n_expert,
                                                                 static_cast<uint8_t*>(blk), site, layer, phase,
                                                                 ahead, n_ahead, ahead_layer);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

int talus_xs_remap2(const int32_t* eids, int n, const int32_t* slot_of, int n_expert, const void* blk, int site,
                    int32_t* sids, void* stream) {
    if (n <= 0 || n_expert <= 0 || n_expert > XS_MAX_EXPERTS) return -1;
    k_xs_remap2<<<(n + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>(
        eids, n, slot_of, n_expert, static_cast<const uint8_t*>(blk), site, sids);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// Stream waits until *gate == 1 (gate = device address of the site's gate word in the mapped block).
int talus_xs_wait(void* gate, void* stream) {
    return hipStreamWaitValue32(static_cast<hipStream_t>(stream), gate, 1u, hipStreamWaitValueEq, 0xFFFFFFFFu) ==
                   hipSuccess
               ? 0
               : -1;
}

int talus_xs_probe(const int32_t* sids, int n, const void* base, long long stride, long long bytes, uint32_t* out,
                   void* stream) {
    if (n <= 0 || bytes < 4) return -1;
    k_xs_probe<<<(n + 63) / 64, 64, 0, static_cast<hipStream_t>(stream)>>>(
        sids, n, static_cast<const uint8_t*>(base), stride, bytes, out);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// out (device u32) += wrapping sum of the u32 words of p[0..bytes) (bytes % 16 == 0); caller zeroes out.
int talus_xs_sum(const void* p, long long bytes, uint32_t* out, void* stream) {
    if (bytes <= 0 || bytes % 16) return -1;
    k_xs_sum<<<1024, 256, 0, static_cast<hipStream_t>(stream)>>>(static_cast<const uint4*>(p), bytes / 16, out);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

}  // extern "C"
