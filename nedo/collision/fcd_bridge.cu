// Zero-copy, warp/block-aggregated CUDA bridge between FastCollisionCUDA and NeDO IterationGraph.
// Eliminates global atomic serialization via warp ballot slot reservation + shared-memory 16-bucket histograms.
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>

namespace {

enum BridgeFlags : uint32_t {
    FCD_MODE_FILTER          = 1u << 0, // Exact NeDO adj8 + 128-bit Bloom + CSR exclusion
    FCD_MODE_LOCAL_1RING     = 1u << 1, // Supplement static non-filtered 1-ring pairs (for filter_rings=1)
    FCD_MODE_BUCKET16        = 1u << 2, // Partition into NeDO's 16 conservative distance buckets
    FCD_MODE_EXACT_DIST_CULL  = 1u << 3, // Re-verify d2 < r2
    FCD_MODE_EE_DEDUP         = 1u << 4, // Deduplicate two-sided EE output (required only for -DFCD_EE_BOTH_SIDES builds)
    FCD_MODE_RAW_PACKED_BKT16 = 1u << 5, // Raw f/ee1 already carry precomputed (bkt16 << 28) | id from BVH8
};

__device__ __forceinline__ float3 ld_f3(const float* __restrict__ x, int i) {
    const int o = 3 * i;
    return make_float3(__ldg(x + o), __ldg(x + o + 1), __ldg(x + o + 2));
}

__device__ __forceinline__ float3 sub3(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float dot3(float3 a, float3 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z));
}

__device__ __forceinline__ bool in_adj8(int v, const int4* __restrict__ adj8, int row) {
    int4 a0 = __ldg(adj8 + row * 2);
    if (v == a0.x || v == a0.y || v == a0.z || v == a0.w) return true;
    int4 a1 = __ldg(adj8 + row * 2 + 1);
    return v == a1.x || v == a1.y || v == a1.z || v == a1.w;
}

__device__ __forceinline__ bool in_csr_adj(const int* __restrict__ off, const int* __restrict__ nbr, int u, int w) {
    int lo = __ldg(off + u), hi = __ldg(off + u + 1);
    for (int k = lo; k < hi; ++k) {
        if (__ldg(nbr + k) == w) return true;
    }
    return false;
}

__device__ __forceinline__ bool is_bloom_csr_filtered(
    int src, int other,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    const int* __restrict__ flt_off,
    const int* __restrict__ flt_col
) {
    uint32_t u = (uint32_t)other;
    uint64_t b0 = __ldg(bloom0 + src);
    if ((b0 & (1ULL << (u & 63u))) == 0ULL) return false;
    uint32_t h = (u * 2654435761u) >> 26u;
    uint64_t b1 = __ldg(bloom1 + src);
    if ((b1 & (1ULL << (h & 63u))) == 0ULL) return false;
    int lo = __ldg(flt_off + src);
    int hi = __ldg(flt_off + src + 1);
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        int val = __ldg(flt_col + mid);
        if (val < other) lo = mid + 1;
        else if (val > other) hi = mid;
        else return true;
    }
    return false;
}

__device__ __forceinline__ uint32_t dist_bucket16(float d2, float radius) {
    const float d = sqrtf(fmaxf(d2, 0.0f));
    const float r = radius * 1.002f;
    static const float fracs[16] = {
        0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
        0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
    };
    int b = 0;
    if (d >= fracs[b + 8] * r + 2.0e-5f) b += 8;
    if (d >= fracs[b + 4] * r + 2.0e-5f) b += 4;
    if (d >= fracs[b + 2] * r + 2.0e-5f) b += 2;
    if (d >= fracs[b + 1] * r + 2.0e-5f) b += 1;
    return (uint32_t)b;
}

__device__ __forceinline__ float point_seg_sq(float3 p, float3 a, float3 b) {
    float3 ab = sub3(b, a);
    float3 ap = sub3(p, a);
    float den = dot3(ab, ab);
    float t = (den > 0.0f) ? __saturatef(dot3(ap, ab) / den) : 0.0f;
    float3 d = make_float3(fmaf(-t, ab.x, ap.x), fmaf(-t, ab.y, ap.y), fmaf(-t, ab.z, ap.z));
    return dot3(d, d);
}

__device__ __forceinline__ float point_tri_sq(float3 p, float3 a, float3 b, float3 c) {
    float3 ab = sub3(b, a);
    float3 ac = sub3(c, a);
    float3 ap = sub3(p, a);
    float3 n = cross3(ab, ac);
    float nn = dot3(n, n);
    float3 bp = sub3(p, b);
    float3 cp = sub3(p, c);
    float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot3(ap, ap);
    float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot3(bp, bp);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = (d1 - d3 != 0.0f) ? (d1 / (d1 - d3)) : 0.0f;
        float3 d = make_float3(fmaf(-v, ab.x, ap.x), fmaf(-v, ab.y, ap.y), fmaf(-v, ab.z, ap.z));
        return dot3(d, d);
    }
    float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot3(cp, cp);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = (d2 - d6 != 0.0f) ? (d2 / (d2 - d6)) : 0.0f;
        float3 d = make_float3(fmaf(-w, ac.x, ap.x), fmaf(-w, ac.y, ap.y), fmaf(-w, ac.z, ap.z));
        return dot3(d, d);
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float den = (d4 - d3) + (d5 - d6);
        float w = (den != 0.0f) ? ((d4 - d3) / den) : 0.0f;
        float3 bc = sub3(c, b);
        float3 d = make_float3(fmaf(-w, bc.x, bp.x), fmaf(-w, bc.y, bp.y), fmaf(-w, bc.z, bp.z));
        return dot3(d, d);
    }
    if (nn > 0.0f) {
        float dp = dot3(ap, n);
        return (dp * dp) / nn;
    }
    return fminf(point_seg_sq(p, a, b), fminf(point_seg_sq(p, a, c), point_seg_sq(p, b, c)));
}

__device__ __forceinline__ float diff_prod(float a, float b, float c, float d) {
    float cd = __fmul_rn(c, d);
    return __fadd_rn(fmaf(a, b, -cd), fmaf(-c, d, cd));
}

__device__ __forceinline__ float seg_seg_sq(float3 p, float3 q, float3 c, float3 d, float eps) {
    float3 u = sub3(q, p);
    float3 v = sub3(d, c);
    float3 r = sub3(p, c);
    float a = dot3(u, u);
    float e = dot3(v, v);
    float f = dot3(v, r);
    float c_dot = dot3(u, r);
    float b = dot3(u, v);
    float denom = diff_prod(a, e, b, b);
    float s = (denom > 0.0f) ? __saturatef(diff_prod(b, f, c_dot, e) / denom) : 0.0f;
    float t;
    float inv_a = (a > eps) ? (1.0f / a) : 0.0f;
    if (e > eps) {
        float t_num = fmaf(b, s, f);
        if (t_num <= 0.0f) {
            t = 0.0f;
            s = (a > eps) ? __saturatef(-c_dot * inv_a) : 0.0f;
        } else if (t_num >= e) {
            t = 1.0f;
            s = (a > eps) ? __saturatef((b - c_dot) * inv_a) : 0.0f;
        } else {
            t = t_num / e;
        }
    } else {
        t = 0.0f;
        s = (a > eps) ? __saturatef(-c_dot * inv_a) : 0.0f;
    }
    if (a <= eps) {
        s = 0.0f;
        t = (e > eps) ? __saturatef(f / e) : 0.0f;
    }
    float3 dd = make_float3(fmaf(t, v.x, fmaf(-s, u.x, -r.x)),
                            fmaf(t, v.y, fmaf(-s, u.y, -r.y)),
                            fmaf(t, v.z, fmaf(-s, u.z, -r.z)));
    return dot3(dd, dd);
}

constexpr int KEY_BITS = 38;
constexpr unsigned long long KEY_MASK = (1ull << KEY_BITS) - 1ull;

__device__ __forceinline__ bool dedup_insert_once(
    unsigned long long* __restrict__ table,
    uint32_t table_mask,
    uint32_t gen_val,
    unsigned long long key
) {
    const unsigned long long stamp = ((unsigned long long)(gen_val & 0x3FFFFFFu)) << KEY_BITS;
    unsigned long long h = key * 0x9E3779B97F4A7C15ull;
    uint32_t slot = (uint32_t)(h >> 32) & table_mask;
    for (uint32_t probe = 0; probe <= table_mask; ++probe) {
        unsigned long long old = table[slot];
        while (true) {
            if ((old & ~KEY_MASK) == stamp) {
                if ((old & KEY_MASK) == key) return false;
                break;
            }
            unsigned long long prev = atomicCAS(table + slot, old, stamp | key);
            if (prev == old) return true;
            old = prev;
        }
        slot = (slot + 1u) & table_mask;
    }
    return false;
}

struct PostConvertArgs {
    const float* x;
    const uint32_t* raw_counts;
    const uint32_t* raw_vt_v;
    const uint32_t* raw_vt_f;
    const uint32_t* raw_ee_0;
    const uint32_t* raw_ee_1;
    uint32_t max_raw_vt;
    uint32_t max_raw_ee;

    const int* faces;
    const int* edges;
    const int* fcd2nedo;
    uint32_t ne;

    const int4* vt_adj8;
    int vt_use_adj8;
    int vt_has_res;
    const uint64_t* vt_b0;
    const uint64_t* vt_b1;
    const int* vt_fo;
    const int* vt_fc;
    int vt_src_split;
    int vt_dst_split;

    const int4* ee_adj8;
    int ee_use_adj8;
    int ee_has_res;
    const uint64_t* ee_b0;
    const uint64_t* ee_b1;
    const int* ee_fo;
    const int* ee_fc;
    int ee_src_split;
    int ee_dst_split;

    const int* csr_adj_off;
    const int* csr_adj_nbr;
    const int* loc_vt_v;
    const int* loc_vt_f;
    uint32_t n_loc_vt;
    const int* loc_ee_a;
    const int* loc_ee_b;
    uint32_t n_loc_ee;

    float radius;
    float r2;
    float eps;
    uint32_t flags;

    unsigned long long* dedup_table;
    uint32_t dedup_mask;
    uint32_t* dedup_gen;

    int* vt_osrc;
    int* vt_odst;
    int* ee_osrc;
    int* ee_odst;
    uint32_t cap_vt;
    uint32_t cap_ee;
    int* scalars;
    long long* summary;
};

__global__ void fcd_bridge_reset(PostConvertArgs g) {
    int tid = threadIdx.x;
    if (tid < 40) g.scalars[tid] = 0;
    if (tid == 0 && (g.flags & FCD_MODE_EE_DEDUP) != 0u) {
        uint32_t ng = g.dedup_gen[0] + 1u;
        if ((ng & 0x3FFFFFFu) == 0u) ng = 1u;
        g.dedup_gen[0] = ng;
    }
}

__device__ __forceinline__ void warp_block_emit(
    bool valid, int src, int dst, uint32_t bkt,
    int* __restrict__ global_cnt,
    int* __restrict__ s_bcnt,
    int* __restrict__ out_src,
    int* __restrict__ out_dst,
    uint32_t cap
) {
    const int lane = threadIdx.x & 31;
    unsigned mask = __ballot_sync(0xFFFFFFFFu, valid);
    if (!mask) return;
    int n_hits = __popc(mask);
    int rank = __popc(mask & ((1u << lane) - 1u));
    int base = 0;
    if (lane == 0) base = atomicAdd(global_cnt, n_hits);
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (valid) {
        uint32_t pos = (uint32_t)(base + rank);
        if (pos < cap) {
            atomicAdd(s_bcnt + (int)bkt, 1);
            out_src[pos] = src;
            out_dst[pos] = (int)((bkt << 28u) | ((uint32_t)dst & 0x0FFFFFFFu));
        }
    }
}

__global__ void fcd_bridge_vt(PostConvertArgs g) {
    __shared__ int s_bcnt[16];
    const uint32_t tid = threadIdx.x;
    if (tid < 16u) s_bcnt[tid] = 0;
    __syncthreads();

    const bool do_flt = (g.flags & FCD_MODE_FILTER) != 0u;
    const bool do_loc = (g.flags & FCD_MODE_LOCAL_1RING) != 0u;
    const bool do_bkt = (g.flags & FCD_MODE_BUCKET16) != 0u;
    const bool do_cull = (g.flags & FCD_MODE_EXACT_DIST_CULL) != 0u;
    const bool raw_bkt = (g.flags & FCD_MODE_RAW_PACKED_BKT16) != 0u;

    const uint32_t n_raw = min(g.raw_counts[0], g.max_raw_vt);
    const uint32_t n_loc = do_loc ? g.n_loc_vt : 0u;
    const uint32_t total = n_raw + n_loc;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t base = blockIdx.x * blockDim.x; base < total; base += stride) {
        const uint32_t i = base + tid;
        bool keep = false;
        int v_out = 0, f_out = 0;
        uint32_t bkt_out = 0u;

        if (i < n_raw) {
            int v = (int)g.raw_vt_v[i];
            uint32_t raw_f = g.raw_vt_f[i];
            int f = raw_bkt ? (int)(raw_f & 0x0FFFFFFFu) : (int)raw_f;
            if (raw_bkt && do_bkt) bkt_out = raw_f >> 28u;
            bool ok = !(g.vt_src_split >= 0 && v >= g.vt_src_split && f >= g.vt_dst_split);
            int a = 0, b = 0, c = 0;
            if (ok) {
                a = g.faces[3 * f + 0]; b = g.faces[3 * f + 1]; c = g.faces[3 * f + 2];
                ok = (v != a && v != b && v != c);
            }
            if (ok && do_loc) {
                if (in_csr_adj(g.csr_adj_off, g.csr_adj_nbr, v, a) ||
                    in_csr_adj(g.csr_adj_off, g.csr_adj_nbr, v, b) ||
                    in_csr_adj(g.csr_adj_off, g.csr_adj_nbr, v, c)) {
                    ok = false;
                }
            }
            if (ok && do_flt) {
                if (g.vt_use_adj8 && (in_adj8(a, g.vt_adj8, v) || in_adj8(b, g.vt_adj8, v) || in_adj8(c, g.vt_adj8, v))) {
                    ok = false;
                } else if (g.vt_has_res && is_bloom_csr_filtered(v, f, g.vt_b0, g.vt_b1, g.vt_fo, g.vt_fc)) {
                    ok = false;
                }
            }
            if (ok && !raw_bkt && (do_bkt || do_cull)) {
                float d2 = point_tri_sq(ld_f3(g.x, v), ld_f3(g.x, a), ld_f3(g.x, b), ld_f3(g.x, c));
                if (do_cull && !(d2 < g.r2)) ok = false;
                else if (do_bkt) bkt_out = dist_bucket16(d2, g.radius);
            }
            if (ok) {
                keep = true;
                v_out = v;
                f_out = f;
            }
        } else if (i < total) {
            uint32_t j = i - n_raw;
            int v = g.loc_vt_v[j], f = g.loc_vt_f[j];
            int a = g.faces[3 * f + 0], b = g.faces[3 * f + 1], c = g.faces[3 * f + 2];
            float d2 = point_tri_sq(ld_f3(g.x, v), ld_f3(g.x, a), ld_f3(g.x, b), ld_f3(g.x, c));
            if (d2 < g.r2) {
                keep = true;
                v_out = v;
                f_out = f;
                bkt_out = do_bkt ? dist_bucket16(d2, g.radius) : 0u;
            }
        }

        warp_block_emit(keep, v_out, f_out, bkt_out, g.scalars + 4, s_bcnt, g.vt_osrc, g.vt_odst, g.cap_vt);
    }
    __syncthreads();
    if (tid < 16u && s_bcnt[tid] > 0) {
        atomicAdd(g.scalars + 8 + (int)tid, s_bcnt[tid]);
    }
}

__global__ void fcd_bridge_ee(PostConvertArgs g) {
    __shared__ int s_bcnt[16];
    const uint32_t tid = threadIdx.x;
    if (tid < 16u) s_bcnt[tid] = 0;
    __syncthreads();

    const bool do_flt = (g.flags & FCD_MODE_FILTER) != 0u;
    const bool do_loc = (g.flags & FCD_MODE_LOCAL_1RING) != 0u;
    const bool do_bkt = (g.flags & FCD_MODE_BUCKET16) != 0u;
    const bool do_cull = (g.flags & FCD_MODE_EXACT_DIST_CULL) != 0u;
    const bool do_dedup = (g.flags & FCD_MODE_EE_DEDUP) != 0u;
    const bool raw_bkt = (g.flags & FCD_MODE_RAW_PACKED_BKT16) != 0u;
    const uint32_t gen_val = do_dedup ? g.dedup_gen[0] : 0u;

    const uint32_t n_raw = min(g.raw_counts[1], g.max_raw_ee);
    const uint32_t n_loc = do_loc ? g.n_loc_ee : 0u;
    const uint32_t total = n_raw + n_loc;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t base = blockIdx.x * blockDim.x; base < total; base += stride) {
        const uint32_t i = base + tid;
        bool keep = false;
        int lo_out = 0, hi_out = 0;
        uint32_t bkt_out = 0u;

        if (i < n_raw) {
            int a = g.fcd2nedo[(int)g.raw_ee_0[i]];
            uint32_t raw_e1 = g.raw_ee_1[i];
            int b = g.fcd2nedo[(int)(raw_bkt ? (raw_e1 & 0x0FFFFFFFu) : raw_e1)];
            if (raw_bkt && do_bkt) bkt_out = raw_e1 >> 28u;
            if (a >= 0 && b >= 0 && a != b) {
                int lo = min(a, b), hi = max(a, b);
                bool ok = !(g.ee_src_split >= 0 && lo >= g.ee_src_split && hi >= g.ee_dst_split);
                int p = 0, q = 0, r = 0, s = 0;
                if (ok) {
                    p = g.edges[2 * lo + 0]; q = g.edges[2 * lo + 1];
                    r = g.edges[2 * hi + 0]; s = g.edges[2 * hi + 1];
                    ok = (p != r && p != s && q != r && q != s);
                }
                if (ok && do_loc) {
                    if (in_csr_adj(g.csr_adj_off, g.csr_adj_nbr, p, r) ||
                        in_csr_adj(g.csr_adj_off, g.csr_adj_nbr, p, s) ||
                        in_csr_adj(g.csr_adj_off, g.csr_adj_nbr, q, r) ||
                        in_csr_adj(g.csr_adj_off, g.csr_adj_nbr, q, s)) {
                        ok = false;
                    }
                }
                if (ok && do_flt) {
                    if (g.ee_use_adj8 && (in_adj8(r, g.ee_adj8, p) || in_adj8(s, g.ee_adj8, p) ||
                                          in_adj8(r, g.ee_adj8, q) || in_adj8(s, g.ee_adj8, q))) {
                        ok = false;
                    } else if (g.ee_has_res && is_bloom_csr_filtered(lo, hi, g.ee_b0, g.ee_b1, g.ee_fo, g.ee_fc)) {
                        ok = false;
                    }
                }
                if (ok && do_dedup) {
                    unsigned long long key = (unsigned long long)lo * (unsigned long long)g.ne + (unsigned long long)hi;
                    ok = dedup_insert_once(g.dedup_table, g.dedup_mask, gen_val, key);
                }
                if (ok && !raw_bkt && (do_bkt || do_cull)) {
                    float d2 = seg_seg_sq(ld_f3(g.x, p), ld_f3(g.x, q), ld_f3(g.x, r), ld_f3(g.x, s), g.eps);
                    if (do_cull && !(d2 < g.r2)) ok = false;
                    else if (do_bkt) bkt_out = dist_bucket16(d2, g.radius);
                }
                if (ok) {
                    keep = true;
                    lo_out = lo;
                    hi_out = hi;
                }
            }
        } else if (i < total) {
            uint32_t j = i - n_raw;
            int lo = g.loc_ee_a[j], hi = g.loc_ee_b[j];
            int p = g.edges[2 * lo + 0], q = g.edges[2 * lo + 1];
            int r = g.edges[2 * hi + 0], s = g.edges[2 * hi + 1];
            float d2 = seg_seg_sq(ld_f3(g.x, p), ld_f3(g.x, q), ld_f3(g.x, r), ld_f3(g.x, s), g.eps);
            if (d2 < g.r2) {
                keep = true;
                lo_out = lo;
                hi_out = hi;
                bkt_out = do_bkt ? dist_bucket16(d2, g.radius) : 0u;
            }
        }

        warp_block_emit(keep, lo_out, hi_out, bkt_out, g.scalars + 5, s_bcnt, g.ee_osrc, g.ee_odst, g.cap_ee);
    }
    __syncthreads();
    if (tid < 16u && s_bcnt[tid] > 0) {
        atomicAdd(g.scalars + 24 + (int)tid, s_bcnt[tid]);
    }
}

__global__ void fcd_bridge_summary(PostConvertArgs g) {
    long long vt_out = (long long)g.scalars[4];
    long long ee_out = (long long)g.scalars[5];
    bool raw_vt_ovf = (g.raw_counts[0] > g.max_raw_vt);
    bool raw_ee_ovf = (g.raw_counts[1] > g.max_raw_ee);
    if (raw_vt_ovf) g.scalars[2] = (int)min(g.raw_counts[0], 0x7FFFFFFFu);
    if (raw_ee_ovf) g.scalars[3] = (int)min(g.raw_counts[1], 0x7FFFFFFFu);
    bool vt_ovf = raw_vt_ovf || (vt_out > (long long)g.cap_vt);
    bool ee_ovf = raw_ee_ovf || (ee_out > (long long)g.cap_ee);
    long long vt_need = max(vt_out, raw_vt_ovf ? (long long)g.raw_counts[0] : 0LL);
    long long ee_need = max(ee_out, raw_ee_ovf ? (long long)g.raw_counts[1] : 0LL);
    g.summary[0] = vt_ovf ? vt_need : vt_out;
    g.summary[1] = vt_ovf ? vt_need : vt_out;
    g.summary[2] = ee_ovf ? ee_need : ee_out;
    g.summary[3] = ee_ovf ? ee_need : ee_out;
}

// ============================================================================
// Directed-VT Body-Collision Pseudonormal & ContactPlanes Kernels
// ============================================================================

__device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
    int* addr_as_i = (int*)addr;
    int old = *addr_as_i, assumed;
    while (val < __int_as_float(old)) {
        assumed = old;
        old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
        if (assumed == old) break;
    }
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* addr_as_i = (int*)addr;
    int old = *addr_as_i, assumed;
    while (val > __int_as_float(old)) {
        assumed = old;
        old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
        if (assumed == old) break;
    }
}

__global__ void fcd_body_reset_kernel(
    float* __restrict__ bounds_lo, float* __restrict__ bounds_hi, int n_comp
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_comp) {
        bounds_lo[i * 3 + 0] = 1.0e30f;
        bounds_lo[i * 3 + 1] = 1.0e30f;
        bounds_lo[i * 3 + 2] = 1.0e30f;
        bounds_hi[i * 3 + 0] = -1.0e30f;
        bounds_hi[i * 3 + 1] = -1.0e30f;
        bounds_hi[i * 3 + 2] = -1.0e30f;
    }
}

__device__ __forceinline__ float fast_acosf(float x) {
    float negate = float(x < 0.0f);
    x = fabsf(x);
    float ret = -0.0187293f;
    ret = fmaf(ret, x, 0.0742610f);
    ret = fmaf(ret, x, -0.2121144f);
    ret = fmaf(ret, x, 1.5707288f);
    ret = ret * sqrtf(fmaxf(0.0f, 1.0f - x));
    ret = ret - 2.0f * negate * ret;
    return fmaf(negate, 3.14159265358979323846f, ret);
}

__global__ void fcd_body_accum_faces_kernel(
    const float* __restrict__ body_next,
    const int* __restrict__ faces,
    const int* __restrict__ face_comp,
    int n_faces,
    float* __restrict__ face_norm,
    float* __restrict__ face_ang,
    float* __restrict__ bounds_lo,
    float* __restrict__ bounds_hi
) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int comp = -1;
    float lox = 1.0e30f, loy = 1.0e30f, loz = 1.0e30f;
    float hix = -1.0e30f, hiy = -1.0e30f, hiz = -1.0e30f;

    if (f < n_faces) {
        int a = faces[3 * f + 0], b = faces[3 * f + 1], c = faces[3 * f + 2];
        float3 pa = ld_f3(body_next, a);
        float3 pb = ld_f3(body_next, b);
        float3 pc = ld_f3(body_next, c);

        comp = face_comp[f];
        lox = fminf(pa.x, fminf(pb.x, pc.x));
        loy = fminf(pa.y, fminf(pb.y, pc.y));
        loz = fminf(pa.z, fminf(pb.z, pc.z));
        hix = fmaxf(pa.x, fmaxf(pb.x, pc.x));
        hiy = fmaxf(pa.y, fmaxf(pb.y, pc.y));
        hiz = fmaxf(pa.z, fmaxf(pb.z, pc.z));

        float3 e_ab = sub3(pb, pa);
        float3 e_ac = sub3(pc, pa);
        float3 e_bc = sub3(pc, pb);
        float3 n_raw = cross3(e_ab, e_ac);
        float n_sq = dot3(n_raw, n_raw);
        float3 fn = (n_sq > 1.0e-24f)
            ? make_float3(n_raw.x * rsqrtf(n_sq), n_raw.y * rsqrtf(n_sq), n_raw.z * rsqrtf(n_sq))
            : make_float3(0.0f, 1.0f, 0.0f);
        face_norm[3 * f + 0] = fn.x;
        face_norm[3 * f + 1] = fn.y;
        face_norm[3 * f + 2] = fn.z;

        float inv_ab = rsqrtf(fmaxf(dot3(e_ab, e_ab), 1.0e-20f));
        float inv_ac = rsqrtf(fmaxf(dot3(e_ac, e_ac), 1.0e-20f));
        float inv_bc = rsqrtf(fmaxf(dot3(e_bc, e_bc), 1.0e-20f));
        float cos_a = fminf(1.0f, fmaxf(-1.0f, dot3(e_ab, e_ac) * (inv_ab * inv_ac)));
        float cos_b = fminf(1.0f, fmaxf(-1.0f, -dot3(e_ab, e_bc) * (inv_ab * inv_bc)));
        float ang_a = fast_acosf(cos_a);
        float ang_b = fast_acosf(cos_b);
        float ang_c = fmaxf(0.0f, 3.14159265358979323846f - ang_a - ang_b);
        face_ang[3 * f + 0] = ang_a;
        face_ang[3 * f + 1] = ang_b;
        face_ang[3 * f + 2] = ang_c;
    }

    int c0 = __shfl_sync(0xFFFFFFFFu, comp, 0);
    bool same_comp = (__all_sync(0xFFFFFFFFu, comp == c0) != 0) && (c0 >= 0);
    if (same_comp) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lox = fminf(lox, __shfl_xor_sync(0xFFFFFFFFu, lox, off));
            loy = fminf(loy, __shfl_xor_sync(0xFFFFFFFFu, loy, off));
            loz = fminf(loz, __shfl_xor_sync(0xFFFFFFFFu, loz, off));
            hix = fmaxf(hix, __shfl_xor_sync(0xFFFFFFFFu, hix, off));
            hiy = fmaxf(hiy, __shfl_xor_sync(0xFFFFFFFFu, hiy, off));
            hiz = fmaxf(hiz, __shfl_xor_sync(0xFFFFFFFFu, hiz, off));
        }
        if (lane == 0) {
            atomicMinFloat(bounds_lo + c0 * 3 + 0, lox);
            atomicMinFloat(bounds_lo + c0 * 3 + 1, loy);
            atomicMinFloat(bounds_lo + c0 * 3 + 2, loz);
            atomicMaxFloat(bounds_hi + c0 * 3 + 0, hix);
            atomicMaxFloat(bounds_hi + c0 * 3 + 1, hiy);
            atomicMaxFloat(bounds_hi + c0 * 3 + 2, hiz);
        }
    } else if (comp >= 0) {
        atomicMinFloat(bounds_lo + comp * 3 + 0, lox);
        atomicMinFloat(bounds_lo + comp * 3 + 1, loy);
        atomicMinFloat(bounds_lo + comp * 3 + 2, loz);
        atomicMaxFloat(bounds_hi + comp * 3 + 0, hix);
        atomicMaxFloat(bounds_hi + comp * 3 + 1, hiy);
        atomicMaxFloat(bounds_hi + comp * 3 + 2, hiz);
    }
}

__global__ void fcd_body_gather_pnorm_kernel(
    const int* __restrict__ active_verts,
    const int* __restrict__ vert_inc_off,
    const int* __restrict__ vert_inc_fslot,
    int n_active_verts,
    const float* __restrict__ face_norm,
    const float* __restrict__ face_ang,
    float* __restrict__ vert_pnorm
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_active_verts) return;
    int v = active_verts[idx];
    int lo = vert_inc_off[idx];
    int hi = vert_inc_off[idx + 1];
    float nx = 0.0f, ny = 0.0f, nz = 0.0f;
    for (int k = lo; k < hi; ++k) {
        int fslot = vert_inc_fslot[k];
        int f = fslot >> 2;
        int c = fslot & 3;
        float w = __ldg(face_ang + 3 * f + c);
        float3 fn = ld_f3(face_norm, f);
        nx = fmaf(w, fn.x, nx);
        ny = fmaf(w, fn.y, ny);
        nz = fmaf(w, fn.z, nz);
    }
    vert_pnorm[3 * v + 0] = nx;
    vert_pnorm[3 * v + 1] = ny;
    vert_pnorm[3 * v + 2] = nz;
}

__global__ void fcd_body_active_mask_kernel(
    const float* __restrict__ candidate,
    int n_queries,
    const float* __restrict__ bounds_lo,
    const float* __restrict__ bounds_hi,
    int comp,
    float cull_radius,
    uint8_t* __restrict__ active_mask
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_queries) return;
    float3 pt = ld_f3(candidate, i);
    float lox = bounds_lo[comp * 3 + 0] - cull_radius;
    float loy = bounds_lo[comp * 3 + 1] - cull_radius;
    float loz = bounds_lo[comp * 3 + 2] - cull_radius;
    float hix = bounds_hi[comp * 3 + 0] + cull_radius;
    float hiy = bounds_hi[comp * 3 + 1] + cull_radius;
    float hiz = bounds_hi[comp * 3 + 2] + cull_radius;
    bool inside = (pt.x >= lox && pt.x <= hix &&
                   pt.y >= loy && pt.y <= hiy &&
                   pt.z >= loz && pt.z <= hiz);
    active_mask[i] = inside ? 1u : 0u;
}

__device__ __forceinline__ void tri_closest_voronoi(
    float3 p, float3 a, float3 b, float3 c,
    float3& out_closest, float3& out_bary, int& out_region
) {
    float3 ab = sub3(b, a);
    float3 ac = sub3(c, a);
    float3 ap = sub3(p, a);
    float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        out_closest = a; out_bary = make_float3(1.0f, 0.0f, 0.0f); out_region = 0; return;
    }
    float3 bp = sub3(p, b);
    float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        out_closest = b; out_bary = make_float3(0.0f, 1.0f, 0.0f); out_region = 1; return;
    }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = (d1 - d3 != 0.0f) ? (d1 / (d1 - d3)) : 0.0f;
        out_closest = make_float3(fmaf(v, ab.x, a.x), fmaf(v, ab.y, a.y), fmaf(v, ab.z, a.z));
        out_bary = make_float3(1.0f - v, v, 0.0f);
        out_region = 3;
        return;
    }
    float3 cp = sub3(p, c);
    float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        out_closest = c; out_bary = make_float3(0.0f, 0.0f, 1.0f); out_region = 2; return;
    }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = (d2 - d6 != 0.0f) ? (d2 / (d2 - d6)) : 0.0f;
        out_closest = make_float3(fmaf(w, ac.x, a.x), fmaf(w, ac.y, a.y), fmaf(w, ac.z, a.z));
        out_bary = make_float3(1.0f - w, 0.0f, w);
        out_region = 5;
        return;
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float den = (d4 - d3) + (d5 - d6);
        float w = (den != 0.0f) ? ((d4 - d3) / den) : 0.0f;
        float3 bc = sub3(c, b);
        out_closest = make_float3(fmaf(w, bc.x, b.x), fmaf(w, bc.y, b.y), fmaf(w, bc.z, b.z));
        out_bary = make_float3(0.0f, 1.0f - w, w);
        out_region = 4;
        return;
    }
    float denom = va + vb + vc;
    if (denom > 1.0e-20f) {
        float inv = 1.0f / denom;
        float v = vb * inv;
        float w = vc * inv;
        float u = 1.0f - v - w;
        out_closest = make_float3(u * a.x + v * b.x + w * c.x,
                                  u * a.y + v * b.y + w * c.y,
                                  u * a.z + v * b.z + w * c.z);
        out_bary = make_float3(u, v, w);
        out_region = 6;
        return;
    }
    out_closest = a; out_bary = make_float3(1.0f, 0.0f, 0.0f); out_region = 0;
}

__global__ void fcd_body_planes_kernel(
    const float* __restrict__ candidate,
    const float* __restrict__ body_current,
    const float* __restrict__ body_next,
    const int* __restrict__ faces,
    const int* __restrict__ face_adj3,
    const float* __restrict__ face_norm,
    const float* __restrict__ vert_pnorm,
    const int32_t* __restrict__ nearest_face,
    int face_offset,
    int n_queries,
    int comp,
    int n_comp,
    float* __restrict__ out_points,
    float* __restrict__ out_motion,
    float* __restrict__ out_normals
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_queries) return;
    int out_idx = (i * n_comp + comp) * 3;
    float3 pt = ld_f3(candidate, i);
    int f_local = nearest_face[i];
    if (f_local < 0) {
        out_points[out_idx + 0] = pt.x;
        out_points[out_idx + 1] = pt.y - 1.0e8f;
        out_points[out_idx + 2] = pt.z;
        out_motion[out_idx + 0] = 0.0f;
        out_motion[out_idx + 1] = 0.0f;
        out_motion[out_idx + 2] = 0.0f;
        out_normals[out_idx + 0] = 0.0f;
        out_normals[out_idx + 1] = 1.0f;
        out_normals[out_idx + 2] = 0.0f;
        return;
    }

    int f = face_offset + f_local;
    int a = faces[3 * f + 0], b = faces[3 * f + 1], c = faces[3 * f + 2];
    float3 pa = ld_f3(body_next, a), pb = ld_f3(body_next, b), pc = ld_f3(body_next, c);
    float3 ca = ld_f3(body_current, a), cb = ld_f3(body_current, b), cc = ld_f3(body_current, c);

    float3 closest, bary;
    int region;
    tri_closest_voronoi(pt, pa, pb, pc, closest, bary, region);

    out_points[out_idx + 0] = closest.x;
    out_points[out_idx + 1] = closest.y;
    out_points[out_idx + 2] = closest.z;

    out_motion[out_idx + 0] = (pa.x - ca.x) * bary.x + (pb.x - cb.x) * bary.y + (pc.x - cc.x) * bary.z;
    out_motion[out_idx + 1] = (pa.y - ca.y) * bary.x + (pb.y - cb.y) * bary.y + (pc.y - cc.y) * bary.z;
    out_motion[out_idx + 2] = (pa.z - ca.z) * bary.x + (pb.z - cb.z) * bary.y + (pc.z - cc.z) * bary.z;

    float3 rel = sub3(pt, closest);
    float len = sqrtf(dot3(rel, rel));
    float3 fn = ld_f3(face_norm, f);
    if (len > 1.0e-7f) {
        float3 pn = fn;
        if (region == 0) pn = ld_f3(vert_pnorm, a);
        else if (region == 1) pn = ld_f3(vert_pnorm, b);
        else if (region == 2) pn = ld_f3(vert_pnorm, c);
        else if (region >= 3 && region <= 5) {
            int adj = face_adj3[3 * f + (region - 3)];
            if (adj >= 0) {
                float3 an = ld_f3(face_norm, adj);
                pn = make_float3(fn.x + an.x, fn.y + an.y, fn.z + an.z);
            }
        }
        float sign = (dot3(rel, pn) >= 0.0f) ? 1.0f : -1.0f;
        float inv_l = sign / len;
        out_normals[out_idx + 0] = rel.x * inv_l;
        out_normals[out_idx + 1] = rel.y * inv_l;
        out_normals[out_idx + 2] = rel.z * inv_l;
    } else {
        out_normals[out_idx + 0] = fn.x;
        out_normals[out_idx + 1] = fn.y;
        out_normals[out_idx + 2] = fn.z;
    }
}

} // namespace

extern "C" {

__attribute__((visibility("default")))
int32_t nedo_fcd_post_convert(
    const float* x,
    const uint32_t* raw_counts,
    const uint32_t* raw_vt_v,
    const uint32_t* raw_vt_f,
    const uint32_t* raw_ee_0,
    const uint32_t* raw_ee_1,
    uint32_t max_raw_vt,
    uint32_t max_raw_ee,
    const int* faces,
    const int* edges,
    const int* fcd2nedo,
    uint32_t ne,
    const int* vt_adj8,
    int vt_use_adj8,
    int vt_has_res,
    const uint64_t* vt_b0,
    const uint64_t* vt_b1,
    const int* vt_fo,
    const int* vt_fc,
    int vt_src_split,
    int vt_dst_split,
    const int* ee_adj8,
    int ee_use_adj8,
    int ee_has_res,
    const uint64_t* ee_b0,
    const uint64_t* ee_b1,
    const int* ee_fo,
    const int* ee_fc,
    int ee_src_split,
    int ee_dst_split,
    const int* csr_adj_off,
    const int* csr_adj_nbr,
    const int* loc_vt_v,
    const int* loc_vt_f,
    uint32_t n_loc_vt,
    const int* loc_ee_a,
    const int* loc_ee_b,
    uint32_t n_loc_ee,
    float radius,
    float eps,
    uint32_t flags,
    unsigned long long* dedup_table,
    uint32_t dedup_mask,
    uint32_t* dedup_gen,
    int* vt_osrc,
    int* vt_odst,
    int* ee_osrc,
    int* ee_odst,
    uint32_t cap_vt,
    uint32_t cap_ee,
    int* scalars,
    long long* summary,
    void* stream_ptr
) {
    if (ne >= (1u << (KEY_BITS / 2)) || (dedup_mask & (dedup_mask + 1u)) != 0u) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    PostConvertArgs g{
        x, raw_counts, raw_vt_v, raw_vt_f, raw_ee_0, raw_ee_1, max_raw_vt, max_raw_ee,
        faces, edges, fcd2nedo, ne,
        reinterpret_cast<const int4*>(vt_adj8), vt_use_adj8, vt_has_res, vt_b0, vt_b1, vt_fo, vt_fc, vt_src_split, vt_dst_split,
        reinterpret_cast<const int4*>(ee_adj8), ee_use_adj8, ee_has_res, ee_b0, ee_b1, ee_fo, ee_fc, ee_src_split, ee_dst_split,
        csr_adj_off, csr_adj_nbr, loc_vt_v, loc_vt_f, n_loc_vt, loc_ee_a, loc_ee_b, n_loc_ee,
        radius, radius * radius, eps, flags,
        dedup_table, dedup_mask, dedup_gen,
        vt_osrc, vt_odst, ee_osrc, ee_odst, cap_vt, cap_ee, scalars, summary
    };
    fcd_bridge_reset<<<1, 64, 0, stream>>>(g);
    uint32_t n_vt_threads = max_raw_vt + (((flags & FCD_MODE_LOCAL_1RING) != 0u) ? n_loc_vt : 0u);
    uint32_t n_ee_threads = max_raw_ee + (((flags & FCD_MODE_LOCAL_1RING) != 0u) ? n_loc_ee : 0u);
    if (n_vt_threads > 0u) {
        uint32_t vt_blocks = min((n_vt_threads + 255u) / 256u, 1024u);
        fcd_bridge_vt<<<vt_blocks, 256, 0, stream>>>(g);
    }
    if (n_ee_threads > 0u) {
        uint32_t ee_blocks = min((n_ee_threads + 255u) / 256u, 1024u);
        fcd_bridge_ee<<<ee_blocks, 256, 0, stream>>>(g);
    }
    fcd_bridge_summary<<<1, 1, 0, stream>>>(g);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

__attribute__((visibility("default")))
int32_t nedo_fcd_body_update_geom(
    const float* body_next,
    const int* faces,
    const int* face_comp,
    int n_faces,
    int n_comp,
    const int* active_verts,
    const int* vert_inc_off,
    const int* vert_inc_fslot,
    int n_active_verts,
    float* face_norm,
    float* face_ang,
    float* vert_pnorm,
    float* bounds_lo,
    float* bounds_hi,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (n_comp > 0) {
        fcd_body_reset_kernel<<<(n_comp + 63) / 64, 64, 0, stream>>>(
            bounds_lo, bounds_hi, n_comp
        );
    }
    if (n_faces > 0) {
        fcd_body_accum_faces_kernel<<<(n_faces + 255) / 256, 256, 0, stream>>>(
            body_next, faces, face_comp, n_faces, face_norm, face_ang, bounds_lo, bounds_hi
        );
    }
    if (n_active_verts > 0) {
        fcd_body_gather_pnorm_kernel<<<(n_active_verts + 255) / 256, 256, 0, stream>>>(
            active_verts, vert_inc_off, vert_inc_fslot, n_active_verts,
            face_norm, face_ang, vert_pnorm
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

__attribute__((visibility("default")))
int32_t nedo_fcd_body_make_mask(
    const float* candidate,
    int n_queries,
    const float* bounds_lo,
    const float* bounds_hi,
    int comp,
    float cull_radius,
    uint8_t* active_mask,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (n_queries > 0) {
        fcd_body_active_mask_kernel<<<(n_queries + 255) / 256, 256, 0, stream>>>(
            candidate, n_queries, bounds_lo, bounds_hi, comp, cull_radius, active_mask
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

__attribute__((visibility("default")))
int32_t nedo_fcd_body_planes_from_nearest(
    const float* candidate,
    const float* body_current,
    const float* body_next,
    const int* faces,
    const int* face_adj3,
    const float* face_norm,
    const float* vert_pnorm,
    const int32_t* nearest_face,
    int face_offset,
    int n_queries,
    int comp,
    int n_comp,
    float* out_points,
    float* out_motion,
    float* out_normals,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (n_queries > 0) {
        fcd_body_planes_kernel<<<(n_queries + 255) / 256, 256, 0, stream>>>(
            candidate, body_current, body_next, faces, face_adj3, face_norm, vert_pnorm,
            nearest_face, face_offset, n_queries, comp, n_comp,
            out_points, out_motion, out_normals
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

} // extern "C"
