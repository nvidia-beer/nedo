"""Fused 4-stage Triton inference pipeline for LearnedOptimizer(width=96, depth=1).

Pipeline per solver iteration (batch size 1):
1. fused_reduce: mask pinned gradients and compute partial peak/square statistics for free-vertex RMS.
2. fused_encode: build normalized 9-channel node features, run input_encoder (9->96->96) + norm1.
3. fused_update: gather self-loop + predicated neighbor mean, run graph block (projection + norm2 +
                 96->384->96 GELU MLP with unit-stride contiguous weight tiles) + output_norm,
                 accumulate fixed-point mean pool, and compute direction head.
4. fused_finish: run scale_head on pooled features, update log_scale, and emit update and/or
                 fused proposal = current + update directly.
"""
import numpy as np
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from ..state import History

WIDTH = 96
TINY = tl.constexpr(1.1754943508222875e-38)
INV_SQRT2 = tl.constexpr(0.7071067811865476)
POOL_SCALE = tl.constexpr(4294967296.0)  # 2**32 fixed-point for deterministic atomic_add
SQ_SCALE = tl.constexpr(1073741824.0)    # 2**30 fixed-point for deterministic per-component RMS
MIN_LOG_SCALE = tl.constexpr(-20.0)


@triton.jit
def _tile(W, k0, K: tl.constexpr, N: tl.constexpr):
    k = k0 + tl.arange(0, K)
    n = tl.arange(0, N)
    return tl.load(W + k[:, None] * N + n[None, :])


@triton.jit
def _linear_tile(xa, xb, W_TILE, B, n0, N: tl.constexpr):
    acc = tl.dot(xa, _tile(W_TILE, 0, 64, N), out_dtype=tl.float32)
    acc = tl.dot(xb, _tile(W_TILE, 64, 32, N), acc, out_dtype=tl.float32)
    return acc + tl.load(B + n0 + tl.arange(0, N))[None, :]


@triton.jit
def _normalize(a, b, EPS: tl.constexpr):
    mean = (tl.sum(a, 1) + tl.sum(b, 1)) * (1.0 / 96.0)
    a = a - mean[:, None]
    b = b - mean[:, None]
    variance = (tl.sum(a * a, 1) + tl.sum(b * b, 1)) * (1.0 / 96.0)
    scale = 1.0 / tl.sqrt(variance + EPS)
    return a * scale[:, None], b * scale[:, None]


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + libdevice.erf(x * INV_SQRT2))


@triton.jit
def fused_reduce(G, PIN, RAW, STAT, POOL, N, PARTS: tl.constexpr, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 4)
    valid = rows < N
    mask = valid[:, None] & (col < 3)[None, :]
    at = rows[:, None] * 3 + col[None, :]
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    raw = tl.where(free[:, None], tl.load(G + at, mask, 0.0), 0.0)
    tl.store(RAW + at, raw, mask)
    peak = tl.max(tl.max(tl.abs(raw), 1), 0)
    scaled = raw / tl.where(peak > 0, peak, 1.0)
    tl.store(STAT + pid, peak)
    tl.store(STAT + PARTS + pid, tl.sum(tl.sum(scaled * scaled, 1), 0))
    tl.store(STAT + 2 * PARTS + pid, tl.sum(free.to(tl.float32), 0))
    if pid == 0:
        tl.store(POOL + tl.arange(0, 128), tl.zeros((128,), tl.int64))


@triton.jit
def fused_encode(RAW, LG, LU, LS, PIN, STAT, W1A, W1B, B1, W2A, W2B, B2, GAMMA, BETA, H0, V, N, NPARTS,
                 PARTS: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr):
    part = tl.arange(0, PARTS)
    peaks = tl.load(STAT + part, part < NPARTS, 0.0)
    squares = tl.load(STAT + PARTS + part, part < NPARTS, 0.0)
    free = tl.load(STAT + 2 * PARTS + part, part < NPARTS, 0.0)
    peak = tl.max(peaks, 0)
    ratio = peaks / tl.where(peak > 0, peak, 1.0)
    mean_square = tl.sum(squares * ratio * ratio, 0) / tl.maximum(3.0 * tl.sum(free, 0), 1.0)
    rms = tl.maximum(peak * tl.sqrt(tl.maximum(mean_square, TINY)), TINY)

    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.arange(0, 16)
    valid = (rows < N)[:, None]
    at = rows[:, None] * 3 + col[None, :]
    is_update = (col >= 6) & (col < 9)
    x = tl.load(RAW + at, valid & (col < 3)[None, :], 0.0)
    x += tl.load(LG + at - 3, valid & ((col >= 3) & (col < 6))[None, :], 0.0)
    x += tl.load(LU + at - 6, valid & is_update[None, :], 0.0)
    pinned = tl.load(PIN + rows, rows < N, 1) != 0
    x = tl.where(pinned[:, None] & (col >= 3)[None, :], 0.0, x)
    step = tl.maximum(tl.exp(tl.load(LS + col - 6, is_update, 0.0)), TINY)
    x = x / tl.where(col < 6, rms, step)[None, :]
    dtype = W1A.dtype.element_ty
    f = (10.0 * libdevice.tanh(x * 0.1)).to(dtype)

    xa = _silu(tl.dot(f, _tile(W1A, 0, 16, 64), out_dtype=tl.float32) + tl.load(B1 + tl.arange(0, 64))[None, :]).to(dtype)
    xb = _silu(tl.dot(f, _tile(W1B, 0, 16, 32), out_dtype=tl.float32) + tl.load(B1 + 64 + tl.arange(0, 32))[None, :]).to(dtype)
    ha = _linear_tile(xa, xb, W2A, B2, 0, 64)
    hb = _linear_tile(xa, xb, W2B, B2, 64, 32)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    tl.store(H0 + rows[:, None] * 96 + ca[None, :], ha.to(H0.dtype.element_ty))
    tl.store(H0 + rows[:, None] * 96 + cb[None, :], hb.to(H0.dtype.element_ty))
    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA + ca)[None, :] + tl.load(BETA + ca)[None, :]
    hb = hb * tl.load(GAMMA + cb)[None, :] + tl.load(BETA + cb)[None, :]
    tl.store(V + rows[:, None] * 96 + ca[None, :], ha.to(V.dtype.element_ty))
    tl.store(V + rows[:, None] * 96 + cb[None, :], hb.to(V.dtype.element_ty))


@triton.jit
def fused_update(V, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, SELF_W, H0, PA, PB, BP, W3, B3, W4A, W4B, B4,
                 D1A, D1B, BD1, D2, BD2, POOL, DIRECTION, N,
                 PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr, UNIT_SELF: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W3.dtype.element_ty
    keep = (rows < N)[:, None]

    if UNIT_SELF:
        ma = tl.load(V + rows[:, None] * 96 + ca[None, :], mask=keep, other=0.0).to(tl.float32)
        mb = tl.load(V + rows[:, None] * 96 + cb[None, :], mask=keep, other=0.0).to(tl.float32)
    else:
        sw = tl.load(SELF_W + rows)[:, None]
        ma = tl.load(V + rows[:, None] * 96 + ca[None, :], mask=keep, other=0.0).to(tl.float32) * sw
        mb = tl.load(V + rows[:, None] * 96 + cb[None, :], mask=keep, other=0.0).to(tl.float32) * sw

    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        source = tl.load(NEIGHBORS + slot * PADDED + rows)
        valid_src = (source < N)[:, None]
        ma += tl.load(V + source[:, None] * 96 + ca[None, :], mask=valid_src, other=0.0).to(tl.float32)
        mb += tl.load(V + source[:, None] * 96 + cb[None, :], mask=valid_src, other=0.0).to(tl.float32)

    inverse = tl.load(INV_DEGREE + rows)[:, None]
    ma *= inverse
    mb *= inverse
    ra = tl.load(H0 + rows[:, None] * 96 + ca[None, :]).to(tl.float32)
    rb = tl.load(H0 + rows[:, None] * 96 + cb[None, :]).to(tl.float32)
    pa = ma.to(dtype)
    pb = mb.to(dtype)
    ra += _linear_tile(pa, pb, PA, BP, 0, 64)
    rb += _linear_tile(pa, pb, PB, BP, 64, 32)
    xa, xb = _normalize(ra, rb, EPS)
    xa = xa.to(dtype)
    xb = xb.to(dtype)

    ha = ra + tl.load(B4 + ca)[None, :]
    hb = rb + tl.load(B4 + cb)[None, :]
    for chunk in range(6):
        t = _gelu(_linear_tile(xa, xb, W3 + chunk * 6144, B3, chunk * 64, 64)).to(dtype)
        ha = tl.dot(t, _tile(W4A + chunk * 4096, 0, 64, 64), ha, out_dtype=tl.float32)
        hb = tl.dot(t, _tile(W4B + chunk * 2048, 0, 64, 32), hb, out_dtype=tl.float32)

    ha, hb = _normalize(ha, hb, EPS)
    tl.atomic_add(POOL + ca, (tl.sum(tl.where(keep, ha, 0.0), 0) * POOL_SCALE).to(tl.int64))
    tl.atomic_add(POOL + cb, (tl.sum(tl.where(keep, hb, 0.0), 0) * POOL_SCALE).to(tl.int64))
    xa = ha.to(dtype)
    xb = hb.to(dtype)
    ua = _silu(_linear_tile(xa, xb, D1A, BD1, 0, 64)).to(dtype)
    ub = _silu(_linear_tile(xa, xb, D1B, BD1, 64, 32)).to(dtype)
    direction = libdevice.tanh(_linear_tile(ua, ub, D2, BD2, 0, 16))
    dcol = tl.arange(0, 16)
    tl.store(DIRECTION + rows[:, None] * 4 + dcol[None, :], direction, mask=(dcol < 4)[None, :])


@triton.jit
def fused_finish(POOL, DIRECTION, LS, S1, BS1, S2, BS2, UPDATE, LS_NEW, CURRENT, PROPOSAL, N,
                 ROWS: tl.constexpr, WRITE_UPDATE: tl.constexpr, WRITE_PROPOSAL: tl.constexpr):
    k = tl.arange(0, 128)
    pooled = tl.load(POOL + k).to(tl.float32) * (1.0 / POOL_SCALE) / N
    y = _silu(tl.sum(pooled[:, None] * tl.load(S1 + k[:, None] * 128 + k[None, :]), 0) + tl.load(BS1 + k))
    col = tl.arange(0, 4)
    z = tl.sum(y[:, None] * tl.load(S2 + k[:, None] * 4 + col[None, :]), 0) + tl.load(BS2 + col)
    log_scale = tl.maximum(tl.load(LS + col, col < 3, 0.0) + (2.0 * libdevice.tanh(z * 0.5) - 1.0), MIN_LOG_SCALE)
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(LS_NEW + col, log_scale, col < 3)
    rows = pid * ROWS + tl.arange(0, ROWS)
    mask = (rows < N)[:, None] & (col < 3)[None, :]
    direction = tl.load(DIRECTION + rows[:, None] * 4 + col[None, :], mask, 0.0)
    upd = tl.exp(log_scale)[None, :] * direction
    at = rows[:, None] * 3 + col[None, :]
    if WRITE_UPDATE:
        tl.store(UPDATE + at, upd, mask)
    if WRITE_PROPOSAL:
        cur = tl.load(CURRENT + at, mask, 0.0)
        tl.store(PROPOSAL + at, cur + upd, mask)


@triton.jit
def fused_zero_comp(PEAK_I32, SQ_I64, FREE_I32, POOL):
    cid = tl.program_id(0)
    tl.store(PEAK_I32 + cid, 0)
    tl.store(SQ_I64 + cid, tl.cast(0, tl.int64))
    tl.store(FREE_I32 + cid, 0)
    tl.store(POOL + cid * 128 + tl.arange(0, 128), tl.zeros((128,), tl.int64))


@triton.jit
def fused_reduce_peak_comp(G, PIN, COMP, RBLOCK_N, RBLOCK_C, RBLOCK_STRIDE,
                           RAW, PEAK_I32, FREE_I32, N, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 4)
    valid = rows < N
    mask = valid[:, None] & (col < 3)[None, :]
    at = rows[:, None] * 3 + col[None, :]
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    raw = tl.where(free[:, None], tl.load(G + at, mask, 0.0), 0.0)
    tl.store(RAW + at, raw, mask)
    row_peak = tl.max(tl.abs(raw), 1)
    comp = tl.load(COMP + rows, valid, 0)
    n_c = tl.load(RBLOCK_N + pid)
    for slot in range(n_c):
        c = tl.load(RBLOCK_C + pid * RBLOCK_STRIDE + slot)
        in_c = valid & (comp == c)
        c_peak = tl.max(tl.where(in_c, row_peak, 0.0), 0)
        tl.atomic_max(PEAK_I32 + c, c_peak.to(tl.int32, bitcast=True))
        c_free = tl.sum((in_c & free).to(tl.int32), 0)
        tl.atomic_add(FREE_I32 + c, c_free)


@triton.jit
def fused_reduce_sq_comp(RAW, COMP, RBLOCK_N, RBLOCK_C, RBLOCK_STRIDE,
                         PEAK_I32, SQ_I64, N, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 4)
    valid = rows < N
    mask = valid[:, None] & (col < 3)[None, :]
    at = rows[:, None] * 3 + col[None, :]
    raw = tl.load(RAW + at, mask, 0.0)
    comp = tl.load(COMP + rows, valid, 0)
    peak = tl.load(PEAK_I32 + comp, valid, 0).to(tl.float32, bitcast=True)
    scaled = raw / tl.where(peak > 0.0, peak, 1.0)[:, None]
    row_sq = tl.sum(scaled * scaled, 1)
    n_c = tl.load(RBLOCK_N + pid)
    for slot in range(n_c):
        c = tl.load(RBLOCK_C + pid * RBLOCK_STRIDE + slot)
        in_c = valid & (comp == c)
        c_sq = tl.sum(tl.where(in_c, row_sq, 0.0), 0)
        tl.atomic_add(SQ_I64 + c, (c_sq * SQ_SCALE).to(tl.int64))


@triton.jit
def fused_rms_comp(PEAK_I32, SQ_I64, FREE_I32, RMS, C, BC: tl.constexpr):
    cid = tl.program_id(0) * BC + tl.arange(0, BC)
    valid = cid < C
    peak = tl.load(PEAK_I32 + cid, valid, 0).to(tl.float32, bitcast=True)
    sq = tl.load(SQ_I64 + cid, valid, 0).to(tl.float32) * (1.0 / SQ_SCALE)
    free = tl.load(FREE_I32 + cid, valid, 0).to(tl.float32)
    mean_sq = sq / tl.maximum(3.0 * free, 1.0)
    rms = tl.maximum(peak * tl.sqrt(tl.maximum(mean_sq, TINY)), TINY)
    tl.store(RMS + cid, rms, valid)


@triton.jit
def fused_encode_comp(RAW, LG, LU, LS, PIN, COMP, RMS, W1A, W1B, B1, W2A, W2B, B2, GAMMA, BETA, H0, V, N,
                      BM: tl.constexpr, EPS: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.arange(0, 16)
    valid_row = rows < N
    valid = valid_row[:, None]
    at = rows[:, None] * 3 + col[None, :]
    is_update = (col >= 6) & (col < 9)
    x = tl.load(RAW + at, valid & (col < 3)[None, :], 0.0)
    x += tl.load(LG + at - 3, valid & ((col >= 3) & (col < 6))[None, :], 0.0)
    x += tl.load(LU + at - 6, valid & is_update[None, :], 0.0)
    pinned = tl.load(PIN + rows, valid_row, 1) != 0
    x = tl.where(pinned[:, None] & (col >= 3)[None, :], 0.0, x)
    comp = tl.load(COMP + rows, valid_row, 0)
    rms = tl.load(RMS + comp, valid_row, 1.0)
    ls_at = comp[:, None] * 3 + (col - 6)[None, :]
    step = tl.maximum(tl.exp(tl.load(LS + ls_at, valid & is_update[None, :], 0.0)), TINY)
    x = x / tl.where((col < 6)[None, :], rms[:, None], step)
    dtype = W1A.dtype.element_ty
    f = (10.0 * libdevice.tanh(x * 0.1)).to(dtype)

    xa = _silu(tl.dot(f, _tile(W1A, 0, 16, 64), out_dtype=tl.float32) + tl.load(B1 + tl.arange(0, 64))[None, :]).to(dtype)
    xb = _silu(tl.dot(f, _tile(W1B, 0, 16, 32), out_dtype=tl.float32) + tl.load(B1 + 64 + tl.arange(0, 32))[None, :]).to(dtype)
    ha = _linear_tile(xa, xb, W2A, B2, 0, 64)
    hb = _linear_tile(xa, xb, W2B, B2, 64, 32)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    tl.store(H0 + rows[:, None] * 96 + ca[None, :], ha.to(H0.dtype.element_ty))
    tl.store(H0 + rows[:, None] * 96 + cb[None, :], hb.to(H0.dtype.element_ty))
    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA + ca)[None, :] + tl.load(BETA + ca)[None, :]
    hb = hb * tl.load(GAMMA + cb)[None, :] + tl.load(BETA + cb)[None, :]
    tl.store(V + rows[:, None] * 96 + ca[None, :], ha.to(V.dtype.element_ty))
    tl.store(V + rows[:, None] * 96 + cb[None, :], hb.to(V.dtype.element_ty))


@triton.jit
def fused_update_comp(V, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, SELF_W, H0, PA, PB, BP, W3, B3, W4A, W4B, B4,
                      D1A, D1B, BD1, D2, BD2, COMP, UBLOCK_N, UBLOCK_C, UBLOCK_STRIDE, POOL, DIRECTION, N,
                      PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr, UNIT_SELF: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W3.dtype.element_ty
    valid_row = rows < N
    keep = valid_row[:, None]

    if UNIT_SELF:
        ma = tl.load(V + rows[:, None] * 96 + ca[None, :], mask=keep, other=0.0).to(tl.float32)
        mb = tl.load(V + rows[:, None] * 96 + cb[None, :], mask=keep, other=0.0).to(tl.float32)
    else:
        sw = tl.load(SELF_W + rows)[:, None]
        ma = tl.load(V + rows[:, None] * 96 + ca[None, :], mask=keep, other=0.0).to(tl.float32) * sw
        mb = tl.load(V + rows[:, None] * 96 + cb[None, :], mask=keep, other=0.0).to(tl.float32) * sw

    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        source = tl.load(NEIGHBORS + slot * PADDED + rows)
        valid_src = (source < N)[:, None]
        ma += tl.load(V + source[:, None] * 96 + ca[None, :], mask=valid_src, other=0.0).to(tl.float32)
        mb += tl.load(V + source[:, None] * 96 + cb[None, :], mask=valid_src, other=0.0).to(tl.float32)

    inverse = tl.load(INV_DEGREE + rows)[:, None]
    ma *= inverse
    mb *= inverse
    ra = tl.load(H0 + rows[:, None] * 96 + ca[None, :]).to(tl.float32)
    rb = tl.load(H0 + rows[:, None] * 96 + cb[None, :]).to(tl.float32)
    pa = ma.to(dtype)
    pb = mb.to(dtype)
    ra += _linear_tile(pa, pb, PA, BP, 0, 64)
    rb += _linear_tile(pa, pb, PB, BP, 64, 32)
    xa, xb = _normalize(ra, rb, EPS)
    xa = xa.to(dtype)
    xb = xb.to(dtype)

    ha = ra + tl.load(B4 + ca)[None, :]
    hb = rb + tl.load(B4 + cb)[None, :]
    for chunk in range(6):
        t = _gelu(_linear_tile(xa, xb, W3 + chunk * 6144, B3, chunk * 64, 64)).to(dtype)
        ha = tl.dot(t, _tile(W4A + chunk * 4096, 0, 64, 64), ha, out_dtype=tl.float32)
        hb = tl.dot(t, _tile(W4B + chunk * 2048, 0, 64, 32), hb, out_dtype=tl.float32)

    ha, hb = _normalize(ha, hb, EPS)
    comp = tl.load(COMP + rows, mask=valid_row, other=0)
    n_c = tl.load(UBLOCK_N + pid)
    for slot in range(n_c):
        c = tl.load(UBLOCK_C + pid * UBLOCK_STRIDE + slot)
        cmask = keep & (comp == c)[:, None]
        tl.atomic_add(POOL + c * 128 + ca, (tl.sum(tl.where(cmask, ha, 0.0), 0) * POOL_SCALE).to(tl.int64))
        tl.atomic_add(POOL + c * 128 + cb, (tl.sum(tl.where(cmask, hb, 0.0), 0) * POOL_SCALE).to(tl.int64))
    xa = ha.to(dtype)
    xb = hb.to(dtype)
    ua = _silu(_linear_tile(xa, xb, D1A, BD1, 0, 64)).to(dtype)
    ub = _silu(_linear_tile(xa, xb, D1B, BD1, 64, 32)).to(dtype)
    direction = libdevice.tanh(_linear_tile(ua, ub, D2, BD2, 0, 16))
    dcol = tl.arange(0, 16)
    tl.store(DIRECTION + rows[:, None] * 4 + dcol[None, :], direction, mask=(dcol < 4)[None, :])


@triton.jit
def fused_scale_comp(POOL, COMP_LEN, LS, S1, BS1, S2, BS2, LS_NEW, EXP_SCALE):
    cid = tl.program_id(0)
    k = tl.arange(0, 128)
    comp_n = tl.load(COMP_LEN + cid)
    pooled = tl.load(POOL + cid * 128 + k).to(tl.float32) * (1.0 / POOL_SCALE) / comp_n
    y = _silu(tl.sum(pooled[:, None] * tl.load(S1 + k[:, None] * 128 + k[None, :]), 0) + tl.load(BS1 + k))
    col = tl.arange(0, 4)
    z = tl.sum(y[:, None] * tl.load(S2 + k[:, None] * 4 + col[None, :]), 0) + tl.load(BS2 + col)
    log_scale = tl.maximum(
        tl.load(LS + cid * 3 + col, col < 3, 0.0) + (2.0 * libdevice.tanh(z * 0.5) - 1.0),
        MIN_LOG_SCALE,
    )
    tl.store(LS_NEW + cid * 3 + col, log_scale, col < 3)
    tl.store(EXP_SCALE + cid * 4 + col, tl.exp(log_scale), col < 3)


@triton.jit
def fused_apply_comp(COMP, EXP_SCALE, DIRECTION, UPDATE, CURRENT, PROPOSAL, N,
                     ROWS: tl.constexpr, WRITE_UPDATE: tl.constexpr, WRITE_PROPOSAL: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 4)
    valid = rows < N
    mask = valid[:, None] & (col < 3)[None, :]
    comp = tl.load(COMP + rows, valid, 0)
    scale = tl.load(EXP_SCALE + comp[:, None] * 4 + col[None, :], mask, 0.0)
    direction = tl.load(DIRECTION + rows[:, None] * 4 + col[None, :], mask, 0.0)
    upd = scale * direction
    at = rows[:, None] * 3 + col[None, :]
    if WRITE_UPDATE:
        tl.store(UPDATE + at, upd, mask)
    if WRITE_PROPOSAL:
        cur = tl.load(CURRENT + at, mask, 0.0)
        tl.store(PROPOSAL + at, cur + upd, mask)


def _block_component_table(comp_ids_cpu: np.ndarray, vertices: int, block: int, device: torch.device):
    n_blocks = triton.cdiv(vertices, block)
    uniq_list = [np.unique(comp_ids_cpu[b * block:min((b + 1) * block, vertices)]) for b in range(n_blocks)]
    max_k = max((len(u) for u in uniq_list), default=1)
    n_comps = np.array([len(u) for u in uniq_list], dtype=np.int32)
    table = np.zeros((n_blocks, max_k), dtype=np.int32)
    for b, u in enumerate(uniq_list):
        table[b, :len(u)] = u
    return (
        torch.as_tensor(n_comps, dtype=torch.int32, device=device),
        torch.as_tensor(table, dtype=torch.int32, device=device).contiguous(),
        max_k,
    )


def _pack_weight(linear, device, *, columns=None, rows=None, scale=None, out_dtype=torch.float16):
    w = linear.weight.detach().double().T
    if scale is not None:
        w = scale.detach().double()[:, None] * w
    out = torch.zeros(rows or w.shape[0], columns or w.shape[1], dtype=torch.float64, device=device)
    out[:w.shape[0], :w.shape[1]] = w
    return out.to(out_dtype).contiguous()


def _pack_bias(linear, device, *, size=None, norm=None):
    b = linear.bias.detach().double()
    if norm is not None:
        b = b + norm.bias.detach().double() @ linear.weight.detach().double().T
    out = torch.zeros(size or len(b), dtype=torch.float64, device=device)
    out[:len(b)] = b
    return out.float()


class FusedOptimizer:
    """Fused FP16 Triton inference kernel for LearnedOptimizer(width=96, depth=1)."""

    @staticmethod
    def supports(network) -> bool:
        return network.width == WIDTH and network.depth == 1

    def __init__(self, network, graph, vertices):
        device = graph.row_ptr.device
        if not self.supports(network):
            raise ValueError("fused inference requires width=96 and depth=1")
        block, warps = (32, 2) if vertices < 12000 else (64, 4)
        self.vertices = vertices
        self.block = block
        self.warps = warps
        padded = triton.cdiv(vertices, block) * block

        encoder = network.input_encoder
        block0 = network.blocks[0]
        mlp = block0.mlp
        direction = network.direction_head
        scale = network.scale_head
        norm1 = block0.norm1
        norm2 = block0.norm2
        out_norm = network.output_norm

        self.eps = norm1.eps
        w1 = _pack_weight(encoder[0], device, rows=16)
        self.w1_a = w1[:, :64].contiguous()
        self.w1_b = w1[:, 64:].contiguous()
        self.b1 = _pack_bias(encoder[0], device)

        w2 = _pack_weight(encoder[2], device)
        self.w2_a = w2[:, :64].contiguous()
        self.w2_b = w2[:, 64:].contiguous()
        self.b2 = _pack_bias(encoder[2], device)

        self.gamma = norm1.weight.detach().float().clone()
        self.beta = norm1.bias.detach().float().clone()

        p = _pack_weight(block0.projection, device)
        self.p_a = p[:, :64].contiguous()
        self.p_b = p[:, 64:].contiguous()
        self.bp = _pack_bias(block0.projection, device)

        w3 = _pack_weight(mlp[0], device, scale=norm2.weight)  # (96, 384)
        self.w3_tiles = w3.view(96, 6, 64).permute(1, 0, 2).contiguous()  # (6, 96, 64)
        self.b3 = _pack_bias(mlp[0], device, norm=norm2)

        w4 = _pack_weight(mlp[2], device)  # (384, 96)
        self.w4_a = w4[:, :64].contiguous().view(6, 64, 64).contiguous()
        self.w4_b = w4[:, 64:].contiguous().view(6, 64, 32).contiguous()
        self.b4 = _pack_bias(mlp[2], device)

        d1 = _pack_weight(direction[0], device, scale=out_norm.weight)
        self.d1_a = d1[:, :64].contiguous()
        self.d1_b = d1[:, 64:].contiguous()
        self.bd1 = _pack_bias(direction[0], device, norm=out_norm)
        self.d2 = _pack_weight(direction[2], device, columns=16)
        self.bd2 = _pack_bias(direction[2], device, size=16)

        self.s1 = _pack_weight(scale[0], device, columns=128, rows=128, scale=out_norm.weight, out_dtype=torch.float32)
        self.bs1 = _pack_bias(scale[0], device, size=128, norm=out_norm)
        self.s2 = _pack_weight(scale[2], device, columns=4, rows=128, out_dtype=torch.float32)
        self.bs2 = _pack_bias(scale[2], device, size=4)

        self.padded = padded
        counts = graph.row_ptr[1:] - graph.row_ptr[:-1]
        rows = torch.repeat_interleave(torch.arange(vertices, device=device), counts)
        nbrs = graph.neighbors.to(torch.int32)
        is_self = nbrs == rows.to(torch.int32)

        self.self_weight = torch.zeros(padded, dtype=torch.float32, device=device)
        if int(is_self.sum()) > 0:
            self_rows = rows[is_self]
            self.self_weight.scatter_add_(
                0, self_rows, torch.ones(len(self_rows), dtype=torch.float32, device=device),
            )
        self.unit_self = bool(vertices == 0 or (self.self_weight[:vertices] == 1.0).all())

        other_rows = rows[~is_self]
        other_nbrs = nbrs[~is_self]
        if len(other_rows) > 0:
            # Sort non-self neighbors within each row by vertex ID to maximize L1/L2 cache coalescing across slots.
            order = (other_rows.long() * max(vertices, 1) + other_nbrs.long()).argsort()
            other_rows = other_rows[order]
            other_nbrs = other_nbrs[order]
        other_counts = torch.bincount(other_rows, minlength=vertices) if len(other_rows) > 0 else torch.zeros(
            vertices, dtype=torch.long, device=device,
        )
        degree = max(int(other_counts.max()) if vertices else 0, 1)
        self.neighbors = torch.full((degree, padded), padded, dtype=torch.int32, device=device)
        if len(other_rows) > 0:
            other_ptr = torch.zeros(vertices + 1, dtype=torch.long, device=device)
            other_ptr[1:] = other_counts.cumsum(0)
            slots = torch.arange(len(other_rows), device=device) - other_ptr[other_rows]
            self.neighbors[slots, other_rows] = other_nbrs

        padded_counts = torch.zeros(padded, dtype=torch.int32, device=device)
        padded_counts[:vertices] = other_counts.to(torch.int32)
        self.block_degree = padded_counts.view(-1, block).amax(dim=1).contiguous()
        self.inverse_degree = torch.ones(padded, device=device)
        self.inverse_degree[:vertices] = 1.0 / counts.clamp_min(1)

        self.stat_rows = max(64, triton.next_power_of_2(triton.cdiv(vertices, 256)))
        self.parts = triton.cdiv(vertices, self.stat_rows)
        self.parts_padded = triton.next_power_of_2(self.parts)
        self.stat = torch.zeros(3 * self.parts_padded, device=device)
        self.h0 = torch.zeros(padded, WIDTH, dtype=torch.float16, device=device)
        self.v = torch.zeros(padded + 1, WIDTH, dtype=torch.float16, device=device)
        self.num_components = graph.num_components if graph.component_ids is not None else 1
        self.pool = torch.zeros(self.num_components * 128, dtype=torch.int64, device=device)
        self.direction = torch.zeros(padded, 4, device=device)

        if self.num_components > 1:
            comp_np = graph.component_ids.detach().cpu().numpy().astype(np.int32)
            self.comp_ids = torch.zeros(padded, dtype=torch.int32, device=device)
            self.comp_ids[:vertices] = graph.component_ids.to(torch.int32)
            self.comp_lengths = graph.component_lengths.to(dtype=torch.float32, device=device).clamp_min(1.0).contiguous()
            self.comp_stat_rows = 256
            self.comp_parts = triton.cdiv(vertices, self.comp_stat_rows)
            self.rblock_n, self.rblock_c, self.rblock_stride = _block_component_table(
                comp_np, vertices, self.comp_stat_rows, device,
            )
            self.ublock_n, self.ublock_c, self.ublock_stride = _block_component_table(
                comp_np, vertices, block, device,
            )
            c = self.num_components
            self.peak_i32 = torch.zeros(c, dtype=torch.int32, device=device)
            self.sq_i64 = torch.zeros(c, dtype=torch.int64, device=device)
            self.free_i32 = torch.zeros(c, dtype=torch.int32, device=device)
            self.comp_rms = torch.ones(c, dtype=torch.float32, device=device)
            self.exp_scale = torch.zeros((c, 4), dtype=torch.float32, device=device)

        # 2-slot ping-pong output buffers avoid per-iteration allocations while preventing eager History aliasing.
        self._ring_idx = 0
        self._raw_ring = (
            torch.empty((1, vertices, 3), dtype=torch.float32, device=device),
            torch.empty((1, vertices, 3), dtype=torch.float32, device=device),
        )
        self._upd_ring = (
            torch.empty((1, vertices, 3), dtype=torch.float32, device=device),
            torch.empty((1, vertices, 3), dtype=torch.float32, device=device),
        )
        self._ls_ring = (
            torch.empty((1, self.num_components, 3), dtype=torch.float32, device=device),
            torch.empty((1, self.num_components, 3), dtype=torch.float32, device=device),
        )

    def __call__(
        self,
        *,
        gradient,
        history,
        pinned,
        graph,
        current: torch.Tensor | None = None,
        proposal_out: torch.Tensor | None = None,
        write_update: bool = True,
    ):
        if gradient.shape[0] != 1:
            raise ValueError(f"fused inference requires batch size 1, got {gradient.shape[0]}")
        if history.log_scale.shape[1] != self.num_components:
            raise ValueError(
                f"history.log_scale has {history.log_scale.shape[1]} components, expected {self.num_components}"
            )
        n = self.vertices
        slot = self._ring_idx
        if not torch.cuda.is_current_stream_capturing():
            self._ring_idx = slot ^ 1
        raw = self._raw_ring[slot]
        update = self._upd_ring[slot]
        log_scale = self._ls_ring[slot]
        pinned_u8 = pinned.view(torch.uint8)
        write_prop = current is not None and proposal_out is not None
        cur_arg = current if write_prop else raw
        prop_arg = proposal_out if write_prop else update

        if self.num_components > 1:
            c = self.num_components
            fused_zero_comp[(c,)](self.peak_i32, self.sq_i64, self.free_i32, self.pool, num_warps=4)
            fused_reduce_peak_comp[(self.comp_parts,)](
                gradient, pinned_u8, self.comp_ids, self.rblock_n, self.rblock_c, self.rblock_stride,
                raw, self.peak_i32, self.free_i32, n, self.comp_stat_rows, num_warps=4,
            )
            fused_reduce_sq_comp[(self.comp_parts,)](
                raw, self.comp_ids, self.rblock_n, self.rblock_c, self.rblock_stride,
                self.peak_i32, self.sq_i64, n, self.comp_stat_rows, num_warps=4,
            )
            fused_rms_comp[(triton.cdiv(c, 64),)](
                self.peak_i32, self.sq_i64, self.free_i32, self.comp_rms, c, 64, num_warps=2,
            )
            fused_encode_comp[(triton.cdiv(n, self.block),)](
                raw, history.last_gradient, history.last_update, history.log_scale, pinned_u8,
                self.comp_ids, self.comp_rms,
                self.w1_a, self.w1_b, self.b1, self.w2_a, self.w2_b, self.b2,
                self.gamma, self.beta, self.h0, self.v, n,
                self.block, self.eps, num_warps=self.warps, num_stages=2,
            )
            fused_update_comp[(triton.cdiv(n, self.block),)](
                self.v, self.neighbors, self.block_degree, self.inverse_degree, self.self_weight,
                self.h0, self.p_a, self.p_b, self.bp,
                self.w3_tiles, self.b3, self.w4_a, self.w4_b, self.b4,
                self.d1_a, self.d1_b, self.bd1, self.d2, self.bd2,
                self.comp_ids, self.ublock_n, self.ublock_c, self.ublock_stride,
                self.pool, self.direction, n,
                self.padded, self.block, self.eps, self.unit_self,
                num_warps=self.warps, num_stages=2,
            )
            fused_scale_comp[(c,)](
                self.pool, self.comp_lengths, history.log_scale, self.s1, self.bs1, self.s2, self.bs2,
                log_scale, self.exp_scale, num_warps=4,
            )
            fused_apply_comp[(triton.cdiv(n, 512),)](
                self.comp_ids, self.exp_scale, self.direction, update, cur_arg, prop_arg, n,
                512, bool(write_update), bool(write_prop), num_warps=4,
            )
            return update, History(raw, update, log_scale)

        fused_reduce[(self.parts,)](
            gradient, pinned_u8, raw, self.stat, self.pool, n, self.parts_padded,
            self.stat_rows, num_warps=4,
        )
        fused_encode[(triton.cdiv(n, self.block),)](
            raw, history.last_gradient, history.last_update, history.log_scale, pinned_u8, self.stat,
            self.w1_a, self.w1_b, self.b1, self.w2_a, self.w2_b, self.b2,
            self.gamma, self.beta, self.h0, self.v, n, self.parts,
            self.parts_padded, self.block, self.eps, num_warps=self.warps, num_stages=2,
        )
        fused_update[(triton.cdiv(n, self.block),)](
            self.v, self.neighbors, self.block_degree, self.inverse_degree, self.self_weight,
            self.h0, self.p_a, self.p_b, self.bp,
            self.w3_tiles, self.b3, self.w4_a, self.w4_b, self.b4,
            self.d1_a, self.d1_b, self.bd1, self.d2, self.bd2,
            self.pool, self.direction, n,
            self.padded, self.block, self.eps, self.unit_self,
            num_warps=self.warps, num_stages=2,
        )
        fused_finish[(triton.cdiv(n, 512),)](
            self.pool, self.direction, history.log_scale, self.s1, self.bs1, self.s2, self.bs2,
            update, log_scale, cur_arg, prop_arg, n,
            512, bool(write_update), bool(write_prop), num_warps=4,
        )
        return update, History(raw, update, log_scale)
