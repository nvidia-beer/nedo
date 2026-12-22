"""Zero-copy FastCollisionCUDA (`libFastCollisionCUDA.so` + `libNedoFcdBridge.so`) engine for NeDO.

Implements the exact 4-method `CountingEngine` plug-in protocol used by `GridQuery`,
`IterationGraph`, `SurfaceDetector`, `_DeformableBodyGraph`, and `JointIterationGraph`:
  - `run(positions) -> summary (int64[4])`
  - `pairs(vt_total, ee_total) -> ContactPairs`
  - `copy_pairs_into(dst, status_wp, surface_ids_wp, bucket_ends_wp)`
  - `partition_joint_into(...)`

Native libraries (`libFastCollisionCUDA.so` and `libNedoFcdBridge.so`) are resolved from
`FCD_LIB_DIR`, `nedo/collision/lib/`, or the standard system dynamic linker path.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys

import numpy as np
import torch
import triton
import warp as wp

from ..state import ContactPairs
from ..warp_utils import from_torch, warp_stream
from .counting import (
    _k_bucket_prefix,
    _k_joint_count,
    _k_joint_prefix,
    _k_joint_scatter,
    _k_scatter_bucketed,
    _vertex_adj8,
    build_filter_tables,
)
from .topology import contact_filter_keys

FCD_BACKEND_MAP = {
    "st_knn": 0,
    "bvh8": 1,
    "grid_hash": 2,
    "meshlet": 3,
    "meshlet_knn": 3,
}

FCD_MODE_FILTER = 1 << 0
FCD_MODE_LOCAL_1RING = 1 << 1
FCD_MODE_BUCKET16 = 1 << 2
FCD_MODE_EXACT_DIST_CULL = 1 << 3
FCD_MODE_EE_DEDUP = 1 << 4
FCD_MODE_RAW_PACKED_BKT16 = 1 << 5


class _FcdConfigC(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_int32),
        ("query_radius", ctypes.c_float),
        ("max_vt_pairs", ctypes.c_uint32),
        ("max_ee_pairs", ctypes.c_uint32),
        ("hash_stride", ctypes.c_uint32),
        ("bvh_stride", ctypes.c_uint32),
        ("meshlet_high_recall", ctypes.c_uint32),
    ]


_LIB_CACHE: dict[str, tuple[ctypes.CDLL, ctypes.CDLL]] = {}


def _resolve_library_path(name: str, lib_dir: str | None) -> str:
    candidates = []
    if lib_dir:
        candidates.append(Path(lib_dir) / name)
    candidates.append(Path(__file__).resolve().parent / "lib" / name)
    for path in candidates:
        if path.exists():
            return str(path)
    return name


def _load_fcd_libraries() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    lib_dir = os.environ.get("FCD_LIB_DIR", "").strip() or None
    cache_key = lib_dir or "<default>"
    if cache_key in _LIB_CACHE:
        return _LIB_CACHE[cache_key]

    fcd_path = _resolve_library_path("libFastCollisionCUDA.so", lib_dir)
    bridge_path = _resolve_library_path("libNedoFcdBridge.so", lib_dir)
    try:
        lib_fcd = ctypes.CDLL(fcd_path, mode=ctypes.RTLD_GLOBAL)
        lib_bridge = ctypes.CDLL(bridge_path, mode=ctypes.RTLD_LOCAL)
    except OSError as exc:
        raise FileNotFoundError(
            "Unable to load FastCollisionCUDA shared libraries "
            f"({fcd_path}, {bridge_path}). Set FCD_LIB_DIR or place both .so files in nedo/collision/lib/."
        ) from exc

    lib_fcd.fcd_default_config.argtypes = [ctypes.c_int32, ctypes.c_float, ctypes.POINTER(_FcdConfigC)]
    lib_fcd.fcd_default_config.restype = None

    lib_fcd.fcd_cuda_set_device.argtypes = [ctypes.c_int32]
    lib_fcd.fcd_cuda_set_device.restype = ctypes.c_int32

    lib_fcd.fcd_create.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_FcdConfigC),
    ]
    lib_fcd.fcd_create.restype = ctypes.c_void_p

    lib_fcd.fcd_destroy.argtypes = [ctypes.c_void_p]
    lib_fcd.fcd_destroy.restype = None

    lib_fcd.fcd_reset.argtypes = [ctypes.c_void_p]
    lib_fcd.fcd_reset.restype = None

    if hasattr(lib_fcd, "fcd_set_split_vertex"):
        lib_fcd.fcd_set_split_vertex.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib_fcd.fcd_set_split_vertex.restype = None
    if hasattr(lib_fcd, "fcd_set_bvh_top_k"):
        lib_fcd.fcd_set_bvh_top_k.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib_fcd.fcd_set_bvh_top_k.restype = None
    if hasattr(lib_fcd, "fcd_set_pack_bucket16"):
        lib_fcd.fcd_set_pack_bucket16.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib_fcd.fcd_set_pack_bucket16.restype = None

    lib_fcd.fcd_get_pair_capacity.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib_fcd.fcd_get_pair_capacity.restype = None

    lib_fcd.fcd_edge_count.argtypes = [ctypes.c_void_p]
    lib_fcd.fcd_edge_count.restype = ctypes.c_uint32

    lib_fcd.fcd_get_edges.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib_fcd.fcd_get_edges.restype = None

    lib_fcd.fcd_cuda_encode_detect.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib_fcd.fcd_cuda_encode_detect.restype = ctypes.c_int32

    lib_bridge.nedo_fcd_post_convert.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # raw_counts
        ctypes.c_void_p, ctypes.c_void_p,  # raw_vt_v, raw_vt_f
        ctypes.c_void_p, ctypes.c_void_p,  # raw_ee_0, raw_ee_1
        ctypes.c_uint32, ctypes.c_uint32,  # max_raw_vt, max_raw_ee
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,  # faces, edges, fcd2nedo, ne
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p,  # csr_adj_off, csr_adj_nbr
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,  # loc_vt_v, loc_vt_f, n_loc_vt
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,  # loc_ee_a, loc_ee_b, n_loc_ee
        ctypes.c_float, ctypes.c_float, ctypes.c_uint32,    # radius, eps, flags
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,  # dedup_table, dedup_mask, dedup_gen
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # vt_osrc, vt_odst, ee_osrc, ee_odst
        ctypes.c_uint32, ctypes.c_uint32,                   # cap_vt, cap_ee
        ctypes.c_void_p, ctypes.c_void_p,                   # scalars, summary
        ctypes.c_void_p,                                    # stream
    ]
    lib_bridge.nedo_fcd_post_convert.restype = ctypes.c_int32

    _LIB_CACHE[cache_key] = (lib_fcd, lib_bridge)
    return lib_fcd, lib_bridge


def _build_full_vertex_csr(edges: torch.Tensor, n_verts: int) -> tuple[torch.Tensor, torch.Tensor]:
    device = edges.device
    if not len(edges) or not n_verts:
        return (
            torch.zeros(n_verts + 1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )
    e0, e1 = edges[:, 0].long(), edges[:, 1].long()
    u = torch.cat((e0, e1))
    v = torch.cat((e1, e0))
    order = (u * n_verts + v).argsort()
    u, v = u[order], v[order]
    uniq = torch.ones(len(u), dtype=torch.bool, device=device)
    if len(u) > 1:
        uniq[1:] = (u[1:] != u[:-1]) | (v[1:] != v[:-1])
    u, v = u[uniq], v[uniq]
    deg = torch.bincount(u, minlength=n_verts)
    off = torch.zeros(n_verts + 1, dtype=torch.int32, device=device)
    torch.cumsum(deg, 0, dtype=torch.int32, out=off[1:])
    return off, v.to(torch.int32).contiguous()


def _build_local_1ring_lists(
    faces: torch.Tensor,
    edges: torch.Tensor,
    n_verts: int,
    vt_filters: torch.Tensor,
    ee_filters: torch.Tensor,
    vt_splits: tuple[int, int],
    ee_splits: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute static 1-ring VT & canonical EE pairs that are NOT excluded by NeDO's filter."""
    device = faces.device
    empty = torch.zeros(1, dtype=torch.int32, device=device)
    nf, ne = len(faces), len(edges)
    if nf == 0 and ne == 0:
        return empty[:0], empty[:0], empty[:0], empty[:0]

    vt_r2, ee_r2 = contact_filter_keys(faces, edges, n_verts, 2)

    # 1) VT 1-ring valid candidates: in rings=2, not 0-ring, not in vt_filters, not body-body
    loc_vt_v, loc_vt_f = empty[:0], empty[:0]
    if vt_r2.numel() and nf > 0:
        v = vt_r2 // nf
        f = vt_r2 % nf
        keep = (v[:, None] != faces[f]).all(dim=1)
        if vt_splits[0] >= 0:
            keep &= ~((v >= vt_splits[0]) & (f >= vt_splits[1]))
        cand_keys = vt_r2[keep]
        if cand_keys.numel() and vt_filters.numel():
            flt_s = vt_filters.long().sort().values
            idx = torch.searchsorted(flt_s, cand_keys)
            in_flt = (idx < len(flt_s)) & (flt_s[idx.clamp_max(max(len(flt_s) - 1, 0))] == cand_keys)
            cand_keys = cand_keys[~in_flt]
        loc_vt_v = (cand_keys // nf).to(torch.int32).contiguous()
        loc_vt_f = (cand_keys % nf).to(torch.int32).contiguous()

    # 2) EE 1-ring valid candidates: canonical lo < hi in rings=2, not sharing endpoint, not in ee_filters
    loc_ee_a, loc_ee_b = empty[:0], empty[:0]
    if ee_r2.numel() and ne > 0:
        ea = ee_r2 // ne
        eb = ee_r2 % ne
        keep = ea < eb
        ea, eb = ea[keep], eb[keep]
        if ea.numel():
            p, q = edges[ea].unbind(1)
            r, s = edges[eb].unbind(1)
            no_shared = (p != r) & (p != s) & (q != r) & (q != s)
            if ee_splits[0] >= 0:
                no_shared &= ~((ea >= ee_splits[0]) & (eb >= ee_splits[1]))
            ea, eb = ea[no_shared], eb[no_shared]
            cand_keys = ea * ne + eb
            if cand_keys.numel() and ee_filters.numel():
                flt_s = ee_filters.long().sort().values
                idx = torch.searchsorted(flt_s, cand_keys)
                in_flt = (idx < len(flt_s)) & (flt_s[idx.clamp_max(max(len(flt_s) - 1, 0))] == cand_keys)
                ea = ea[~in_flt]
                eb = eb[~in_flt]
            loc_ee_a = ea.to(torch.int32).contiguous()
            loc_ee_b = eb.to(torch.int32).contiguous()

    return loc_vt_v, loc_vt_f, loc_ee_a, loc_ee_b


class _FcdHandleOwner:
    """Reference-counted owner for a single `fcd_create` detector handle shared across `GridQuery` rebuilds."""

    def __init__(self, lib_fcd: ctypes.CDLL, handle: int | None, device: torch.device):
        self.lib_fcd = lib_fcd
        self.handle = handle
        self.device = device

    def __del__(self):
        if sys is None or getattr(sys, "meta_path", None) is None:
            return
        h = getattr(self, "handle", None)
        if h:
            self.handle = None
            try:
                torch.cuda.synchronize(self.device)
                self.lib_fcd.fcd_destroy(h)
            except Exception:
                pass


class FcdEngine:
    """GPU-resident FastCollisionCUDA engine compatible with NeDO `GridQuery` & `IterationGraph`."""

    def __init__(
        self,
        rest_positions: torch.Tensor,
        positions: torch.Tensor,
        faces: torch.Tensor,
        edges: torch.Tensor,
        vt_filters: torch.Tensor,
        ee_filters: torch.Tensor,
        radius: float,
        epsilon: float,
        capacities: tuple[int, int],
        filter_rings: int = 2,
        cloth_counts: tuple[int, int, int] | None = None,
        cached_aux: tuple | None = None,
        is_volumetric_surface: bool = False,
        temporal_stride: int = 2,
    ):
        wp.init()
        self._lib_fcd, self._lib_bridge = _load_fcd_libraries()
        self.device = positions.device
        dev_idx = 0 if self.device.index is None else int(self.device.index)
        self._lib_fcd.fcd_cuda_set_device(dev_idx)

        self.radius = float(radius)
        self.epsilon = float(epsilon)
        self.V = len(positions)
        self.faces = faces.int().contiguous()
        self.edges = edges.int().contiguous()
        self.nf = len(self.faces)
        self.ne = len(self.edges)
        self.vt_splits = (-1, -1) if cloth_counts is None else (cloth_counts[0], cloth_counts[1])
        self.ee_splits = (-1, -1) if cloth_counts is None else (cloth_counts[2], cloth_counts[2])

        is_coupled_joint = cloth_counts is not None
        # Three-domain geometric dispatch:
        #   1) 3D volumetric solid boundaries (`SurfaceDetector`) -> BVH8 (Top-16)
        #   2) Coupled multi-domain cloth+body (`cloth_counts != None`) -> Split-BVH8 (all-pairs)
        #   3) 2D manifold cloth shells (`Detector`) -> ST-kNN (Top-8, hash_stride=2)
        backend_name = "bvh8" if (is_volumetric_surface or is_coupled_joint) else "st_knn"
        self.active_backend = backend_name
        self.is_coupled_joint = is_coupled_joint
        backend_id = FCD_BACKEND_MAP[backend_name]
        cfg = _FcdConfigC()
        self._lib_fcd.fcd_default_config(backend_id, ctypes.c_float(self.radius), ctypes.byref(cfg))

        if backend_name == "st_knn":
            cfg.hash_stride = max(int(temporal_stride), 1)
            cfg.max_vt_pairs = max(self.V * 8, 1024)
            cfg.max_ee_pairs = max(self.ne * 8, 1024)
        elif is_coupled_joint:
            cfg.bvh_stride = 1
            cfg.max_vt_pairs = max(8_388_608, self.V * 32)
            cfg.max_ee_pairs = max(16_777_216, self.ne * 32)
        else:
            cfg.bvh_stride = 1

        raw_bufs = None
        if cached_aux is not None:
            (
                self._handle_owner,
                self.max_raw_vt,
                self.max_raw_ee,
                self.fcd2nedo,
                self.vt_flt,
                self.ee_flt,
                self.csr_off,
                self.csr_nbr,
                self.loc_lists,
                raw_bufs,
            ) = cached_aux
            self._handle = self._handle_owner.handle
            if self._handle:
                self._lib_fcd.fcd_reset(self._handle)
        else:
            handle = None
            if self.V > 0 and self.nf > 0:
                rest_np = np.ascontiguousarray(rest_positions.detach().cpu().float().numpy())
                faces_np = np.ascontiguousarray(self.faces.detach().cpu().numpy().astype(np.uint32))
                handle = self._lib_fcd.fcd_create(
                    rest_np.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_uint32(self.V),
                    faces_np.ctypes.data_as(ctypes.c_void_p),
                    ctypes.c_uint32(self.nf),
                    ctypes.byref(cfg),
                )
                if not handle:
                    raise RuntimeError(f"fcd_create failed for V={self.V}, F={self.nf}, backend={backend_name}")

                c_max_vt = ctypes.c_uint32(0)
                c_max_ee = ctypes.c_uint32(0)
                self._lib_fcd.fcd_get_pair_capacity(handle, ctypes.byref(c_max_vt), ctypes.byref(c_max_ee))
                self.max_raw_vt = max(int(c_max_vt.value), 1)
                self.max_raw_ee = max(int(c_max_ee.value), 1)

                n_fcd_edges = int(self._lib_fcd.fcd_edge_count(handle))
                fcd_edges_np = np.empty((max(n_fcd_edges, 1), 2), dtype=np.uint32)
                if n_fcd_edges > 0:
                    self._lib_fcd.fcd_get_edges(handle, fcd_edges_np.ctypes.data_as(ctypes.c_void_p))
                    fe_t = torch.from_numpy(fcd_edges_np[:n_fcd_edges].astype(np.int64)).to(self.device)
                    fu = torch.minimum(fe_t[:, 0], fe_t[:, 1])
                    fv = torch.maximum(fe_t[:, 0], fe_t[:, 1])
                    f_keys = fu * self.V + fv

                    ne_l = self.edges.long()
                    nu = torch.minimum(ne_l[:, 0], ne_l[:, 1])
                    nv = torch.maximum(ne_l[:, 0], ne_l[:, 1])
                    n_keys = nu * self.V + nv
                    n_order = n_keys.argsort()
                    n_sorted = n_keys[n_order]
                    pos_idx = torch.searchsorted(n_sorted, f_keys).clamp_max(max(len(n_sorted) - 1, 0))
                    matched = n_sorted[pos_idx] == f_keys
                    mapped = torch.where(matched, n_order[pos_idx], torch.full_like(pos_idx, -1))
                    self.fcd2nedo = mapped.to(torch.int32).contiguous()
                else:
                    self.fcd2nedo = torch.zeros(1, dtype=torch.int32, device=self.device)
            else:
                self.max_raw_vt = 1
                self.max_raw_ee = 1
                self.fcd2nedo = torch.zeros(1, dtype=torch.int32, device=self.device)

            self._handle_owner = _FcdHandleOwner(self._lib_fcd, handle, self.device)
            self._handle = handle

            shared_adj8 = _vertex_adj8(self.edges, self.V) if (vt_filters.numel() or ee_filters.numel()) else None
            self.vt_flt = build_filter_tables(
                "vt", self.faces, self.edges, vt_filters, self.V, self.V, shared_adj8, self.vt_splits,
            )
            self.ee_flt = build_filter_tables(
                "ee", self.edges, self.edges, ee_filters, self.V, self.ne, shared_adj8, self.ee_splits,
            )
            self.csr_off, self.csr_nbr = _build_full_vertex_csr(self.edges, self.V)
            if filter_rings <= 1:
                self.loc_lists = _build_local_1ring_lists(
                    self.faces, self.edges, self.V, vt_filters, ee_filters, self.vt_splits, self.ee_splits,
                )
            else:
                e0 = torch.zeros(0, dtype=torch.int32, device=self.device)
                self.loc_lists = (e0, e0, e0, e0)

        # Configure exact topological filter + 16-bucket partitioning (+ in-register Bkt16 prepacking)
        if self._handle and is_coupled_joint:
            if hasattr(self._lib_fcd, "fcd_set_split_vertex"):
                self._lib_fcd.fcd_set_split_vertex(self._handle, ctypes.c_uint32(int(cloth_counts[0])))
            if hasattr(self._lib_fcd, "fcd_set_bvh_top_k"):
                self._lib_fcd.fcd_set_bvh_top_k(self._handle, ctypes.c_int32(0))
        flags = FCD_MODE_FILTER | FCD_MODE_BUCKET16
        if len(self.loc_lists[0]) or len(self.loc_lists[2]):
            flags |= FCD_MODE_LOCAL_1RING
        if is_coupled_joint:
            flags |= FCD_MODE_RAW_PACKED_BKT16
        elif int(os.environ.get("FCD_EE_BOTH_SIDES", "0")) != 0:
            flags |= FCD_MODE_EE_DEDUP
        if self._handle and hasattr(self._lib_fcd, "fcd_set_pack_bucket16"):
            self._lib_fcd.fcd_set_pack_bucket16(self._handle, 1)
            flags |= FCD_MODE_RAW_PACKED_BKT16
        self.flags = flags

        loc_vt_v, loc_vt_f, loc_ee_a, loc_ee_b = self.loc_lists
        n_loc_vt = len(loc_vt_v)
        n_loc_ee = len(loc_ee_a)

        vt_cap_in, ee_cap_in = capacities
        if is_coupled_joint:
            self.vt_cap = max(vt_cap_in, 524288)
            self.ee_cap = max(ee_cap_in, 1048576)
            self.max_raw_vt = max(self.max_raw_vt, self.vt_cap + 1048576)
            self.max_raw_ee = max(self.max_raw_ee, self.ee_cap + 2097152)
        else:
            self.vt_cap = max(vt_cap_in, self.max_raw_vt + n_loc_vt + 1024, 65536)
            self.ee_cap = max(ee_cap_in, self.max_raw_ee + n_loc_ee + 1024, 131072)
        self.cand_cap = max(self.vt_cap, self.ee_cap)

        if raw_bufs is not None and len(raw_bufs[0]) == self.max_raw_vt and len(raw_bufs[2]) == self.max_raw_ee:
            self.raw_vt_v, self.raw_vt_f, self.raw_ee_0, self.raw_ee_1 = raw_bufs
        else:
            self.raw_vt_v = torch.empty(self.max_raw_vt, dtype=torch.int32, device=self.device)
            self.raw_vt_f = torch.empty(self.max_raw_vt, dtype=torch.int32, device=self.device)
            self.raw_ee_0 = torch.empty(self.max_raw_ee, dtype=torch.int32, device=self.device)
            self.raw_ee_1 = torch.empty(self.max_raw_ee, dtype=torch.int32, device=self.device)
        self.raw_counts = torch.zeros(2, dtype=torch.int32, device=self.device)

        # Generation-stamped hash table for O(1) lock-free symmetric EE deduplication (size >= 4x max EE when active)
        min_tbl = max(4 * (self.max_raw_ee + n_loc_ee), 4096) if (self.flags & FCD_MODE_EE_DEDUP) else 4096
        tbl_pow2 = 1 << (min_tbl - 1).bit_length()
        self.dedup_mask = tbl_pow2 - 1
        self.dedup_table = torch.zeros(tbl_pow2, dtype=torch.int64, device=self.device)
        self.dedup_gen = torch.zeros(1, dtype=torch.int32, device=self.device)

        self.vt_osrc = torch.empty(self.vt_cap, dtype=torch.int32, device=self.device)
        self.vt_odst = torch.empty(self.vt_cap, dtype=torch.int32, device=self.device)
        self.ee_osrc = torch.empty(self.ee_cap, dtype=torch.int32, device=self.device)
        self.ee_odst = torch.empty(self.ee_cap, dtype=torch.int32, device=self.device)

        self.scalars = torch.zeros(40, dtype=torch.int32, device=self.device)
        self.bcur = torch.zeros(32, dtype=torch.int32, device=self.device)
        self.summary = torch.zeros(4, dtype=torch.int64, device=self.device)
        self._empty_i32 = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._bucket_ends_tmp = torch.zeros(32, dtype=torch.int32, device=self.device)
        self._jbcnt = torch.zeros(96, dtype=torch.int32, device=self.device)
        self._jbcur = torch.zeros(96, dtype=torch.int32, device=self.device)

        sm_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.narrow_threads = max(sm_count * 6 * 256, 256)

    def get_cached_aux(self) -> tuple:
        return (
            self._handle_owner,
            self.max_raw_vt,
            self.max_raw_ee,
            self.fcd2nedo,
            self.vt_flt,
            self.ee_flt,
            self.csr_off,
            self.csr_nbr,
            self.loc_lists,
            (self.raw_vt_v, self.raw_vt_f, self.raw_ee_0, self.raw_ee_1),
        )

    def _ptr(self, t: torch.Tensor) -> ctypes.c_void_p:
        if t.numel() == 0:
            return ctypes.c_void_p(self._empty_i32.data_ptr())
        return ctypes.c_void_p(t.data_ptr())

    def run(self, positions: torch.Tensor) -> torch.Tensor:
        if not self._handle or self.V == 0 or self.nf == 0:
            self.summary.zero_()
            return self.summary

        cuda_stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self._lib_fcd.fcd_cuda_encode_detect(
            self._handle,
            self._ptr(positions),
            ctypes.c_float(self.radius),
            self._ptr(self.raw_vt_v),
            self._ptr(self.raw_vt_f),
            self._ptr(self.raw_ee_0),
            self._ptr(self.raw_ee_1),
            self._ptr(self.raw_counts),
            ctypes.c_uint32(self.max_raw_vt),
            ctypes.c_uint32(self.max_raw_ee),
            cuda_stream,
        )
        if rc < 0:
            raise RuntimeError(f"fcd_cuda_encode_detect failed with code {rc}")

        va8, vua, vhr, vb0, vb1, vfo, vfc = self.vt_flt
        ea8, eua, ehr, eb0, eb1, efo, efc = self.ee_flt
        loc_vt_v, loc_vt_f, loc_ee_a, loc_ee_b = self.loc_lists

        rc2 = self._lib_bridge.nedo_fcd_post_convert(
            self._ptr(positions),
            self._ptr(self.raw_counts),
            self._ptr(self.raw_vt_v),
            self._ptr(self.raw_vt_f),
            self._ptr(self.raw_ee_0),
            self._ptr(self.raw_ee_1),
            ctypes.c_uint32(self.max_raw_vt),
            ctypes.c_uint32(self.max_raw_ee),
            self._ptr(self.faces),
            self._ptr(self.edges),
            self._ptr(self.fcd2nedo),
            ctypes.c_uint32(self.ne),
            self._ptr(va8), int(vua), int(vhr), self._ptr(vb0), self._ptr(vb1), self._ptr(vfo), self._ptr(vfc),
            int(self.vt_splits[0]), int(self.vt_splits[1]),
            self._ptr(ea8), int(eua), int(ehr), self._ptr(eb0), self._ptr(eb1), self._ptr(efo), self._ptr(efc),
            int(self.ee_splits[0]), int(self.ee_splits[1]),
            self._ptr(self.csr_off), self._ptr(self.csr_nbr),
            self._ptr(loc_vt_v), self._ptr(loc_vt_f), ctypes.c_uint32(len(loc_vt_v)),
            self._ptr(loc_ee_a), self._ptr(loc_ee_b), ctypes.c_uint32(len(loc_ee_a)),
            ctypes.c_float(self.radius), ctypes.c_float(self.epsilon), ctypes.c_uint32(self.flags),
            self._ptr(self.dedup_table), ctypes.c_uint32(self.dedup_mask), self._ptr(self.dedup_gen),
            self._ptr(self.vt_osrc), self._ptr(self.vt_odst),
            self._ptr(self.ee_osrc), self._ptr(self.ee_odst),
            ctypes.c_uint32(self.vt_cap), ctypes.c_uint32(self.ee_cap),
            self._ptr(self.scalars), self._ptr(self.summary),
            cuda_stream,
        )
        if rc2 != 0:
            raise RuntimeError(f"nedo_fcd_post_convert failed with code {rc2}")
        return self.summary

    def pairs(self, vt_total: int, ee_total: int) -> ContactPairs:
        vt_storage = self.vt_osrc.new_empty((2, triton.next_power_of_2(max(vt_total, 1))), dtype=torch.int32)
        v_ids, f_ids = vt_storage[:, :vt_total].unbind()
        ee_storage = self.ee_osrc.new_empty((2, triton.next_power_of_2(max(ee_total, 1))), dtype=torch.int32)
        e_a, e_b = ee_storage[:, :ee_total].unbind()
        bucket_ends = torch.zeros(32, dtype=torch.int32, device=self.device)
        if vt_total or ee_total:
            st = warp_stream(self.device)
            wp.launch(_k_bucket_prefix, 1, block_dim=32, inputs=[
                from_torch(self.scalars), from_torch(self.bcur), from_torch(bucket_ends),
            ], stream=st)
            wp.launch(_k_scatter_bucketed, self.narrow_threads, block_dim=256, inputs=[
                0, from_torch(self._empty_i32), vt_total, ee_total, from_torch(self.bcur),
                from_torch(self.vt_osrc), from_torch(self.vt_odst),
                from_torch(self.ee_osrc), from_torch(self.ee_odst),
                from_torch(vt_storage[0]), from_torch(vt_storage[1]),
                from_torch(ee_storage[0]), from_torch(ee_storage[1]),
                from_torch(self._empty_i32), 0,
            ], stream=st)
        return ContactPairs(v_ids, f_ids, e_a, e_b, bucket_ends=bucket_ends, bucket_radius=self.radius)

    def copy_pairs_into(self, dst: ContactPairs, status_wp, surface_ids_wp=None, bucket_ends_wp=None):
        st = warp_stream(self.device)
        surf_wp = from_torch(self._empty_i32) if surface_ids_wp is None else surface_ids_wp
        bends_wp = from_torch(self._bucket_ends_tmp) if bucket_ends_wp is None else bucket_ends_wp
        wp.launch(_k_bucket_prefix, 1, block_dim=32, inputs=[
            from_torch(self.scalars), from_torch(self.bcur), bends_wp,
        ], stream=st)
        wp.launch(_k_scatter_bucketed, self.narrow_threads, block_dim=256, inputs=[
            1, status_wp, 0, 0, from_torch(self.bcur),
            from_torch(self.vt_osrc), from_torch(self.vt_odst),
            from_torch(self.ee_osrc), from_torch(self.ee_odst),
            from_torch(dst.vertex_ids), from_torch(dst.face_ids),
            from_torch(dst.edge_a), from_torch(dst.edge_b),
            surf_wp, int(surface_ids_wp is not None),
        ], stream=st)

    def partition_joint_into(
        self,
        all_dst: ContactPairs, cloth_dst: ContactPairs, cross_dst: ContactPairs,
        all_bends: torch.Tensor, cloth_bends: torch.Tensor, cross_bends: torch.Tensor,
        jcounts: torch.Tensor, safe: torch.Tensor,
        nv: int, nf: int, ne: int,
        surf_mask: torch.Tensor | None = None,
    ):
        st = warp_stream(self.device)
        scalars_wp = from_torch(self.scalars)
        smask_wp = from_torch(self._empty_i32) if surf_mask is None else from_torch(surf_mask)
        has_unused = int(surf_mask is not None)
        wp.launch(_k_joint_count, self.narrow_threads, block_dim=256, inputs=[
            scalars_wp,
            from_torch(self.vt_osrc), from_torch(self.vt_odst),
            from_torch(self.ee_osrc), from_torch(self.ee_odst),
            smask_wp, from_torch(self._jbcnt),
            nv, nf, ne, has_unused, self.cand_cap, self.vt_cap, self.ee_cap,
        ], stream=st)
        wp.launch(_k_joint_prefix, 1, block_dim=32, inputs=[
            scalars_wp, from_torch(self._jbcnt), from_torch(self._jbcur),
            from_torch(all_bends), from_torch(cloth_bends), from_torch(cross_bends),
            from_torch(jcounts), from_torch(safe),
            self.cand_cap, self.vt_cap, self.ee_cap,
            len(all_dst.vertex_ids), len(all_dst.edge_a),
            len(cloth_dst.vertex_ids), len(cloth_dst.edge_a),
            len(cross_dst.vertex_ids), len(cross_dst.edge_a),
        ], stream=st)
        wp.launch(_k_joint_scatter, self.narrow_threads, block_dim=256, inputs=[
            scalars_wp, from_torch(safe), from_torch(self._jbcur),
            from_torch(self.vt_osrc), from_torch(self.vt_odst),
            from_torch(self.ee_osrc), from_torch(self.ee_odst),
            smask_wp,
            from_torch(all_dst.vertex_ids), from_torch(all_dst.face_ids),
            from_torch(all_dst.edge_a), from_torch(all_dst.edge_b),
            from_torch(cloth_dst.vertex_ids), from_torch(cloth_dst.face_ids),
            from_torch(cloth_dst.edge_a), from_torch(cloth_dst.edge_b),
            from_torch(cross_dst.vertex_ids), from_torch(cross_dst.face_ids),
            from_torch(cross_dst.edge_a), from_torch(cross_dst.edge_b),
            nv, nf, ne, has_unused,
        ], stream=st)
