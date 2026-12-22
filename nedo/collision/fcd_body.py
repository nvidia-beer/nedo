"""Zero-copy FastCollisionCUDA Directed-VT Nearest (`fcd_cuda_encode_directed_vt_nearest`)
drop-in replacement for `BodyContactQuery` (`nedo/collision/body.py`).

Uses:
  1. `nedo_fcd_body_update_geom` during `refit()` to compute per-component AABBs,
     unit face normals, and Baerentzen-Aanaes (2005) angle-weighted vertex pseudonormals
     on GPU.
  2. `nedo_fcd_body_make_mask` + `fcd_cuda_encode_directed_vt_nearest` (`BVH8` exact or
     `MESHLET_KNN` GPU-resident temporal reuse) during `query_into()` to find the
     nearest body triangle within `search_radius` without atomic compaction.
  3. `nedo_fcd_body_planes_from_nearest` to evaluate exact Voronoi closest point, barycentric
     body velocity displacement, and angle-weighted pseudonormal inside/outside sign
     without ray-casting parity queries.

For one-shot host queries (`query()` at frame 0 and `prev_faces is None` in `compute_metrics`),
delegates to Warp `BodyContactQuery` so evaluation metrics remain unbiased.
"""
from __future__ import annotations

import ctypes
import sys

import numpy as np
import torch

from ..state import ContactPlanes
from .body import BodyContactQuery, _components, _is_closed_component
from .fcd_engine import FCD_BACKEND_MAP, _FcdConfigC, _load_fcd_libraries


def _setup_body_bridge_signatures(lib_fcd: ctypes.CDLL, lib_bridge: ctypes.CDLL) -> None:
    if getattr(lib_bridge, "_body_sigs_ready", False):
        return
    lib_fcd.fcd_create_directed_vt.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_FcdConfigC),
    ]
    lib_fcd.fcd_create_directed_vt.restype = ctypes.c_void_p

    lib_fcd.fcd_cuda_encode_directed_vt_nearest.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib_fcd.fcd_cuda_encode_directed_vt_nearest.restype = ctypes.c_int32

    lib_bridge.nedo_fcd_body_update_geom.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib_bridge.nedo_fcd_body_update_geom.restype = ctypes.c_int32

    lib_bridge.nedo_fcd_body_make_mask.argtypes = [
        ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib_bridge.nedo_fcd_body_make_mask.restype = ctypes.c_int32

    lib_bridge.nedo_fcd_body_planes_from_nearest.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib_bridge.nedo_fcd_body_planes_from_nearest.restype = ctypes.c_int32
    lib_bridge._body_sigs_ready = True


def _build_face_adj3_and_comp(components: list[torch.Tensor], device: torch.device):
    """Concatenate component face arrays and build [F_total, 3] neighbor face table across (AB, BC, CA)."""
    comp_np_list = [c.detach().cpu().numpy().astype(np.int32) for c in components]
    offsets = [0]
    comp_ids = []
    for idx, arr in enumerate(comp_np_list):
        offsets.append(offsets[-1] + len(arr))
        comp_ids.append(np.full(len(arr), idx, dtype=np.int32))

    ordered_np = np.concatenate(comp_np_list, axis=0) if comp_np_list else np.zeros((0, 3), dtype=np.int32)
    face_comp_np = np.concatenate(comp_ids, axis=0) if comp_ids else np.zeros((0,), dtype=np.int32)
    f_tot = len(ordered_np)
    adj3_np = np.full((f_tot, 3), -1, dtype=np.int32)

    for c_idx, arr in enumerate(comp_np_list):
        base = offsets[c_idx]
        edge_first: dict[tuple[int, int], tuple[int, int]] = {}
        for lf in range(len(arr)):
            gf = base + lf
            v0, v1, v2 = int(arr[lf, 0]), int(arr[lf, 1]), int(arr[lf, 2])
            for e_slot, (u, v) in enumerate(((v0, v1), (v1, v2), (v2, v0))):
                key = (u, v) if u < v else (v, u)
                prev = edge_first.get(key)
                if prev is None:
                    edge_first[key] = (gf, e_slot)
                else:
                    pf, pe = prev
                    adj3_np[gf, e_slot] = pf
                    adj3_np[pf, pe] = gf

    if f_tot > 0:
        flat_v = ordered_np.reshape(-1)
        fslot = (np.repeat(np.arange(f_tot, dtype=np.int32), 3) << 2) | np.tile(np.arange(3, dtype=np.int32), f_tot)
        order = np.argsort(flat_v, kind="mergesort")
        sorted_v = flat_v[order]
        sorted_fslot = fslot[order]
        active_v, counts = np.unique(sorted_v, return_counts=True)
        inc_off = np.zeros(len(active_v) + 1, dtype=np.int32)
        np.cumsum(counts, out=inc_off[1:])
    else:
        active_v = np.zeros((0,), dtype=np.int32)
        inc_off = np.zeros((1,), dtype=np.int32)
        sorted_fslot = np.zeros((0,), dtype=np.int32)

    return (
        torch.from_numpy(ordered_np).to(device=device, dtype=torch.int32).contiguous(),
        torch.from_numpy(face_comp_np).to(device=device, dtype=torch.int32).contiguous(),
        torch.from_numpy(adj3_np).to(device=device, dtype=torch.int32).contiguous(),
        torch.from_numpy(active_v.astype(np.int32)).to(device=device, dtype=torch.int32).contiguous(),
        torch.from_numpy(inc_off).to(device=device, dtype=torch.int32).contiguous(),
        torch.from_numpy(sorted_fslot.astype(np.int32)).to(device=device, dtype=torch.int32).contiguous(),
        offsets,
    )


class FcdBodyContactQuery:
    """FCD Directed-VT Nearest + Angle-Weighted Pseudonormal BodyContactQuery."""

    @staticmethod
    def supports(faces: torch.Tensor) -> bool:
        """Use FCD Directed-VT for <=2 body components (characters/ground slabs); multi-link robots keep Warp."""
        return len(_components(faces)) <= 2

    def __init__(self, faces: torch.Tensor, *, mode: str = "fcd_meshlet_high"):
        self._lib_fcd, self._lib_bridge = _load_fcd_libraries()
        _setup_body_bridge_signatures(self._lib_fcd, self._lib_bridge)

        self.device = faces.device
        dev_idx = 0 if self.device.index is None else int(self.device.index)
        self._lib_fcd.fcd_cuda_set_device(dev_idx)

        self.faces = faces.to(dtype=torch.int32).contiguous().clone()
        self.components = _components(self.faces)
        self.all_closed = all(_is_closed_component(part) for part in self.components)
        (
            self._ordered_faces,
            self._face_comp,
            self._face_adj3,
            self._active_verts,
            self._vert_inc_off,
            self._vert_inc_fslot,
            self._comp_offsets,
        ) = _build_face_adj3_and_comp(self.components, self.device)

        # Configure FCD Directed-VT backend (`bvh8` exact or `meshlet` temporal)
        mode_l = mode.strip().lower()
        if "meshlet" in mode_l:
            self._backend_id = FCD_BACKEND_MAP["meshlet"]
            self._meshlet_high = 1 if "high" in mode_l else 0
        else:
            self._backend_id = FCD_BACKEND_MAP["bvh8"]
            self._meshlet_high = 0

        self.points: torch.Tensor | None = None
        self._face_norm = torch.empty((max(len(self._ordered_faces), 1), 3), dtype=torch.float32, device=self.device)
        self._face_ang = torch.empty((max(len(self._ordered_faces), 1), 3), dtype=torch.float32, device=self.device)
        self._vert_pnorm: torch.Tensor | None = None
        self._bounds_lo = torch.empty((max(len(self.components), 1), 3), dtype=torch.float32, device=self.device)
        self._bounds_hi = torch.empty((max(len(self.components), 1), 3), dtype=torch.float32, device=self.device)

        self._dvt_handles: list[int] = []
        self._dvt_query_count: int = 0
        self._dvt_radius: float = 0.045
        self._nearest_face: torch.Tensor | None = None
        self._active_mask: torch.Tensor | None = None

        # Exact official Warp oracle used ONLY for frame-0 host `query()` and unbiased `compute_metrics`
        self._exact_oracle = BodyContactQuery(self.faces)

    def __del__(self):
        if sys is None or getattr(sys, "meta_path", None) is None:
            return
        handles = getattr(self, "_dvt_handles", None)
        if handles:
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
            for h in list(handles):
                if h:
                    try:
                        self._lib_fcd.fcd_destroy(ctypes.c_void_p(h))
                    except Exception:
                        pass
            handles.clear()

    def _destroy_handles(self) -> None:
        for h in self._dvt_handles:
            if h:
                self._lib_fcd.fcd_destroy(ctypes.c_void_p(h))
        self._dvt_handles.clear()

    def invalidate_cache(self, prev_faces=None):
        if prev_faces is not None:
            prev_faces.fill_(-1)
        for h in self._dvt_handles:
            if h:
                self._lib_fcd.fcd_reset(ctypes.c_void_p(h))

    def reset_mesh(self):
        self.points = None
        self._destroy_handles()
        self._exact_oracle.reset_mesh()

    def allocate_planes(self, n: int, device) -> ContactPlanes:
        shape = (n, len(self.components), 3)
        return ContactPlanes(
            torch.empty(shape, device=device),
            torch.empty(shape, device=device),
            torch.empty(shape, device=device),
        )

    def _ensure_dvt_handles(self, candidate: torch.Tensor, body_next: torch.Tensor, cull_radius: float) -> None:
        n_q = len(candidate)
        if self._dvt_handles and self._dvt_query_count == n_q:
            return
        self._destroy_handles()
        self._dvt_query_count = n_q
        self._dvt_radius = max(0.068, min(float(cull_radius) if cull_radius > 0.0 else 0.072, 0.085))

        target_np = np.ascontiguousarray(body_next.detach().cpu().float().numpy())
        query_np = np.ascontiguousarray(candidate.detach().cpu().float().numpy())
        n_tv = len(target_np)

        cfg = _FcdConfigC()
        self._lib_fcd.fcd_default_config(self._backend_id, ctypes.c_float(self._dvt_radius), ctypes.byref(cfg))
        cfg.meshlet_high_recall = self._meshlet_high

        for comp_faces in self.components:
            faces_np = np.ascontiguousarray(comp_faces.detach().cpu().numpy().astype(np.uint32))
            h = self._lib_fcd.fcd_create_directed_vt(
                target_np.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_uint32(n_tv),
                faces_np.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_uint32(len(faces_np)),
                query_np.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_uint32(n_q),
                ctypes.c_uint32(1),
                ctypes.byref(cfg),
            )
            if not h:
                raise RuntimeError(f"fcd_create_directed_vt failed (n_tv={n_tv}, n_f={len(faces_np)}, n_q={n_q})")
            self._dvt_handles.append(int(h))

        self._nearest_face = torch.empty(n_q, dtype=torch.int32, device=self.device)
        self._active_mask = torch.ones(n_q, dtype=torch.uint8, device=self.device)

    def refit(self, body: torch.Tensor, *, merged: bool = True, update_bounds: bool = True):
        if self.points is None or self.points.shape != body.shape:
            self.points = body.contiguous().clone()
            self._vert_pnorm = torch.zeros_like(self.points)
        else:
            self.points.copy_(body)

        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        n_act = len(self._active_verts)
        act_ptr = ctypes.c_void_p(self._active_verts.data_ptr()) if n_act > 0 else ctypes.c_void_p(0)
        fslot_ptr = ctypes.c_void_p(self._vert_inc_fslot.data_ptr()) if len(self._vert_inc_fslot) > 0 else ctypes.c_void_p(0)
        rc = self._lib_bridge.nedo_fcd_body_update_geom(
            ctypes.c_void_p(self.points.data_ptr()),
            ctypes.c_void_p(self._ordered_faces.data_ptr()),
            ctypes.c_void_p(self._face_comp.data_ptr()),
            ctypes.c_int32(len(self._ordered_faces)),
            ctypes.c_int32(len(self.components)),
            act_ptr,
            ctypes.c_void_p(self._vert_inc_off.data_ptr()),
            fslot_ptr,
            ctypes.c_int32(n_act),
            ctypes.c_void_p(self._face_norm.data_ptr()),
            ctypes.c_void_p(self._face_ang.data_ptr()),
            ctypes.c_void_p(self._vert_pnorm.data_ptr()),
            ctypes.c_void_p(self._bounds_lo.data_ptr()),
            ctypes.c_void_p(self._bounds_hi.data_ptr()),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"nedo_fcd_body_update_geom failed with code {rc}")
        return 1

    @torch.no_grad()
    def query(self, candidate, body_next, body_current=None, *, max_dist=1.0e8):
        return self._exact_oracle.query(candidate, body_next, body_current, max_dist=max_dist)

    @torch.no_grad()
    def query_into(
        self,
        candidate: torch.Tensor,
        body_next: torch.Tensor,
        body_current: torch.Tensor,
        target: ContactPlanes,
        *,
        max_dist: float = 1.0e8,
        cull_radius: float = 0.0,
        prev_faces: torch.Tensor | None = None,
        refit: bool = True,
    ):
        # Unbiased ground-truth metric evaluation (`infer.py` compute_metrics passes prev_faces=None)
        if prev_faces is None:
            return self._exact_oracle.query_into(
                candidate, body_next, body_current, target,
                max_dist=max_dist, cull_radius=cull_radius, prev_faces=None, refit=refit,
            )

        if refit or self.points is None:
            self.refit(body_next)
        self._ensure_dvt_handles(candidate, self.points, cull_radius)

        n_q = len(candidate)
        n_comp = len(self.components)
        q_rad = self._dvt_radius
        cull_r = max(float(cull_radius), q_rad)
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        cand_c = candidate if candidate.is_contiguous() else candidate.contiguous()
        bcur_c = body_current if body_current.is_contiguous() else body_current.contiguous()

        for c_idx, handle in enumerate(self._dvt_handles):
            rc_m = self._lib_bridge.nedo_fcd_body_make_mask(
                ctypes.c_void_p(cand_c.data_ptr()),
                ctypes.c_int32(n_q),
                ctypes.c_void_p(self._bounds_lo.data_ptr()),
                ctypes.c_void_p(self._bounds_hi.data_ptr()),
                ctypes.c_int32(c_idx),
                ctypes.c_float(cull_r),
                ctypes.c_void_p(self._active_mask.data_ptr()),
                stream_ptr,
            )
            if rc_m != 0:
                raise RuntimeError(f"nedo_fcd_body_make_mask failed: {rc_m}")
            mask_ptr = ctypes.c_void_p(self._active_mask.data_ptr())

            rc_q = self._lib_fcd.fcd_cuda_encode_directed_vt_nearest(
                ctypes.c_void_p(handle),
                ctypes.c_void_p(self.points.data_ptr()),
                ctypes.c_void_p(cand_c.data_ptr()),
                mask_ptr,
                ctypes.c_float(q_rad),
                ctypes.c_void_p(self._nearest_face.data_ptr()),
                ctypes.c_void_p(0),
                stream_ptr,
            )
            if rc_q < 0:
                raise RuntimeError(f"fcd_cuda_encode_directed_vt_nearest failed: {rc_q}")

            rc_p = self._lib_bridge.nedo_fcd_body_planes_from_nearest(
                ctypes.c_void_p(cand_c.data_ptr()),
                ctypes.c_void_p(bcur_c.data_ptr()),
                ctypes.c_void_p(self.points.data_ptr()),
                ctypes.c_void_p(self._ordered_faces.data_ptr()),
                ctypes.c_void_p(self._face_adj3.data_ptr()),
                ctypes.c_void_p(self._face_norm.data_ptr()),
                ctypes.c_void_p(self._vert_pnorm.data_ptr()),
                ctypes.c_void_p(self._nearest_face.data_ptr()),
                ctypes.c_int32(self._comp_offsets[c_idx]),
                ctypes.c_int32(n_q),
                ctypes.c_int32(c_idx),
                ctypes.c_int32(n_comp),
                ctypes.c_void_p(target.collision_points.data_ptr()),
                ctypes.c_void_p(target.collision_displacement.data_ptr()),
                ctypes.c_void_p(target.collision_normals.data_ptr()),
                stream_ptr,
            )
            if rc_p != 0:
                raise RuntimeError(f"nedo_fcd_body_planes_from_nearest failed: {rc_p}")
