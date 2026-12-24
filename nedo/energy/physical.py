import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ..config import SolverConfig
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .kernels import (
    EnergyTrajectory,
    build_primitive_boxes,
    cloth_vt_gradient,
    cross_contact_filter,
    elasticity_gradient,
    physical_energy,
    physical_values,
    vertex_gradient,
    weighted_gradients,
)


TERM_NAMES = (
    "inertia",
    "stretching",
    "bending",
    "gravity",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
)

_CSURV_CAP = 1_048_576


def scalar_terms(terms):
    return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))


def _stretching_coefficients(material):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = material.tri_ka + material.tri_ke
    slope = (bulk * (1e-10 - 1) - material.tri_ke) / 2e-10
    return bulk, slope


def set_trajectory_state(trajectory, candidate, inertial, current, values, gradients, summed_gradient=None):
    trajectory.x = from_torch(candidate, dtype=wp.vec3)
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    trajectory.values = from_torch(values)
    trajectory.gradients = from_torch(gradients, dtype=wp.vec3)
    if summed_gradient is not None:
        trajectory.summed_gradient = from_torch(summed_gradient, dtype=wp.vec3)


class EnergyTerms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, values, gradients, node_ids):
        ctx.save_for_backward(gradients, node_ids)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, weights):
        gradients, node_ids = ctx.saved_tensors
        result = gradients.new_empty(gradients.shape[1:])
        if node_ids is None:
            node_ids = result.new_empty(0, dtype=torch.int64)
        weights = weights.reshape(-1, gradients.shape[0])
        with wp.ScopedStream(warp_stream(result.device), sync_enter=False, sync_exit=False):
            wp.launch(
                weighted_gradients,
                len(result),
                inputs=[
                    from_torch(gradients, dtype=wp.vec3),
                    from_torch(weights),
                    from_torch(node_ids),
                    from_torch(result, dtype=wp.vec3),
                ],
            )
        return result, None, None, None


class Energy:
    """Physical incremental potential and analytical gradients."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        wp.init()
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.launcher = KernelLauncher()
        sm_count = wp.get_device(str(model.rest.device)).sm_count
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        self._filter_max_blocks = sm_count * 12 if sm_count > 0 else 4096
        self._narrow_max_blocks = sm_count * 6 if sm_count > 0 else 2048
        self.has_cloth_elasticity = model.tets is None

        dev = model.rest.device
        self._grad_buf = torch.empty_like(model.rest)
        self._empty_grad_table = model.rest.new_empty((0, 0, 3))
        self._empty_grad_1d = from_torch(model.rest.new_empty((0, 3)), dtype=wp.vec3)
        self._empty_planes = from_torch(self._empty_grad_table, dtype=wp.vec3)
        self._empty_indices = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_counts = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_boxes = from_torch(torch.empty((0, 4), dtype=torch.int32, device=dev), dtype=wp.vec4i)
        self._drift_stats = torch.tensor(
            [0, 0, 0x7F800000, 0x7F800000, 0x7F800000, -0x7F800001, -0x7F800001, -0x7F800001, 0, 0, 0, 0],
            dtype=torch.int32, device=dev,
        )
        self._drift_stats_wp = from_torch(self._drift_stats)
        self._vert_boxes = torch.empty((len(model.rest), 4), dtype=torch.int32, device=dev)
        self._face_boxes = torch.empty((len(model.faces), 4), dtype=torch.int32, device=dev)
        self._edge_boxes = torch.empty((len(model.edges), 4), dtype=torch.int32, device=dev)
        self._vert_boxes_wp = from_torch(self._vert_boxes, dtype=wp.vec4i)
        self._face_boxes_wp = from_torch(self._face_boxes, dtype=wp.vec4i)
        self._edge_boxes_wp = from_torch(self._edge_boxes, dtype=wp.vec4i)
        self._csurv_vt = torch.empty(_CSURV_CAP, dtype=torch.int32, device=dev)
        self._csurv_ee = torch.empty(_CSURV_CAP, dtype=torch.int32, device=dev)
        self._csurv_vt_wp = from_torch(self._csurv_vt)
        self._csurv_ee_wp = from_torch(self._csurv_ee)

        # Keep backing int32 tensors alive for static Warp array views.
        self._static_tensors = (
            model.vertex_mass,
            model.faces.int().contiguous(),
            model.dm_inverse,
            model.face_area,
            model.bending_indices.int().contiguous(),
            model.bending_weight,
            model.edges.int().contiguous(),
        )
        self.static = [from_torch(tensor) for tensor in self._static_tensors]

    def _body_arrays(self, contact):
        if contact is None:
            return [self._empty_planes, self._empty_planes, self._empty_planes]
        return [
            from_torch(contact.collision_points, dtype=wp.vec3),
            from_torch(contact.collision_displacement, dtype=wp.vec3),
            from_torch(contact.collision_normals, dtype=wp.vec3),
        ]

    def _pair_arrays(self, pairs):
        if pairs is None:
            return [self._empty_indices] * 4
        return [
            from_torch(pairs.vertex_ids),
            from_torch(pairs.face_ids),
            from_torch(pairs.edge_a),
            from_torch(pairs.edge_b),
        ]

    def build_trajectory(self, contact, pairs, body_stiffness, cloth_stiffness) -> EnergyTrajectory:
        config = self.model.config
        material = self.model.material
        traj = EnergyTrajectory()
        traj.mass, traj.faces, traj.dm, traj.area, traj.hinges, traj.bending_weight, traj.edges = self.static
        traj.points, traj.body_displacement, traj.normals = self._body_arrays(contact)
        traj.vertices, traj.face_ids, traj.first_edges, traj.second_edges = self._pair_arrays(pairs)
        traj.summed_gradient = self._empty_grad_1d
        traj.dt = config.dt
        traj.epsilon = config.friction_eps * config.dt
        traj.gravity = config.gravity
        traj.mu = material.tri_ke
        traj.bulk, traj.slope = _stretching_coefficients(material)
        traj.body_radius = config.body_contact_radius
        traj.cloth_radius = config.cloth_contact_radius
        traj.body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        traj.cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        traj.body_friction = material.friction
        traj.cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        traj.edge_epsilon = self.solver_config.edge_eps
        pair_count = len(traj.vertices) + len(traj.first_edges) if traj.cloth_k else 0
        traj.count = max(self.bins, pair_count)
        return traj

    @torch.no_grad()
    def _evaluate(self, candidate, inertial, current, body_contact=None,
                  *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                  compute_gradients=True):
        traj = self.build_trajectory(body_contact, cloth_pairs, body_stiffness, cloth_stiffness)
        values = candidate.new_zeros((8, self.bins))
        if compute_gradients:
            gradients = candidate.new_zeros((8, len(candidate), 3))
        else:
            gradients = self._empty_grad_table
        set_trajectory_state(traj, candidate, inertial, current, values, gradients)
        kernel = physical_energy if compute_gradients else physical_values
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(kernel, traj.count, [traj], device=str(candidate.device))
        return values.sum(1), gradients

    def evaluate(self, candidate, *args, **kwargs):
        differentiate = torch.is_grad_enabled() and candidate.requires_grad
        values, gradients = self._evaluate(candidate, *args, compute_gradients=differentiate, **kwargs)
        if differentiate:
            values = EnergyTerms.apply(candidate, values, gradients, None)
        return values.sum(), dict(zip(TERM_NAMES, values.unbind()))

    @torch.no_grad()
    def gradient(self, candidate, inertial, current, body_contact=None,
                 *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                 pair_counts=None, reference=None):
        model = self.model
        config = model.config
        material = model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        if material.cloth_friction is None:
            cloth_friction = material.friction
        else:
            cloth_friction = material.cloth_friction

        gradient = (
            self._grad_buf
            if (candidate.shape == self._grad_buf.shape and candidate.device == self._grad_buf.device)
            else torch.empty_like(candidate)
        )
        mass, faces, dm, area, hinges, bending_weight, edges = self.static
        x = (candidate, wp.vec3)
        inertia = (inertial, wp.vec3)
        previous = (current, wp.vec3)
        grad_arg = (gradient, wp.vec3)
        if body_contact is None:
            body = [self._empty_planes, self._empty_planes, self._empty_planes]
        else:
            body = [
                (body_contact.collision_points, wp.vec3),
                (body_contact.collision_displacement, wp.vec3),
                (body_contact.collision_normals, wp.vec3),
            ]
        epsilon = config.friction_eps * config.dt
        bulk, slope = _stretching_coefficients(material)

        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                vertex_gradient,
                len(candidate),
                inputs=[
                    x, inertia, previous, mass, config.dt, config.gravity,
                    *body, config.body_contact_radius, body_k, material.friction, epsilon,
                    grad_arg, self._drift_stats_wp,
                ],
            )
            elastic_count = (len(model.faces) + len(model.bending_indices)) if self.has_cloth_elasticity else 0
            if elastic_count:
                self.launcher.launch(
                    elasticity_gradient,
                    elastic_count,
                    inputs=[x, faces, dm, area, hinges, bending_weight, material.tri_ke, bulk, slope, grad_arg],
                )
            if cloth_pairs is not None and cloth_k != 0.0:
                vt_cap = len(cloth_pairs.vertex_ids)
                ee_cap = len(cloth_pairs.edge_a)
                if vt_cap or ee_cap:
                    counts = self._empty_counts if pair_counts is None else pair_counts
                    use_buckets = (
                        cloth_pairs.bucket_ends is not None
                        and cloth_pairs.bucket_radius > 0.0
                        and reference is not None
                        and len(reference) == len(candidate)
                    )
                    ref_arg = (reference, wp.vec3) if use_buckets else self._empty_grad_1d
                    b_ends = cloth_pairs.bucket_ends if use_buckets else self._empty_counts
                    b_rad = float(cloth_pairs.bucket_radius) if use_buckets else 0.0

                    vb_wp = self._vert_boxes_wp if vt_cap else self._empty_boxes
                    fb_wp = self._face_boxes_wp if vt_cap else self._empty_boxes
                    eb_wp = self._edge_boxes_wp if ee_cap else self._empty_boxes
                    v_threads = (((len(candidate) + 255) // 256) * 256) if (use_buckets or vt_cap) else 0
                    nf = len(model.faces) if vt_cap else 0
                    ne = len(model.edges) if ee_cap else 0
                    self.launcher.launch(
                        build_primitive_boxes,
                        v_threads + nf + ne,
                        inputs=[
                            x, ref_arg, faces, edges,
                            vb_wp, fb_wp, eb_wp,
                            v_threads, nf, ne,
                            config.cloth_contact_radius, self._drift_stats_wp,
                        ],
                    )

                    v_ids = cloth_pairs.vertex_ids if vt_cap else self._empty_indices
                    f_ids = cloth_pairs.face_ids if vt_cap else self._empty_indices
                    ea_ids = cloth_pairs.edge_a if ee_cap else self._empty_indices
                    eb_ids = cloth_pairs.edge_b if ee_cap else self._empty_indices
                    vt_flt_blocks = min((vt_cap + 255) // 256, self._filter_max_blocks) if vt_cap else 0
                    ee_flt_blocks = min((ee_cap + 255) // 256, self._filter_max_blocks) if ee_cap else 0
                    self.launcher.launch(
                        cross_contact_filter,
                        (vt_flt_blocks + ee_flt_blocks) * 256,
                        inputs=[
                            vb_wp, fb_wp, eb_wp,
                            v_ids, f_ids, ea_ids, eb_ids,
                            counts, self._drift_stats_wp, b_ends, b_rad, config.cloth_contact_radius,
                            vt_flt_blocks, ee_flt_blocks,
                            self._csurv_vt_wp, self._csurv_ee_wp,
                        ],
                    )

                    vt_grad_threads = (min((vt_cap + 255) // 256, self._narrow_max_blocks) * 256) if vt_cap else 0
                    ee_grad_threads = (min((ee_cap + 255) // 256, self._narrow_max_blocks) * 256) if ee_cap else 0
                    self.launcher.launch(
                        cloth_vt_gradient,
                        vt_grad_threads + ee_grad_threads,
                        inputs=[
                            x, previous, faces, edges,
                            vb_wp, fb_wp, eb_wp,
                            v_ids, f_ids, ea_ids, eb_ids,
                            config.cloth_contact_radius, cloth_k, cloth_friction, epsilon,
                            self.solver_config.edge_eps,
                            counts, self._drift_stats_wp, b_ends, b_rad,
                            self._csurv_vt_wp, self._csurv_ee_wp,
                            vt_grad_threads, ee_grad_threads,
                            grad_arg,
                        ],
                    )
        return gradient
