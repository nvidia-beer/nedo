import warp as wp

from ..collision.body import triangle_closest_point
from ..collision.separators import separation_eps
from .contact import contact_potential, friction_work

wp.set_module_options({"enable_backward": False})

# Term indices matching physical.TERM_NAMES.
_INERTIA = wp.constant(0)
_STRETCHING = wp.constant(1)
_BENDING = wp.constant(2)
_GRAVITY = wp.constant(3)
_BODY_CONTACT = wp.constant(4)
_BODY_FRICTION = wp.constant(5)
_CLOTH_CONTACT = wp.constant(6)
_CLOTH_FRICTION = wp.constant(7)


@wp.func
def stretching(a: wp.vec3, b: wp.vec3, dm00: float, dm10: float, dm01: float, dm11: float,
               area: float, mu: float, bulk: float, slope: float,
               compute_values: bool, compute_gradients: bool):
    f0, f1 = a * dm00 + b * dm10, a * dm01 + b * dm11
    cross = wp.cross(f0, f1)
    determinant = wp.dot(cross, cross)
    # Clamp J = sqrt(det) at 1e-10 and extend linearly in det below 1e-20 for C^1 continuity.
    ratio = wp.sqrt(wp.max(determinant, 1e-20))
    value = 0.0
    g1, g2 = wp.vec3(0.0), wp.vec3(0.0)
    if compute_values:
        invariant = wp.dot(f0, f0) + wp.dot(f1, f1)
        density = 0.5 * mu * (invariant - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0)
        if determinant < 1e-20:
            density += slope * (determinant - 1e-20)
        value = area * density
    if compute_gradients:
        derivative = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
        if determinant < 1e-20:
            derivative = slope
        p0 = area * (mu * f0 + 2.0 * derivative * wp.cross(f1, cross))
        p1 = area * (mu * f1 + 2.0 * derivative * wp.cross(cross, f0))
        g1, g2 = p0 * dm00 + p1 * dm01, p0 * dm10 + p1 * dm11
    return value, g1, g2


@wp.func
def normal_derivative(normal: wp.vec3, length: float, gradient: wp.vec3):
    return (gradient - normal * wp.dot(normal, gradient)) / length


@wp.func
def bending(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, weight: float,
            compute_values: bool, compute_gradients: bool):
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = wp.cross(a, b), wp.cross(c, d), x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    value = 0.0
    zero = wp.vec3(0.0)
    gi, gj, gk, gl = zero, zero, zero, zero
    if al >= 1e-6 and bl >= 1e-6 and el >= 1e-6:
        n1, n2, tangent = first / al, second / bl, edge / el
        cross = wp.cross(n1, n2)
        cosine, sine = wp.dot(n1, n2), wp.dot(tangent, cross)
        angle = wp.atan2(sine, cosine)
        if compute_values:
            value = 0.5 * weight * angle * angle
        if compute_gradients:
            scale = weight * angle / (cosine * cosine + sine * sine)
            dc, ds = -sine * scale, cosine * scale
            g1 = normal_derivative(n1, al, dc * n2 + ds * wp.cross(n2, tangent))
            g2 = normal_derivative(n2, bl, dc * n1 + ds * wp.cross(tangent, n1))
            ge = normal_derivative(tangent, el, ds * cross)
            ga, gb, gc, gd = wp.cross(b, g1), wp.cross(g1, a), wp.cross(d, g2), wp.cross(g2, c)
            gi, gj, gk, gl = -ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge
    return value, gi, gj, gk, gl


@wp.kernel
def weighted_gradients(gradients: wp.array2d[wp.vec3], weights: wp.array2d[float],
                       node_ids: wp.array[wp.int64], out: wp.array[wp.vec3]):
    i = wp.tid()
    row = int(0)
    if node_ids.shape[0] > 0:
        row = int(node_ids[i])
    value = wp.vec3(0.0)
    for term in range(gradients.shape[0]):
        value += weights[row, term] * gradients[term, i]
    out[i] = value


@wp.func
def _body_contact_terms(
    i: int, x_i: wp.vec3, current_i: wp.vec3,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
):
    energy = float(0.0)
    work = float(0.0)
    contact_gradient = wp.vec3(0.0)
    slip_gradient = wp.vec3(0.0)
    for shape in range(points.shape[1]):
        normal = normals[i, shape]
        gap = wp.dot(x_i - points[i, shape], normal)
        value, load = contact_potential(gap, body_radius, body_stiffness)
        if load > 0.0:
            energy += value
            contact_gradient -= load * normal
            relative = x_i - current_i - body_displacement[i, shape]
            f_val, f_grad = friction_work(relative, normal, friction * load, epsilon)
            work += f_val
            slip_gradient += f_grad
    return energy, work, contact_gradient, slip_gradient


@wp.func
def vertex_energy(
    i: int,
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    displacement = x[i] - inertial[i]
    values[_INERTIA, i] = mass[i] * wp.dot(displacement, displacement) / (2.0 * dt * dt)
    values[_GRAVITY, i] = gravity * mass[i] * x[i][1]
    if compute_gradients:
        gradients[_INERTIA, i] = mass[i] * displacement / (dt * dt)
        gradients[_GRAVITY, i] = wp.vec3(0.0, gravity * mass[i], 0.0)
    if points.shape[0] > 0:
        energy, work, contact_grad, slip_grad = _body_contact_terms(
            i, x[i], current[i], points, body_displacement, normals,
            body_radius, body_stiffness, friction, epsilon)
        values[_BODY_CONTACT, i] = energy
        values[_BODY_FRICTION, i] = work
        if compute_gradients:
            gradients[_BODY_CONTACT, i] = contact_grad
            gradients[_BODY_FRICTION, i] = slip_grad


@wp.func
def stretching_energy(
    f: int,
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    mu: float, bulk: float, slope: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
    value, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
        dm[f, 0, 0], dm[f, 1, 0], dm[f, 0, 1], dm[f, 1, 1], area[f], mu, bulk, slope,
        True, compute_gradients)
    values[_STRETCHING, f] = value
    if compute_gradients:
        wp.atomic_add(gradients, _STRETCHING, i, -g1 - g2)
        wp.atomic_add(gradients, _STRETCHING, j, g1)
        wp.atomic_add(gradients, _STRETCHING, k, g2)


@wp.func
def bending_energy(
    h: int,
    x: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], weight: wp.array[float],
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    i, j, k, l = hinges[h, 0], hinges[h, 1], hinges[h, 2], hinges[h, 3]
    value, gi, gj, gk, gl = bending(x[i], x[j], x[k], x[l], weight[h], True, compute_gradients)
    values[_BENDING, h] = value
    if compute_gradients:
        wp.atomic_add(gradients, _BENDING, i, gi)
        wp.atomic_add(gradients, _BENDING, j, gj)
        wp.atomic_add(gradients, _BENDING, k, gk)
        wp.atomic_add(gradients, _BENDING, l, gl)


@wp.func
def _vt_cull_and_closest(point: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, radius: float):
    lower, upper = wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c))
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(point)), wp.max(wp.max(wp.abs(lower)), wp.max(wp.abs(upper)))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower - point, point - upper), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    ab, ac = b - a, c - a
    axis = wp.cross(ab, ac)
    axis_squared = wp.length_sq(axis)
    edge_squared = wp.max(wp.length_sq(ab), wp.max(wp.length_sq(ac), wp.length_sq(c - b)))
    point_axis = wp.dot(point - a, axis)
    b_axis, c_axis = wp.dot(ab, axis), wp.dot(ac, axis)
    lower_axis = wp.min(0.0, wp.min(b_axis, c_axis))
    upper_axis = wp.max(0.0, wp.max(b_axis, c_axis))
    separation_axis = wp.max(0.0, wp.max(lower_axis - point_axis, point_axis - upper_axis))
    if axis_squared > 1.e-6 * edge_squared * edge_squared and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    closest, bary = triangle_closest_point(a, b, c, point)
    return True, point - closest, bary


@wp.func
def _ee_cull_and_closest(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, radius: float, edge_epsilon: float):
    lower1, upper1 = wp.min(a, b), wp.max(a, b)
    lower2, upper2 = wp.min(c, d), wp.max(c, d)
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(lower1)), wp.max(wp.abs(upper1))))
    magnitude = wp.max(magnitude, wp.max(wp.max(wp.abs(lower2)), wp.max(wp.abs(upper2))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower1 - upper2, lower2 - upper1), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    ab, cd = b - a, d - c
    axis = wp.cross(ab, cd)
    axis_squared = wp.length_sq(axis)
    b_axis = wp.dot(ab, axis)
    c_axis, d_axis = wp.dot(c - a, axis), wp.dot(d - a, axis)
    separation_axis = wp.max(0.0, wp.max(wp.min(0.0, b_axis) - wp.max(c_axis, d_axis),
                                        wp.min(c_axis, d_axis) - wp.max(0.0, b_axis)))
    if axis_squared > 1.e-8 * wp.length_sq(ab) * wp.length_sq(cd) and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    parameters = wp.closest_point_edge_edge(a, b, c, d, edge_epsilon)
    s, t = parameters[0], parameters[1]
    separation = (a + s * ab) - (c + t * cd)
    return True, separation, wp.vec2(s, t)


@wp.func
def _cloth_contact_terms(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
):
    distance = wp.length(separation)
    if not wp.isfinite(distance):
        return False, distance, float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if distance >= radius:
        return False, float(0.0), float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    value, load = contact_potential(distance, radius, stiffness)
    normal = wp.vec3(0.0)
    if distance > 0.0:
        normal = separation / distance
    else:
        load = 0.0
    relative = wp.vec3(0.0)
    for corner in range(4):
        relative += weights[corner] * (x[ids[corner]] - current[ids[corner]])
    work, slip_gradient = friction_work(relative, normal, friction * load, epsilon)
    return True, value, work, -load * normal, slip_gradient


@wp.func
def _resolve_cloth_pair(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, edge_epsilon: float,
):
    if pair < vertex_count:
        face = face_ids[pair]
        ids = wp.vec4i(int(vertices[pair]), int(faces[face, 0]), int(faces[face, 1]), int(faces[face, 2]))
        hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
        return hit, separation, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
    row = pair - vertex_count
    first, second = first_edges[row], second_edges[row]
    ids = wp.vec4i(int(edges[first, 0]), int(edges[first, 1]), int(edges[second, 0]), int(edges[second, 1]))
    hit, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
    return hit, separation, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])


@wp.func
def cloth_energy(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    hit, separation, ids, weights = _resolve_cloth_pair(
        pair, vertex_count, x, faces, edges, vertices, face_ids, first_edges, second_edges, radius, edge_epsilon)
    if not hit:
        return
    active, value, work, contact_force, slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon)
    if not active:
        if not wp.isfinite(value):
            wp.atomic_add(values, _CLOTH_CONTACT, pair % values.shape[1], value)
        return
    wp.atomic_add(values, _CLOTH_CONTACT, pair % values.shape[1], value)
    wp.atomic_add(values, _CLOTH_FRICTION, pair % values.shape[1], work)
    if compute_gradients:
        for corner in range(4):
            wp.atomic_add(gradients, _CLOTH_CONTACT, ids[corner], weights[corner] * contact_force)
            wp.atomic_add(gradients, _CLOTH_FRICTION, ids[corner], weights[corner] * slip_gradient)


_ORD_POS_INF = wp.constant(0x7F800000)
_ORD_NEG_INF = wp.constant(-0x7F800001)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def vertex_gradient(
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    gradient: wp.array[wp.vec3], drift_stats: wp.array[wp.int32],
):
    i = wp.tid()
    if i == 0 and drift_stats.shape[0] >= 11:
        drift_stats[0] = 0
        drift_stats[1] = 0
        drift_stats[2] = _ORD_POS_INF
        drift_stats[3] = _ORD_POS_INF
        drift_stats[4] = _ORD_POS_INF
        drift_stats[5] = _ORD_NEG_INF
        drift_stats[6] = _ORD_NEG_INF
        drift_stats[7] = _ORD_NEG_INF
        drift_stats[8] = 0
        drift_stats[9] = 0
        drift_stats[10] = 0
    total = mass[i] * (x[i] - inertial[i]) / (dt * dt)
    total[1] += gravity * mass[i]
    if points.shape[0] > 0:
        _, _, contact_grad, slip_grad = _body_contact_terms(
            i, x[i], current[i], points, body_displacement, normals,
            body_radius, body_stiffness, friction, epsilon)
        total += contact_grad + slip_grad
    gradient[i] = total


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def elasticity_gradient(
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    hinges: wp.array2d[wp.int32], bending_weight: wp.array[float],
    mu: float, bulk: float, slope: float,
    gradient: wp.array[wp.vec3],
):
    idx = wp.tid()
    nf = faces.shape[0]
    if idx < nf:
        i, j, k = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        _, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
            dm[idx, 0, 0], dm[idx, 1, 0], dm[idx, 0, 1], dm[idx, 1, 1],
            area[idx], mu, bulk, slope, False, True)
        wp.atomic_add(gradient, i, -g1 - g2)
        wp.atomic_add(gradient, j, g1)
        wp.atomic_add(gradient, k, g2)
        return
    hidx = idx - nf
    if hidx < hinges.shape[0]:
        h0, h1, h2, h3 = hinges[hidx, 0], hinges[hidx, 1], hinges[hidx, 2], hinges[hidx, 3]
        _, gi, gj, gk, gl = bending(x[h0], x[h1], x[h2], x[h3], bending_weight[hidx], False, True)
        wp.atomic_add(gradient, h0, gi)
        wp.atomic_add(gradient, h1, gj)
        wp.atomic_add(gradient, h2, gk)
        wp.atomic_add(gradient, h3, gl)


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint16_t lx, hx, ly, hy, lz, hz;
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lx) : "f"(lo[0]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hx) : "f"(-hi[0]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(ly) : "f"(lo[1]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hy) : "f"(-hi[1]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lz) : "f"(lo[2]));
    asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hz) : "f"(-hi[2]));
    uint32_t px = (uint32_t)lx | ((uint32_t)hx << 16u);
    uint32_t py = (uint32_t)ly | ((uint32_t)hy << 16u);
    uint32_t pz = (uint32_t)lz | ((uint32_t)hz << 16u);
    return wp::vec4i((int32_t)px, (int32_t)py, (int32_t)pz, 0);
#else
    return wp::vec4i(0, 0, 0, 0);
#endif
""")
def _pack_contact_box4(lo: wp.vec3, hi: wp.vec3) -> wp.vec4i: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    uint32_t a0 = (uint32_t)b0[0];
    uint32_t c0 = __byte_perm((uint32_t)b1[0], 0u, 0x1032u) ^ 0x80008000u;
    uint32_t a1 = (uint32_t)b0[1];
    uint32_t c1 = __byte_perm((uint32_t)b1[1], 0u, 0x1032u) ^ 0x80008000u;
    uint32_t a2 = (uint32_t)b0[2];
    uint32_t c2 = __byte_perm((uint32_t)b1[2], 0u, 0x1032u) ^ 0x80008000u;
    uint32_t r0, r1, r2;
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r0) : "r"(a0), "r"(c0));
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r1) : "r"(a1), "r"(c1));
    asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r2) : "r"(a2), "r"(c2));
    return ((r0 | r1 | r2) != 0u) ? 1 : 0;
#else
    return 0;
#endif
""")
def _box4_separated(b0: wp.vec4i, b1: wp.vec4i) -> wp.int32: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    if (idx < vert_boxes.shape[0]) {
        wp::vec3 p = x.data[idx];
        uint16_t lx, hx, ly, hy, lz, hz;
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lx) : "f"(p[0]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hx) : "f"(-p[0]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(ly) : "f"(p[1]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hy) : "f"(-p[1]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(lz) : "f"(p[2]));
        asm("cvt.rm.f16.f32 %0, %1;" : "=h"(hz) : "f"(-p[2]));
        vert_boxes.data[idx] = wp::vec4i(
            (int32_t)((uint32_t)lx | ((uint32_t)hx << 16u)),
            (int32_t)((uint32_t)ly | ((uint32_t)hy << 16u)),
            (int32_t)((uint32_t)lz | ((uint32_t)hz << 16u)),
            0);
    }
    if (reference.shape[0] == 0) return;
    auto f_to_ord = [](float f) {
        int bits = __float_as_int(f);
        return (bits >= 0) ? bits : (bits ^ 0x7FFFFFFF);
    };
    float d2 = 0.0f, sc = 1.0f;
    float lx = INFINITY, ly = INFINITY, lz = INFINITY;
    float hx = -INFINITY, hy = -INFINITY, hz = -INFINITY;
    if (idx < reference.shape[0]) {
        wp::vec3 p = x.data[idx];
        wp::vec3 ref = reference.data[idx];
        float rx = p[0] - ref[0], ry = p[1] - ref[1], rz = p[2] - ref[2];
        d2 = rx * rx + ry * ry + rz * rz;
        lx = hx = rx; ly = hy = ry; lz = hz = rz;
        sc = fmaxf(1.0f, fmaxf(fabsf(p[0]), fmaxf(fabsf(p[1]), fabsf(p[2]))));
        if (!isfinite(d2)) { d2 = INFINITY; lx = ly = lz = -INFINITY; hx = hy = hz = INFINITY; }
        if (!isfinite(sc)) sc = INFINITY;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        d2 = fmaxf(d2, __shfl_xor_sync(0xFFFFFFFFu, d2, offset));
        sc = fmaxf(sc, __shfl_xor_sync(0xFFFFFFFFu, sc, offset));
        lx = fminf(lx, __shfl_xor_sync(0xFFFFFFFFu, lx, offset));
        ly = fminf(ly, __shfl_xor_sync(0xFFFFFFFFu, ly, offset));
        lz = fminf(lz, __shfl_xor_sync(0xFFFFFFFFu, lz, offset));
        hx = fmaxf(hx, __shfl_xor_sync(0xFFFFFFFFu, hx, offset));
        hy = fmaxf(hy, __shfl_xor_sync(0xFFFFFFFFu, hy, offset));
        hz = fmaxf(hz, __shfl_xor_sync(0xFFFFFFFFu, hz, offset));
    }
    if ((threadIdx.x & 31) == 0) {
        if (d2 > 0.0f) atomicMax(drift_stats.data + 0, __float_as_int(d2));
        atomicMax(drift_stats.data + 1, __float_as_int(sc));
        if (isfinite(lx)) {
            atomicMin(drift_stats.data + 2, f_to_ord(lx));
            atomicMin(drift_stats.data + 3, f_to_ord(ly));
            atomicMin(drift_stats.data + 4, f_to_ord(lz));
            atomicMax(drift_stats.data + 5, f_to_ord(hx));
            atomicMax(drift_stats.data + 6, f_to_ord(hy));
            atomicMax(drift_stats.data + 7, f_to_ord(hz));
        }
    }
#endif
""")
def _update_drift_and_vert_boxes(idx: wp.int32, x: wp.array[wp.vec3], reference: wp.array[wp.vec3],
                                 vert_boxes: wp.array[wp.vec4i], drift_stats: wp.array[wp.int32]): ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    if (bucket_ends.shape[0] < 32 || bucket_radius <= 0.0f) return total;
    float d2 = __int_as_float(drift_stats.data[0]);
    float sc = __int_as_float(drift_stats.data[1]);
    if (!isfinite(d2) || !isfinite(sc)) return total;
    auto ord_to_f = [](int o) { return __int_as_float((o >= 0) ? o : (o ^ 0x7FFFFFFF)); };
    float wx = ord_to_f(drift_stats.data[5]) - ord_to_f(drift_stats.data[2]);
    float wy = ord_to_f(drift_stats.data[6]) - ord_to_f(drift_stats.data[3]);
    float wz = ord_to_f(drift_stats.data[7]) - ord_to_f(drift_stats.data[4]);
    float w_rel = sqrtf(fmaxf(0.0f, wx * wx + wy * wy + wz * wz));
    float d_bound = 2.0f * sqrtf(d2);
    if (isfinite(w_rel) && w_rel < d_bound) d_bound = w_rel;
    float eps = fmaxf(1.0e-6f, 4.0f * 1.1920929e-7f * sc);
    float cutoff = (contact_radius + d_bound) * 1.001f + 48.0f * eps + 1.0e-5f * sc;
    static const float fracs[16] = {
        0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
        0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
    };
    int k = 0;
    if (fracs[k + 8] * bucket_radius <= cutoff) k += 8;
    if (fracs[k + 4] * bucket_radius <= cutoff) k += 4;
    if (fracs[k + 2] * bucket_radius <= cutoff) k += 2;
    if (fracs[k + 1] * bucket_radius <= cutoff) k += 1;
    int lim = bucket_ends.data[(is_ee ? 16 : 0) + k];
    return (lim < total) ? lim : total;
#else
    return total;
#endif
""")
def _contact_bucket_limit(drift_stats: wp.array[wp.int32], bucket_ends: wp.array[wp.int32],
                          bucket_radius: wp.float32, contact_radius: wp.float32,
                          is_ee: wp.int32, total: wp.int32) -> wp.int32: ...


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    const bool is_ee = ((int)blockIdx.x >= vt_blocks);
    const int local_block = is_ee ? ((int)blockIdx.x - vt_blocks) : (int)blockIdx.x;
    const int num_blocks = is_ee ? ee_blocks : vt_blocks;
    if (local_block >= num_blocks) return;
    const int stride = num_blocks * 256;

    const int* ids_a_ptr = is_ee ? first_edges.data : vertices.data;
    const int* ids_b_ptr = is_ee ? second_edges.data : face_ids.data;
    const int4* ba_ptr = (const int4*)(is_ee ? edge_boxes.data : vert_boxes.data);
    const int4* bb_ptr = (const int4*)(is_ee ? edge_boxes.data : face_boxes.data);
    int* surv_ptr = is_ee ? csurv_ee.data : csurv_vt.data;
    const int surv_cap = is_ee ? (int)csurv_ee.shape[0] : (int)csurv_vt.shape[0];

    int total = is_ee ? (int)first_edges.shape[0] : (int)vertices.shape[0];
    if (pair_counts.shape[0] > 0) total = pair_counts.data[is_ee ? 1 : 0];
    int count = total;
    if (bucket_ends.shape[0] >= 32 && bucket_radius > 0.0f) {
        float d2 = __int_as_float(drift_stats.data[0]);
        float sc = __int_as_float(drift_stats.data[1]);
        if (isfinite(d2) && isfinite(sc)) {
            auto ord_to_f = [](int o) { return __int_as_float((o >= 0) ? o : (o ^ 0x7FFFFFFF)); };
            float wx = ord_to_f(drift_stats.data[5]) - ord_to_f(drift_stats.data[2]);
            float wy = ord_to_f(drift_stats.data[6]) - ord_to_f(drift_stats.data[3]);
            float wz = ord_to_f(drift_stats.data[7]) - ord_to_f(drift_stats.data[4]);
            float w_rel = sqrtf(fmaxf(0.0f, wx * wx + wy * wy + wz * wz));
            float d_bound = 2.0f * sqrtf(d2);
            if (isfinite(w_rel) && w_rel < d_bound) d_bound = w_rel;
            float eps = fmaxf(1.0e-6f, 4.0f * 1.1920929e-7f * sc);
            float cutoff = (contact_radius + d_bound) * 1.001f + 48.0f * eps + 1.0e-5f * sc;
            static const float fracs[16] = {
                0.0f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.36f, 0.42f,
                0.48f, 0.54f, 0.60f, 0.66f, 0.72f, 0.78f, 0.85f, 0.92f
            };
            int k = 0;
            if (fracs[k + 8] * bucket_radius <= cutoff) k += 8;
            if (fracs[k + 4] * bucket_radius <= cutoff) k += 4;
            if (fracs[k + 2] * bucket_radius <= cutoff) k += 2;
            if (fracs[k + 1] * bucket_radius <= cutoff) k += 1;
            int lim = bucket_ends.data[(is_ee ? 16 : 0) + k];
            if (lim < count) count = lim;
        }
    }

    const int lane = threadIdx.x & 31;
    const int cnt_slot = is_ee ? 9 : 8;
    const int ovf_bit = is_ee ? 2 : 1;
    for (int base = local_block * 256; base < count; base += stride) {
        int pair = base + threadIdx.x;
        bool ok = false;
        if (pair < count) {
            int ia = __ldg(ids_a_ptr + pair);
            int ib = __ldg(ids_b_ptr + pair);
            int4 b0 = __ldg(ba_ptr + ia);
            int4 b1 = __ldg(bb_ptr + ib);
            uint32_t a0 = (uint32_t)b0.x;
            uint32_t c0 = __byte_perm((uint32_t)b1.x, 0u, 0x1032u) ^ 0x80008000u;
            uint32_t a1 = (uint32_t)b0.y;
            uint32_t c1 = __byte_perm((uint32_t)b1.y, 0u, 0x1032u) ^ 0x80008000u;
            uint32_t a2 = (uint32_t)b0.z;
            uint32_t c2 = __byte_perm((uint32_t)b1.z, 0u, 0x1032u) ^ 0x80008000u;
            uint32_t r0, r1, r2;
            asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r0) : "r"(a0), "r"(c0));
            asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r1) : "r"(a1), "r"(c1));
            asm("set.gt.f16x2.f16x2 %0, %1, %2;" : "=r"(r2) : "r"(a2), "r"(c2));
            ok = ((r0 | r1 | r2) == 0u);
        }
        unsigned mask = __ballot_sync(0xFFFFFFFFu, ok);
        if (mask) {
            int n_hits = __popc(mask);
            int r = __popc(mask & ((1u << lane) - 1u));
            int slot_base = 0;
            if (lane == 0) slot_base = atomicAdd(drift_stats.data + cnt_slot, n_hits);
            slot_base = __shfl_sync(0xFFFFFFFFu, slot_base, 0);
            if (ok) {
                int pos = slot_base + r;
                if (pos < surv_cap) surv_ptr[pos] = pair;
                else atomicOr(drift_stats.data + 10, ovf_bit);
            }
        }
    }
#else
    if (gid == 0) {
        if (vt_blocks > 0) drift_stats.data[10] |= 1;
        if (ee_blocks > 0) drift_stats.data[10] |= 2;
    }
#endif
""")
def _cross_contact_filter_impl(
    gid: wp.int32,
    vert_boxes: wp.array[wp.vec4i], face_boxes: wp.array[wp.vec4i], edge_boxes: wp.array[wp.vec4i],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    pair_counts: wp.array[wp.int32], drift_stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: wp.float32, contact_radius: wp.float32,
    vt_blocks: wp.int32, ee_blocks: wp.int32,
    csurv_vt: wp.array[wp.int32], csurv_ee: wp.array[wp.int32],
): ...


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def build_primitive_boxes(
    x: wp.array[wp.vec3], reference: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vert_boxes: wp.array[wp.vec4i], face_boxes: wp.array[wp.vec4i], edge_boxes: wp.array[wp.vec4i],
    v_threads: int, nf: int, ne: int,
    radius: float, drift_stats: wp.array[wp.int32],
):
    tid = wp.tid()
    if tid < v_threads:
        _update_drift_and_vert_boxes(tid, x, reference, vert_boxes, drift_stats)
        return
    fidx = tid - v_threads
    if fidx < nf:
        a, b, c = x[faces[fidx, 0]], x[faces[fidx, 1]], x[faces[fidx, 2]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        mag = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
        pad = radius + 48.0 * separation_eps(mag + radius) + 1.0e-5 * mag
        p = wp.vec3(pad, pad, pad)
        face_boxes[fidx] = _pack_contact_box4(lo - p, hi + p)
        return
    eidx = fidx - nf
    if eidx < ne:
        ea, eb = x[edges[eidx, 0]], x[edges[eidx, 1]]
        lo = wp.min(ea, eb)
        hi = wp.max(ea, eb)
        mag = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
        pad = 0.5 * radius + 24.0 * separation_eps(mag + radius) + 1.0e-5 * mag
        p = wp.vec3(pad, pad, pad)
        edge_boxes[eidx] = _pack_contact_box4(lo - p, hi + p)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cross_contact_filter(
    vert_boxes: wp.array[wp.vec4i], face_boxes: wp.array[wp.vec4i], edge_boxes: wp.array[wp.vec4i],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    pair_counts: wp.array[int], drift_stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: float, contact_radius: float,
    vt_blocks: int, ee_blocks: int,
    csurv_vt: wp.array[wp.int32], csurv_ee: wp.array[wp.int32],
):
    _cross_contact_filter_impl(
        wp.tid(), vert_boxes, face_boxes, edge_boxes,
        vertices, face_ids, first_edges, second_edges,
        pair_counts, drift_stats, bucket_ends, bucket_radius, contact_radius,
        vt_blocks, ee_blocks, csurv_vt, csurv_ee,
    )


@wp.func
def _scatter_contact_gradient(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
    gradient: wp.array[wp.vec3],
):
    active, _, _, contact_force, slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon)
    if active:
        force = contact_force + slip_gradient
        for corner in range(4):
            wp.atomic_add(gradient, ids[corner], weights[corner] * force)


@wp.func
def _eval_cloth_vt_pair(
    pair: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float,
    gradient: wp.array[wp.vec3],
):
    v_id = int(vertices[pair])
    face = int(face_ids[pair])
    ids = wp.vec4i(v_id, faces[face, 0], faces[face, 1], faces[face, 2])
    hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
    if hit:
        weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
        _scatter_contact_gradient(separation, ids, weights, x, current, radius, stiffness, friction, epsilon, gradient)


@wp.func
def _eval_cloth_ee_pair(
    row: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    gradient: wp.array[wp.vec3],
):
    first, second = int(first_edges[row]), int(second_edges[row])
    ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
    hit, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
    if hit:
        weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
        _scatter_contact_gradient(separation, ids, weights, x, current, radius, stiffness, friction, epsilon, gradient)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_vt_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vert_boxes: wp.array[wp.vec4i], face_boxes: wp.array[wp.vec4i], edge_boxes: wp.array[wp.vec4i],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    pair_counts: wp.array[int], drift_stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: float,
    csurv_vt: wp.array[wp.int32], csurv_ee: wp.array[wp.int32],
    vt_threads: int, ee_threads: int,
    gradient: wp.array[wp.vec3],
):
    tid = wp.tid()
    if tid < vt_threads:
        if (drift_stats[10] & 1) == 0:
            n_surv = drift_stats[8]
            if tid >= n_surv:
                return
            for k in range(tid, n_surv, vt_threads):
                _eval_cloth_vt_pair(
                    int(csurv_vt[k]), x, current, faces, vertices, face_ids,
                    radius, stiffness, friction, epsilon, gradient,
                )
            return
        vertex_count = vertices.shape[0]
        if pair_counts.shape[0] > 0:
            vertex_count = int(pair_counts[0])
        vertex_count = _contact_bucket_limit(drift_stats, bucket_ends, bucket_radius, radius, 0, vertex_count)
        for pair in range(tid, vertex_count, vt_threads):
            v_id = int(vertices[pair])
            face = int(face_ids[pair])
            if _box4_separated(vert_boxes[v_id], face_boxes[face]) == 0:
                _eval_cloth_vt_pair(
                    pair, x, current, faces, vertices, face_ids,
                    radius, stiffness, friction, epsilon, gradient,
                )
        return

    etid = tid - vt_threads
    if etid < ee_threads:
        if (drift_stats[10] & 2) == 0:
            n_surv = drift_stats[9]
            if etid >= n_surv:
                return
            for k in range(etid, n_surv, ee_threads):
                _eval_cloth_ee_pair(
                    int(csurv_ee[k]), x, current, edges, first_edges, second_edges,
                    radius, stiffness, friction, epsilon, edge_epsilon, gradient,
                )
            return
        edge_count = first_edges.shape[0]
        if pair_counts.shape[0] > 0:
            edge_count = int(pair_counts[1])
        edge_count = _contact_bucket_limit(drift_stats, bucket_ends, bucket_radius, radius, 1, edge_count)
        for row in range(etid, edge_count, ee_threads):
            first, second = int(first_edges[row]), int(second_edges[row])
            if _box4_separated(edge_boxes[first], edge_boxes[second]) == 0:
                _eval_cloth_ee_pair(
                    row, x, current, edges, first_edges, second_edges,
                    radius, stiffness, friction, epsilon, edge_epsilon, gradient,
                )


@wp.func
def _eval_combined_vt_pair(
    pair: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    nv: int, nf: int,
    cloth_radius: float, cloth_stiffness: float, cloth_friction: float,
    body_radius: float, body_stiffness: float, body_friction: float,
    epsilon: float, gradient: wp.array[wp.vec3],
):
    v_id = int(vertices[pair])
    face = int(face_ids[pair])
    is_cc = (v_id < nv) and (face < nf)
    stiffness = cloth_stiffness if is_cc else body_stiffness
    if stiffness != 0.0:
        radius = cloth_radius if is_cc else body_radius
        friction = cloth_friction if is_cc else body_friction
        ids = wp.vec4i(v_id, faces[face, 0], faces[face, 1], faces[face, 2])
        hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
        if hit:
            weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
            _scatter_contact_gradient(separation, ids, weights, x, current, radius, stiffness, friction, epsilon, gradient)


@wp.func
def _eval_combined_ee_pair(
    row: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    ne: int,
    cloth_radius: float, cloth_stiffness: float, cloth_friction: float,
    body_radius: float, body_stiffness: float, body_friction: float,
    epsilon: float, edge_epsilon: float, gradient: wp.array[wp.vec3],
):
    first, second = int(first_edges[row]), int(second_edges[row])
    is_cc = (first < ne) and (second < ne)
    stiffness = cloth_stiffness if is_cc else body_stiffness
    if stiffness != 0.0:
        radius = cloth_radius if is_cc else body_radius
        friction = cloth_friction if is_cc else body_friction
        ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
        hit, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
        if hit:
            weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
            _scatter_contact_gradient(separation, ids, weights, x, current, radius, stiffness, friction, epsilon, gradient)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def combined_vt_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vert_boxes: wp.array[wp.vec4i], face_boxes: wp.array[wp.vec4i], edge_boxes: wp.array[wp.vec4i],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    nv: int, nf: int, ne: int,
    cloth_radius: float, cloth_stiffness: float, cloth_friction: float,
    body_radius: float, body_stiffness: float, body_friction: float,
    epsilon: float, edge_epsilon: float,
    pair_counts: wp.array[int], drift_stats: wp.array[wp.int32],
    bucket_ends: wp.array[wp.int32], bucket_radius: float,
    csurv_vt: wp.array[wp.int32], csurv_ee: wp.array[wp.int32],
    vt_threads: int, ee_threads: int,
    gradient: wp.array[wp.vec3],
):
    tid = wp.tid()
    max_r = wp.max(cloth_radius, body_radius)
    if tid < vt_threads:
        if (drift_stats[10] & 1) == 0:
            n_surv = drift_stats[8]
            if tid >= n_surv:
                return
            for k in range(tid, n_surv, vt_threads):
                _eval_combined_vt_pair(
                    int(csurv_vt[k]), x, current, faces, vertices, face_ids, nv, nf,
                    cloth_radius, cloth_stiffness, cloth_friction,
                    body_radius, body_stiffness, body_friction, epsilon, gradient,
                )
            return
        vertex_count = vertices.shape[0]
        if pair_counts.shape[0] > 0:
            vertex_count = int(pair_counts[0])
        vertex_count = _contact_bucket_limit(drift_stats, bucket_ends, bucket_radius, max_r, 0, vertex_count)
        for pair in range(tid, vertex_count, vt_threads):
            v_id = int(vertices[pair])
            face = int(face_ids[pair])
            if _box4_separated(vert_boxes[v_id], face_boxes[face]) == 0:
                _eval_combined_vt_pair(
                    pair, x, current, faces, vertices, face_ids, nv, nf,
                    cloth_radius, cloth_stiffness, cloth_friction,
                    body_radius, body_stiffness, body_friction, epsilon, gradient,
                )
        return

    etid = tid - vt_threads
    if etid < ee_threads:
        if (drift_stats[10] & 2) == 0:
            n_surv = drift_stats[9]
            if etid >= n_surv:
                return
            for k in range(etid, n_surv, ee_threads):
                _eval_combined_ee_pair(
                    int(csurv_ee[k]), x, current, edges, first_edges, second_edges, ne,
                    cloth_radius, cloth_stiffness, cloth_friction,
                    body_radius, body_stiffness, body_friction, epsilon, edge_epsilon, gradient,
                )
            return
        edge_count = first_edges.shape[0]
        if pair_counts.shape[0] > 0:
            edge_count = int(pair_counts[1])
        edge_count = _contact_bucket_limit(drift_stats, bucket_ends, bucket_radius, max_r, 1, edge_count)
        for row in range(etid, edge_count, ee_threads):
            first, second = int(first_edges[row]), int(second_edges[row])
            if _box4_separated(edge_boxes[first], edge_boxes[second]) == 0:
                _eval_combined_ee_pair(
                    row, x, current, edges, first_edges, second_edges, ne,
                    cloth_radius, cloth_stiffness, cloth_friction,
                    body_radius, body_stiffness, body_friction, epsilon, edge_epsilon, gradient,
                )


@wp.struct
class EnergyTrajectory:
    count: int
    gravity: float
    body_radius: float
    cloth_radius: float
    edge_epsilon: float
    dt: float
    epsilon: float
    x: wp.array[wp.vec3]
    inertial: wp.array[wp.vec3]
    current: wp.array[wp.vec3]
    mass: wp.array[float]
    faces: wp.array2d[wp.int32]
    dm: wp.array3d[float]
    area: wp.array[float]
    hinges: wp.array2d[wp.int32]
    bending_weight: wp.array[float]
    edges: wp.array2d[wp.int32]
    vertices: wp.array[wp.int32]
    face_ids: wp.array[wp.int32]
    first_edges: wp.array[wp.int32]
    second_edges: wp.array[wp.int32]
    points: wp.array2d[wp.vec3]
    body_displacement: wp.array2d[wp.vec3]
    normals: wp.array2d[wp.vec3]
    mu: float
    bulk: float
    slope: float
    body_friction: float
    cloth_friction: float
    body_k: float
    cloth_k: float
    values: wp.array2d[float]
    gradients: wp.array2d[wp.vec3]
    summed_gradient: wp.array[wp.vec3]


@wp.func
def trajectory_energy(index: int, t: EnergyTrajectory, gradients: bool):
    if index < t.x.shape[0]:
        vertex_energy(index, t.x, t.inertial, t.current, t.mass, t.dt, t.gravity,
                      t.points, t.body_displacement, t.normals, t.body_radius, t.body_k,
                      t.body_friction, t.epsilon, t.values, t.gradients, gradients)
    if index < t.faces.shape[0]:
        stretching_energy(index, t.x, t.faces, t.dm, t.area, t.mu, t.bulk,
                          t.slope, t.values, t.gradients, gradients)
    if index < t.hinges.shape[0]:
        bending_energy(index, t.x, t.hinges, t.bending_weight, t.values, t.gradients, gradients)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        cloth_energy(index, t.vertices.shape[0], t.x, t.current, t.faces, t.edges, t.vertices,
                     t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.cloth_k,
                     t.cloth_friction, t.epsilon, t.edge_epsilon, t.values, t.gradients, gradients)


@wp.func
def trajectory_gradient(index: int, t: EnergyTrajectory):
    if index < t.x.shape[0]:
        total = t.mass[index] * (t.x[index] - t.inertial[index]) / (t.dt * t.dt)
        total[1] += t.gravity * t.mass[index]
        if t.points.shape[0] > 0:
            _, _, contact_grad, slip_grad = _body_contact_terms(
                index, t.x[index], t.current[index], t.points, t.body_displacement, t.normals,
                t.body_radius, t.body_k, t.body_friction, t.epsilon)
            total += contact_grad + slip_grad
        wp.atomic_add(t.summed_gradient, index, total)
    if index < t.faces.shape[0]:
        i, j, k = t.faces[index, 0], t.faces[index, 1], t.faces[index, 2]
        _, g1, g2 = stretching(t.x[j] - t.x[i], t.x[k] - t.x[i],
            t.dm[index, 0, 0], t.dm[index, 1, 0], t.dm[index, 0, 1], t.dm[index, 1, 1],
            t.area[index], t.mu, t.bulk, t.slope, False, True)
        wp.atomic_add(t.summed_gradient, i, -g1 - g2)
        wp.atomic_add(t.summed_gradient, j, g1)
        wp.atomic_add(t.summed_gradient, k, g2)
    if index < t.hinges.shape[0]:
        h0, h1, h2, h3 = t.hinges[index, 0], t.hinges[index, 1], t.hinges[index, 2], t.hinges[index, 3]
        _, gi, gj, gk, gl = bending(t.x[h0], t.x[h1], t.x[h2], t.x[h3], t.bending_weight[index], False, True)
        wp.atomic_add(t.summed_gradient, h0, gi)
        wp.atomic_add(t.summed_gradient, h1, gj)
        wp.atomic_add(t.summed_gradient, h2, gk)
        wp.atomic_add(t.summed_gradient, h3, gl)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        hit, separation, ids, weights = _resolve_cloth_pair(
            index, t.vertices.shape[0], t.x, t.faces, t.edges,
            t.vertices, t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.edge_epsilon)
        if hit:
            _scatter_contact_gradient(
                separation, ids, weights, t.x, t.current,
                t.cloth_radius, t.cloth_k, t.cloth_friction, t.epsilon, t.summed_gradient)


@wp.func
def trajectory_total_energy(index: int, t: EnergyTrajectory):
    e_sum = float(0.0)
    if index < t.x.shape[0]:
        displacement = t.x[index] - t.inertial[index]
        inv_dt2 = 1.0 / (t.dt * t.dt)
        m = t.mass[index]
        e_sum += 0.5 * m * wp.dot(displacement, displacement) * inv_dt2
        e_sum += t.gravity * m * t.x[index][1]
        total = m * displacement * inv_dt2
        total[1] += t.gravity * m
        if t.points.shape[0] > 0:
            energy, work, contact_grad, slip_grad = _body_contact_terms(
                index, t.x[index], t.current[index], t.points, t.body_displacement, t.normals,
                t.body_radius, t.body_k, t.body_friction, t.epsilon)
            e_sum += energy + work
            total += contact_grad + slip_grad
        wp.atomic_add(t.summed_gradient, index, total)
    if index < t.faces.shape[0]:
        i, j, k = t.faces[index, 0], t.faces[index, 1], t.faces[index, 2]
        value, g1, g2 = stretching(t.x[j] - t.x[i], t.x[k] - t.x[i],
            t.dm[index, 0, 0], t.dm[index, 1, 0], t.dm[index, 0, 1], t.dm[index, 1, 1],
            t.area[index], t.mu, t.bulk, t.slope, True, True)
        e_sum += value
        wp.atomic_add(t.summed_gradient, i, -g1 - g2)
        wp.atomic_add(t.summed_gradient, j, g1)
        wp.atomic_add(t.summed_gradient, k, g2)
    if index < t.hinges.shape[0]:
        h0, h1, h2, h3 = t.hinges[index, 0], t.hinges[index, 1], t.hinges[index, 2], t.hinges[index, 3]
        value, gi, gj, gk, gl = bending(t.x[h0], t.x[h1], t.x[h2], t.x[h3], t.bending_weight[index], True, True)
        e_sum += value
        wp.atomic_add(t.summed_gradient, h0, gi)
        wp.atomic_add(t.summed_gradient, h1, gj)
        wp.atomic_add(t.summed_gradient, h2, gk)
        wp.atomic_add(t.summed_gradient, h3, gl)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        hit, separation, ids, weights = _resolve_cloth_pair(
            index, t.vertices.shape[0], t.x, t.faces, t.edges,
            t.vertices, t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.edge_epsilon)
        if hit:
            active, value, work, contact_force, slip_gradient = _cloth_contact_terms(
                separation, ids, weights, t.x, t.current,
                t.cloth_radius, t.cloth_k, t.cloth_friction, t.epsilon)
            if active:
                e_sum += value + work
                force = contact_force + slip_gradient
                for corner in range(4):
                    wp.atomic_add(t.summed_gradient, ids[corner], weights[corner] * force)
            elif not wp.isfinite(value):
                e_sum += value
    if e_sum != 0.0 or not wp.isfinite(e_sum):
        wp.atomic_add(t.values, 0, index % t.values.shape[1], e_sum)


@wp.kernel(grid_stride=True)
def physical_values(t: EnergyTrajectory):
    trajectory_energy(wp.tid(), t, False)


@wp.kernel(grid_stride=True)
def physical_energy(t: EnergyTrajectory):
    trajectory_energy(wp.tid(), t, True)
