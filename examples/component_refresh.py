"""Does changing A's initial velocity change a distant, freely translating B?

    python -m examples.component_refresh
    python -m examples.component_refresh --iterations 30 --trials 8
    python -m examples.component_refresh --video outputs/component_refresh.mp4

Both blocks move apart. Only A's initial velocity differs between the paired
runs. Use the release checkpoint, per-component scaling and full Solver.step
calls, not prescribed optimizer proposals. No gravity, damping or contact
forces. The optional replay needs Pillow, DejaVu Sans and FFmpeg.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from examples.scenes import _cuboid_tets
from examples.two_blocks import CHECKPOINT, DT, ITERATIONS
from nedo.config import (
    PhysicsConfig,
    SolverConfig,
    TetMaterial,
    inference_weights,
    load_checkpoint,
    resolve_device,
)
from nedo.model import TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

A_SPEED = -1.2
B_SPEED = 0.72


class Recorder(Solver):
    """Observe the predictor and accepted iterates on the non-graph path."""

    def prepare(self, state, control):
        super().prepare(state, control)
        self.frames.append(state.candidate.clone())

    def accept(self, state, result):
        super().accept(state, result)
        self.frames.append(state.candidate.clone())


@torch.no_grad()
def simulate(iterations, trials):
    device = resolve_device()
    weights = inference_weights(load_checkpoint(CHECKPOINT))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])

    cube, cells = _cuboid_tets(4, 4, 4, 0.025)
    n = len(cube)
    rest = torch.tensor(np.vstack((cube, cube + [0.2, 0, 0])), dtype=torch.float32, device=device)
    tets = torch.tensor(np.vstack((cells, cells + n)), dtype=torch.long, device=device)
    physics = PhysicsConfig(
        dt=DT, gravity=0.0, damping_rate=0.0, body_contact_stiffness=0.0, cloth_contact_stiffness=0.0
    )
    material = TetMaterial(density=1000.0, young_modulus=100000.0, poisson_ratio=0.3, lame_shift=False)
    model = TetModelBuilder(rest, tets).build(material, physics)
    empty = rest.new_empty((0, 3))
    control = Control(empty, empty)
    connectivity = tets.cpu().numpy()

    def rollout(solver, speed):
        state = State(rest.clone(), torch.zeros_like(rest))
        state.velocity[:n, 0] = speed
        state.velocity[n:, 0] = B_SPEED
        solver.frames = [state.positions.clone()]
        shift = None
        for step in range(2):
            solver.step(state, control, compute_energy=False)
            if step == 0 and solver.config.reuse_contacts:
                # At the end of step one, did a refresh also reset B's reference?
                reference = state.collision_snapshot.reference[n:]
                shift = (reference - rest[n:]).mean(dim=0)[0].item()

        x = torch.stack(solver.frames).cpu().numpy()
        assert len(x) == 1 + 2 * (iterations + 1)
        np.testing.assert_array_equal(x[-1], state.positions.cpu().numpy())
        gap = (x[:, n:, 0].min(axis=1) - x[:, :n, 0].max(axis=1)).min()
        a, b, c, d = x[:, connectivity].transpose(2, 0, 1, 3)
        volumes = np.einsum("...i,...i->...", np.cross(b - a, c - a), d - a)
        if not np.isfinite(x).all() or gap <= solver.config.query_radius or not (volumes > 0).all():
            raise RuntimeError(
                "Invalid rollout: non-finite positions, insufficient separation or inverted tetrahedra"
            )
        return x, gap, shift

    def difference(x, y):
        return 1000 * np.linalg.norm(x[:, n:] - y[:, n:], axis=-1).max(axis=1)

    end1 = iterations + 1
    print(f"{CHECKPOINT.name}, component scaling, {iterations} iterations, two steps at {1 / DT:g} Hz")
    cases = []
    for dat, reuse in ((True, True), (True, False), (False, False)):
        config = SolverConfig(
            iterations=iterations,
            scale_scope="component",
            dat=dat,
            reuse_contacts=reuse,
            cuda_graph=False,
            query_radius=0.02,
            dat_gamma=0.85,
        )
        solver = Recorder(model, network, tets.new_empty((0, 3)), config=config)
        if solver.graph.num_components != 2:
            raise RuntimeError("Expected two mesh components")
        print(f"DAT={dat}, reuse_contacts={reuse}")
        stats = []
        for trial in range(trials):
            still, gap0, ref0 = rollout(solver, 0.0)
            repeat, gap1, _ = rollout(solver, 0.0)
            moving, gap2, ref1 = rollout(solver, A_SPEED)
            delta = difference(moving, still)
            noise = difference(repeat, still)
            stats.append(
                [delta[end1], delta[end1 + 1], noise[end1 + 1], delta[-1], noise[-1], 1000 * min(gap0, gap1, gap2)]
            )
            if trial == 0:
                if reuse:
                    print(f"  Step 1 B snapshot shift, A still / moving: {1000 * ref0:.5f} / {1000 * ref1:.5f} mm")
                cases.append((still, moving, delta, noise))
        print(
            "  B max vertex difference (mm): end 1, predictor 2, repeat predictor 2, end 2, repeat end 2, min gap"
        )
        print("  Min / median / max:", np.percentile(stats, [0, 50, 100], axis=0).round(6))
    return cases, model.faces.cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--trials", type=int, default=1, help="Render the first trial and summarize all trials")
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    if min(args.iterations, args.trials) < 1:
        parser.error("Use positive iterations and trials")
    cases, faces = simulate(args.iterations, args.trials)
    if args.video:
        from examples.render_component_refresh import render

        args.video.parent.mkdir(parents=True, exist_ok=True)
        render(args.video, cases, faces, DT, args.iterations, A_SPEED, B_SPEED)
