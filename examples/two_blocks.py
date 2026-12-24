"""Measure how pulling one tetrahedral block affects a disconnected block.

From the repository root, using the release checkpoint and CUDA environment:
    python -m examples.two_blocks --cycles 24 --video outputs/NeDO_disconnected_blocks.mp4
    python -m examples.two_blocks --cycles 24 --iterations 5 --trials 8
    python -m examples.two_blocks --cycles 24 --iterations 15 --trials 8
    python -m examples.two_blocks --cycles 24 --scale-scope global

Defaults to `--scale-scope component` (per-component normalization and step scale);
pass `--scale-scope global` to reproduce the cross-body coupling under global scaling.
Only the optional video requires Pillow, DejaVu Sans and FFmpeg with libx264.
The gray mesh is block B from a separate run with the spring target at rest.
Without --cycles this runs the original 40-step, constant spring target test.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from examples.scenes import _cuboid_tets
from nedo.config import (
    PhysicsConfig,
    SolverConfig,
    TetMaterial,
    inference_weights,
    load_checkpoint,
    resolve_device,
)
from nedo.energy import StitchEnergy
from nedo.model import TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

DT = 1 / 120
STEPS = 40
ITERATIONS = 5
PULL = 0.15  # metres, away from B
SCALE_SCOPE = "component"
CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "2026-12-05.pt"


@torch.no_grad()
def simulate(cycles=0, iterations=ITERATIONS, trials=1, scale_scope=SCALE_SCOPE):
    device = resolve_device()
    weights = inference_weights(load_checkpoint(CHECKPOINT))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])

    # One scene, two copies of the same mesh, no shared vertices or edges.
    cube, cells = _cuboid_tets(4, 4, 4, 0.025)
    n = len(cube)
    rest = torch.tensor(np.vstack((cube, cube + [0.2, 0, 0])), dtype=torch.float32, device=device)
    tets = torch.tensor(np.vstack((cells, cells + n)), device=device)
    physics = PhysicsConfig(
        dt=DT,
        gravity=0.0,
        damping_rate=8.0,
        body_contact_stiffness=0.0,
        cloth_contact_stiffness=0.0,
    )
    material = TetMaterial(density=1000.0, young_modulus=100000.0, poisson_ratio=0.3, lame_shift=False)
    model = TetModelBuilder(rest, tets).build(material, physics)
    assert ((model.graph_edges[:, 0] < n) == (model.graph_edges[:, 1] < n)).all()
    config = SolverConfig(iterations=iterations, dat=False, cuda_graph=False, scale_scope=scale_scope)
    solver = Solver(model, network, tets.new_empty((0, 3)), config=config)

    # Same spring in every run. Only the target on A's outer face changes.
    grip = int(np.argmin(np.linalg.norm(cube - [0, 0.05, 0.05], axis=1)))
    ids = tets.new_tensor([grip])
    solver.energy = StitchEnergy(solver.energy, tets.new_empty((0, 3)), rest.new_empty(0), 0.0, ids, 200.0)
    empty = rest.new_empty((0, 3))

    # Each half-second cycle smoothly moves the spring target out and back.
    if cycles:
        t = np.arange(1, cycles * 60 + 1) * DT
        distances = PULL * np.sin(2 * np.pi * t) ** 2
    else:
        distances = np.full(STEPS, PULL)
    targets = rest[ids] - rest.new_tensor(distances[:, None, None] * [1, 0, 0])
    still = rest[ids].expand_as(targets)

    def rollout(schedule):
        state = State(rest.clone(), torch.zeros_like(rest))
        frames = [state.positions.clone()]
        for target in schedule:
            control = Control(empty, empty, attachment_targets=target)
            solver.step(state, control, compute_energy=False)
            frames.append(state.positions.clone())
        trajectory = torch.stack(frames)
        # Check orientation after every step, including during the pull.
        a, b, c, d = trajectory[:, tets].unbind(2)
        volumes = (torch.linalg.cross(b - a, c - a) * (d - a)).sum(-1)
        min_ratio = float((volumes / volumes[0]).amin())
        if min_ratio <= 0:
            raise RuntimeError("A tetrahedron inverted")
        points = trajectory.cpu().numpy()
        gap = points[:, n:, 0].min(1) - points[:, :n, 0].max(1)
        if not np.isfinite(points).all() or (gap <= 0).any():
            raise RuntimeError("Invalid positions or overlapping block bounds")
        return points, gap.min() * 1000, min_ratio

    def difference(a, b):
        # Compare corresponding B vertices at the same step, not to rest.
        return np.linalg.norm(a[:, n:] - b[:, n:], axis=2).max(axis=1) * 1000

    mass = model.vertex_mass[n:].cpu().numpy().astype(float)
    mass /= mass.sum()

    def centre(points):
        return np.einsum("v,tvc->tc", mass, points[:, n:])

    print(f"Checkpoint: {CHECKPOINT.name}, {iterations} iterations/step, dt={DT:g} s, scale_scope={scale_scope}")
    results = []
    for trial in range(trials):
        control, gap0, vol0 = rollout(still)
        repeat, gap1, vol1 = rollout(still)
        pulled, gap2, vol2 = rollout(targets)
        delta = difference(pulled, control)
        noise = difference(repeat, control)
        active, passive = centre(pulled), centre(control)
        shift = (active - passive) * 1000
        drift = (passive - passive[0]) * 1000
        results.append(
            [
                np.linalg.norm(shift[-1]),
                np.linalg.norm(drift[-1]),
                noise.max(),
                min(gap0, gap1, gap2),
                min(vol0, vol1, vol2),
            ]
        )
        print(f"Trial {trial + 1}: max B vertex difference {delta.max():.4f} mm, repeat {noise.max():.4f} mm")
        print(f"Final B centre difference (mm): {shift[-1].round(3)}, control drift: {drift[-1].round(3)}")
        if trial == 0:
            print("Step, max B vertex difference (mm), B center difference vector (mm)")
            for i in range(0, len(delta), 60) if cycles else (1, 5, 10, 20, STEPS):
                print(f"{i}, {delta[i]:.6f}, {shift[i].round(2)}")
            first = (
                pulled,
                control,
                model.faces.cpu().numpy(),
                grip,
                targets.cpu().numpy()[:, 0],
                active,
                passive,
            )
    print(
        "Final COM separation (mm), control drift (mm), peak repeat vertex error (mm), min gap (mm), min volume ratio"
    )
    print("Min / median / max:", np.percentile(results, [0, 50, 100], axis=0).round(4))
    return first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Optional MP4 replay")
    parser.add_argument("--cycles", type=int, default=0, help="Repeat the pull at 2 Hz")
    parser.add_argument("--trials", type=int, default=1, help="Render the first trial and report all trials")
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument(
        "--scale-scope",
        choices=("global", "component"),
        default=SCALE_SCOPE,
        help="Normalization/scale scope (default: component; use global to reproduce coupling)",
    )
    args = parser.parse_args()
    if args.cycles < 0 or min(args.trials, args.iterations) < 1:
        parser.error("Use nonnegative cycles and positive trials and iterations")
    result = simulate(args.cycles, args.iterations, args.trials, scale_scope=args.scale_scope)
    if args.video:
        from examples.render_two_blocks import render

        args.video.parent.mkdir(parents=True, exist_ok=True)
        render(args.video, *result, dt=DT, iterations=args.iterations, scale_scope=args.scale_scope)


if __name__ == "__main__":
    main()
