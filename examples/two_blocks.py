"""Measure how pulling one tetrahedral block affects a disconnected block.

Run from the repository root: python -m examples.two_blocks
Add --video outputs/two_blocks.mp4 for a replay (Pillow, DejaVu Sans, FFmpeg).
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
CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "2026-12-05.pt"


@torch.no_grad()
def simulate():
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
    config = SolverConfig(iterations=ITERATIONS, dat=False, cuda_graph=False)
    solver = Solver(model, network, tets.new_empty((0, 3)), config=config)

    # Same spring in every run. Only the target on A's outer face changes.
    grip = int(np.argmin(np.linalg.norm(cube - [0, 0.05, 0.05], axis=1)))
    ids = tets.new_tensor([grip])
    solver.energy = StitchEnergy(solver.energy, tets.new_empty((0, 3)), rest.new_empty(0), 0.0, ids, 200.0)
    empty = rest.new_empty((0, 3))

    def rollout(distance):
        state = State(rest.clone(), torch.zeros_like(rest))
        target = rest[ids] - rest.new_tensor([distance, 0, 0])
        control = Control(empty, empty, attachment_targets=target)
        frames = [state.positions.clone()]
        for _ in range(STEPS):
            solver.step(state, control, compute_energy=False)
            frames.append(state.positions.clone())
        points = torch.stack(frames).cpu().numpy()
        gap = points[:, n:, 0].min(1) - points[:, :n, 0].max(1)
        if not np.isfinite(points).all() or (gap <= 0).any():
            raise RuntimeError("Invalid positions or overlapping block bounds")
        return points

    def difference(a, b):
        # Compare corresponding B vertices at the same step, not to rest.
        return np.linalg.norm(a[:, n:] - b[:, n:], axis=2).max(axis=1) * 1000

    control = rollout(0.0)
    repeat = rollout(0.0)
    pulled = rollout(PULL)
    delta = difference(pulled, control)
    print(f"Checkpoint: {CHECKPOINT.name}, {ITERATIONS} iterations/step, dt={DT:g} s")
    noise = difference(repeat, control)
    print(f"B, repeated control, peak difference: {noise.max():.6f} mm")
    print("Step, max B difference from no-pull run (mm)")
    for i in (1, 5, 10, 20, STEPS):
        print(f"{i}, {delta[i]:.6f}")
    print(f"Peak: {delta.max():.6f} mm at step {delta.argmax()}")
    return pulled, control, model.faces.cpu().numpy(), grip, delta, noise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Optional MP4 replay")
    args = parser.parse_args()
    result = simulate()
    if args.video:
        from examples.render_two_blocks import render

        args.video.parent.mkdir(parents=True, exist_ok=True)
        render(args.video, *result, dt=DT, pull=PULL, iterations=ITERATIONS)


if __name__ == "__main__":
    main()
