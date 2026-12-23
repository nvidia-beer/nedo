"""Optional comparison view for the disconnected blocks example."""

import subprocess
from functools import cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(output, pulled, control, faces, grip, delta, noise, *, dt, pull, iterations):
    fps, gain = 5, 25
    n = pulled.shape[1] // 2
    b_faces = faces[faces[:, 0] >= n] - n
    reference = control[:, n:]
    # Amplify only the between-run difference, never the control's own drift.
    overlay = reference + gain * (pulled[:, n:] - reference)
    eye = np.array([-0.38, 0.36, 1.0])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 1, 0], eye)
    right /= np.linalg.norm(right)
    camera = np.stack([right, np.cross(right, eye), eye], axis=1)
    background, white, grey, rule = "#0b1422", "#f5f8ff", "#b2c2d8", "#33445e"
    amber, mint = "#ffb65a", "#55e6ce"
    peak = max(float(delta.max()), float(noise.max()), 1e-6)

    @cache
    def font(size, bold):
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size * 2)

    def frame(i):
        image = Image.new("RGB", (3840, 2160), background)
        draw = ImageDraw.Draw(image)

        def label(x, y, value, size=26, color=white, bold=False, anchor="lm"):
            draw.text((2 * x, 2 * y), value, font=font(size, bold), fill=color, anchor=anchor)

        def line(a, b, color=rule, width=2):
            draw.line(tuple(2 * np.array([*a, *b])), fill=color, width=2 * width)

        def mesh(points, triangles, wire=False):
            xyz = points[triangles]
            normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
            # Screen y points down, so front-facing triangles wind clockwise.
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
            for j in np.argsort(xyz[:, :, 2].mean(axis=1)):
                if normal[j, 2] >= 0:
                    continue
                polygon = [tuple(p) for p in 2 * xyz[j, :, :2]]
                if wire:
                    draw.polygon(polygon, outline=white, width=3)
                else:
                    is_a = len(points) == 2 * n and triangles[j, 0] < n
                    base = np.array([255, 169, 73] if is_a else [56, 218, 202])
                    rgb = base * (0.72 + 0.42 * (normal[j] @ [-0.45, 0.82, -0.35]))
                    draw.polygon(
                        polygon,
                        tuple(rgb.clip(0, 255).astype(int)),
                        outline=tuple((rgb * 0.71).astype(int)),
                        width=2,
                    )

        label(70, 58, "NeDO    /    TWO DISCONNECTED BLOCKS", 24, mint, True)
        label(70, 127, "Only A is pulled. Does B follow the same path?", 46, bold=True)
        label(1850, 60, f"Step {i:02d} / {len(delta) - 1}", 30, white, True, "rm")
        label(1850, 124, f"{i * dt * 1000:.1f} ms    •    {1 / (fps * dt):g}× slower", 24, grey, anchor="rm")
        line((70, 184), (1850, 184))
        line((1080, 215), (1080, 778))
        label(70, 238, "Full scene   /   true scale", 32, bold=True)
        label(70, 298, "A   Spring pull", 27, amber, True)
        label(1000, 298, "B   No force applied", 27, mint, True, "rm")

        def scene(x):
            return (x - [0.045, 0.05, 0.05]) @ camera * [1710, -1710, 1710] + [548, 502, 0]

        view = scene(pulled[i])
        mesh(view, faces)
        if i:
            target = scene(pulled[0, grip] - [pull, 0, 0])[:2]
            line(target, view[grip, :2], amber, 4)
            for x, y in (target, view[grip, :2]):
                draw.ellipse((2 * x - 14, 2 * y - 14, 2 * x + 14, 2 * y + 14), fill=white)
        label(70, 720, "100 mm cubes   •   100 mm initial gap   •   No contact or gravity", 24, grey)

        label(1140, 238, f"Block B   /   difference ×{gain}", 32, bold=True)
        label(1140, 292, "White mesh: no pull", 25)
        label(1140, 333, "Teal: change when A is pulled, amplified", 25, mint)

        def zoom(x):
            return (x - [0.25, 0.05, 0.05]) @ camera * [2100, -2100, 2100] + [1485, 551, 0]

        mesh(zoom(overlay[i]), b_faces)
        mesh(zoom(reference[i]), b_faces, wire=True)
        label(1485, 760, "Independent motion would give a perfect overlap.", 23, grey, anchor="mm")

        line((70, 804), (1850, 804))
        label(70, 854, "Largest 3D difference on B at this step  /  actual distances", 29, bold=True)
        for y, name, value, color in (
            (924, "Pull vs. no pull", delta[i], mint),
            (995, "Two no-pull runs", noise[i], grey),
        ):
            label(70, y, name, 28, color, True)
            line((420, y), (1520, y), rule, 19)
            if value > 0:
                line((420, y), (420 + 1100 * value / peak, y), color, 19)
            label(1850, y, f"{value:.4f} mm", 36, color, True, "rm")
        label(1850, 854, f"{1 / dt:g} Hz   /   {iterations} iterations per step", 23, grey, anchor="rm")
        return image.resize((1920, 1080), Image.Resampling.LANCZOS).tobytes()

    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(fps),
        "-i",
        "-",
        "-vf",
        "fps=30",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in range(len(delta)):
            data = frame(i)
            for _ in range(7 if i == 0 else 15 if i == len(delta) - 1 else 1):
                proc.stdin.write(data)
    if proc.returncode:
        raise RuntimeError("FFmpeg encoding failed")
    print(output)
