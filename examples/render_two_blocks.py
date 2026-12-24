"""Optional comparison view for the disconnected blocks example."""

import subprocess
from functools import cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(output, pulled, control, faces, grip, targets, active, passive, *, dt, iterations, scale_scope="component"):
    """One fixed orthographic camera for the entire run, with no motion gain."""
    stride = 4 if len(pulled) > 60 else 1
    fps = round(1 / (dt * stride)) if stride == 4 else 5
    n = pulled.shape[1] // 2
    b_faces = faces[faces[:, 0] >= n] - n
    eye = np.array([-0.25, 0.91, 0.38])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, -1], eye)
    right /= np.linalg.norm(right)
    camera = np.stack([right, np.cross(right, eye), eye], axis=1)
    bounds = np.vstack((pulled.reshape(-1, 3), control[:, n:].reshape(-1, 3), targets)) @ camera
    scale = min(1740 / np.ptp(bounds[:, 0]), 650 / np.ptp(bounds[:, 1]))
    offset = [960, 520, 0] - (bounds.max(0) + bounds.min(0)) * (scale / 2)

    def scene(x):
        return x @ camera * scale + offset

    background, white, grey, rule = "#0b1422", "#f5f8ff", "#b2c2d8", "#33445e"
    amber, mint = "#ffb65a", "#55e6ce"
    backdrop = Image.new("RGB", (3840, 2160), background)
    grid = ImageDraw.Draw(backdrop)
    for x in np.arange(960 % (scale / 40), 1920, scale / 40):
        grid.line((2 * x, 330, 2 * x, 1750), fill="#17263b", width=2)
    for y in np.arange(165, 876, scale / 40):
        grid.line((0, 2 * y, 3840, 2 * y), fill="#17263b", width=2)

    @cache
    def font(size, bold):
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size * 2)

    def frame(i):
        image = backdrop.copy()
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
                    draw.polygon(polygon, fill="#253448", outline="#8193aa", width=3)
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

        label(70, 58, "Only A is pulled. Watch B.", 48, white, True)
        label(70, 122, f"NeDO ({scale_scope})    /    No gravity or contact    /    100 mm cubes    /    25 mm grid", 26, grey)
        label(1850, 58, f"{i * dt:05.2f} s", 44, white, True, "rm")
        speed = "Real time" if stride == 4 else "24× slower"
        label(
            1850,
            122,
            f"{speed}    /    {1 / dt:g} Hz    /    {iterations} iterations per step",
            26,
            grey,
            anchor="rm",
        )
        line((0, 165), (1920, 165))
        line((0, 165), (1920 * i / (len(pulled) - 1), 165), mint, 4)
        mesh(scene(control[i, n:]), b_faces, wire=True)
        view = scene(pulled[i])
        mesh(view, faces)
        if i:
            target = scene(targets[i - 1])[:2]
            line(target, view[grip, :2], amber, 4)
            for x, y in (target, view[grip, :2]):
                draw.ellipse((2 * x - 14, 2 * y - 14, 2 * x + 14, 2 * y + 14), fill=white)
        for pos, name, color in ((view[:n].mean(0), "A", amber), (scene(active[i]), "B", mint)):
            x, y = pos[:2]
            draw.ellipse((2 * x - 62, 2 * y - 62, 2 * x + 62, 2 * y + 62), fill=background, outline=color, width=5)
            label(x, y, name, 36, white, True, "mm")
        line((0, 875), (1920, 875))
        label(70, 937, "B’s center of mass", 36, white, True)
        label(70, 1006, "3D distance from its starting point", 26, grey)
        for x, name, path, color in (
            (794, "Gray  /  no pull on A", passive, grey),
            (1330, "Teal  /  A pulled", active, mint),
        ):
            label(x, 934, name, 29, color, True)
            label(x, 1010, f"{np.linalg.norm(path[i] - path[0]) * 1000:.2f} mm", 50, color, True)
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
        for i in range(0, len(pulled), stride):
            data = frame(i)
            for _ in range(fps if i == 0 else 3 * fps if i == len(pulled) - 1 else 1):
                proc.stdin.write(data)
    if proc.returncode:
        raise RuntimeError("FFmpeg encoding failed")
    print(output)
