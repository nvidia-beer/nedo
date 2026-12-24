"""Optional replay for examples.component_refresh. Frames are measured solver states."""

import subprocess
from functools import cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(output, cases, faces, dt, iterations, a_speed, b_speed):
    white, grey, rule = "#f6f8fc", "#bdcada", "#374960"
    amber, blue = "#ffb453", "#a1d8ff"
    n = cases[0][0].shape[1] // 2
    end1 = iterations + 1
    rows = ("DAT + reuse", "DAT, no reuse", "DAT off")
    subtitles = ("Keep the snapshot", "Refresh each step", "No truncation")
    ceiling = max(4, int(np.ceil(max(v.max() for case in cases for v in case[2:]))))
    # One fixed orthographic projection for both trajectories in every row.
    eye = np.array([-0.22, -1.0, 0.18])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    camera = np.stack([right, np.cross(right, eye), eye], axis=1)

    @cache
    def font(size, bold):
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size * 2)

    def frame(i, caption):
        im = Image.new("RGB", (3840, 2160), "#0c1521")
        draw = ImageDraw.Draw(im)

        def label(x, y, msg, size, color=white, anchor="lm", bold=False):
            draw.text((2 * x, 2 * y), msg, fill=color, font=font(size, bold), anchor=anchor)

        def line(x, y, x1, y1, color=rule, width=2):
            draw.line((2 * x, 2 * y, 2 * x1, 2 * y1), fill=color, width=2 * width)

        def mesh(points, control=False):
            xyz = points[faces]
            normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
            normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-12)
            for k in np.argsort(xyz[:, :, 2].mean(axis=1)):
                if normal[k, 2] >= 0:
                    continue
                polygon = [tuple(p) for p in 2 * xyz[k, :, :2]]
                if control:
                    draw.polygon(polygon, fill="#273747", outline=white, width=3)
                else:
                    color = np.array([141, 200, 245] if faces[k, 0] < n else [255, 174, 75])
                    rgb = (color * (0.6 + 0.4 * abs(normal[k, 2]))).astype(int)
                    draw.polygon(polygon, fill=tuple(rgb), outline="#192536", width=2)

        label(50, 55, "NeDO   /   Two cubes moving apart", 46, bold=True)
        label(1870, 55, f"Component scaling   /   {iterations} iterations   /   {1 / dt:g} Hz", 29, grey, "rm")
        label(
            50,
            121,
            f"A starts at 0 or {a_speed:g} m/s.  B always starts at +{b_speed:g} m/s.  No gravity, damping or contact forces.",
            29,
        )
        line(50, 164, 1870, 164)
        label(52, 203, "Collision setting", 26, grey)
        label(455, 203, "A: changed", 26, blue)
        label(730, 203, "B: observed", 26, amber)
        label(1005, 203, "White: A starts still", 24, grey)
        label(1870, 203, "B difference (max vertex)", 26, grey, "rm")
        for j, (still, moving, delta, noise) in enumerate(cases):
            y = 345 + j * 238
            label(52, y - 24, rows[j], 32, white, bold=True)
            label(52, y + 24, subtitles[j], 25, grey)
            for x in range(373, 1260, 42):
                line(x, y - 106, x, y + 106, "#1b2a3c", 1)
            for path, ghost in ((still, True), (moving, False)):
                p = (path[i] - [0.15, 0.05, 0.05]) @ camera * 1700 + [813, y, 0]
                mesh(p, ghost)
                if not ghost:
                    for ids, name in ((slice(None, n), "A"), (slice(n, None), "B")):
                        x0, y0 = p[ids, :2].mean(axis=0)
                        label(x0, y0, name, 44, "#101b29", "mm", True)
            label(1870, y - 53, f"{delta[i]:.4f} mm", 41, amber if j == 0 else white, "rm", True)
            line(1360, y, 1870, y, rule, 10)
            if delta[i] > 0:
                line(1360, y, 1360 + 510 * delta[i] / ceiling, y, amber, 10)
            label(1870, y + 51, f"Repeat: {noise[i]:.4f} mm", 26, grey, "rm")
            line(50, y + 119, 1870, y + 119)
        if not i:
            stage = "Initial state"
        else:
            step, sub = divmod(i - 1, end1)
            stage = f"Step {step + 1}  /  " + (f"Iteration {sub}" if sub else "Predictor")
        label(50, 985, stage, 30, amber, bold=True)
        label(1870, 985, caption, 30, white, "rm")
        label(
            50,
            1046,
            f"True-scale meshes   /   Paused solver iterates   /   Bars: 0–{ceiling} mm   /   Repeat: two runs with A initially still",
            25,
            grey,
        )
        return im.resize((1920, 1080), Image.Resampling.LANCZOS).tobytes()

    def shots():
        yield 0, 100, "Only A’s initial velocity changes. B should follow the same path."
        for i in range(1, end1):
            yield i, max(1, 60 // iterations), "The cubes separate. Their meshes share no vertices."
        yield end1, 95, "A can trigger a collision snapshot refresh for both cubes."
        yield end1 + 1, 110, "Compare B’s next prediction with and without snapshot reuse."
        for i in range(end1 + 2, 2 * end1):
            yield i, max(1, 75 // iterations), "The network now corrects the predicted positions."
        yield 2 * end1, 125, "After two full steps, compare B’s difference with repeat noise."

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
        "30",
        "-i",
        "-",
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
        for i, count, caption in shots():
            data = frame(i, caption)
            for _ in range(count):
                proc.stdin.write(data)
    if proc.returncode:
        raise RuntimeError("FFmpeg encoding failed")
    print(output)
