"""Optional side-by-side replay for examples.beam_inversion."""

import subprocess
from functools import cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(output, cases, dt):
    background, rule, white, pale = "#091522", "#304150", "#f6f9fd", "#aec1d4"
    colors = ("#59daff", "#ffae54")
    fps = 30
    # One front view for all runs, with a common scale and fixed clamp position.
    views = [centers[..., :2] * [1, -1] for pair in cases.values() for centers, _, _ in pair.values()]
    repeats, steps = views[0].shape[:2]
    low = np.min([v.min(axis=(0, 1, 2)) for v in views], axis=0)
    high = np.max([v.max(axis=(0, 1, 2)) for v in views], axis=0)
    scale = min(np.array([780, 560]) / np.maximum(high - low, 1e-9))
    offset = np.array([423, 571]) - (low + high) * scale / 2

    @cache
    def font(size, bold):
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", 2 * size)

    def frame(iterations, step, caption):
        image = Image.new("RGB", (3840, 2160), background)
        draw = ImageDraw.Draw(image)

        def text(x, y, msg, size, color=white, bold=False, anchor="lm"):
            draw.text((2 * x, 2 * y), msg, fill=color, font=font(size, bold), anchor=anchor)

        def line(x, y, u, v, color=rule, width=2):
            draw.line((2 * x, 2 * y, 2 * u, 2 * v), fill=color, width=2 * width)

        text(62, 64, f"What happens if we run it {repeats} times?", 49, bold=True)
        text(1858, 64, f"{iterations} iterations per step    /    {step * dt:.3f} s", 31, pale, anchor="rm")
        line(62, 122, 1858, 122)
        line(960, 154, 960, 906)
        for side, (date, (centers, spread, _)) in enumerate(cases[iterations].items()):
            left, color = 64 + side * 926, colors[side]
            text(left, 192, date, 41, color, True)
            text(left + 846, 192, f"{spread[step]:.1f} mm spread", 37, bold=True, anchor="rm")
            paths = centers[:, step, :, :2] * [scale, -scale] + offset + [left, 0]
            x, y = paths[0, 0]
            line(x, y - 43, x, y + 43, pale, 5)
            for k in range(-4, 4):
                line(x - 12, y + 10 * k + 12, x, y + 10 * k, pale)
            for path in paths:
                draw.line([tuple(p) for p in 2 * path], fill=color, width=6, joint="curve")
            for x, y in 2 * paths[:, -1]:
                draw.ellipse((x - 16, y - 16, x + 16, y + 16), fill=color, outline=background, width=2)
        line(62, 942, 1858, 942)
        text(62, 985, caption, 34, bold=True)
        text(62, 1040, "One line per run. Dots mark tips. Spread = largest 3D gap between tips on that side.", 24, pale)
        text(1858, 1040, f"NeDO   /   {fps * dt:g}x speed + pauses", 24, pale, anchor="rm")
        return image.resize((1920, 1080), Image.Resampling.LANCZOS).tobytes()

    def shots():
        for iterations, pair in cases.items():
            peak = int(np.maximum.reduce([spread for _, spread, _ in pair.values()]).argmax())
            for step in range(steps):
                if step == steps - 1:
                    counts = "     /     ".join(f"{date}: {n}/{repeats}" for date, (_, _, n) in pair.items())
                    yield step, iterations, f"Runs with an inverted tetrahedron:    {counts}", 3 * fps
                elif step == peak:
                    yield step, iterations, "Largest tip spread for this iteration budget.", 2 * fps
                else:
                    caption = "Same beam and starting conditions. Compare how the tips separate."
                    yield step, iterations, caption, fps if step == 0 else 1

    command = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080",
        "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for step, iterations, caption, count in shots():
            data = frame(iterations, step, caption)
            for _ in range(count):
                proc.stdin.write(data)
    if proc.returncode:
        raise RuntimeError("FFmpeg encoding failed")
    print(f"Saved {output}")
