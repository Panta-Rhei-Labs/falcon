"""Render three isolated streams on a common, unscaled clock."""

import bisect
import json
import math
import subprocess
import textwrap
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from .stream import load

FPS = 30
HOLD = 1.8
BG = "#171717"
INK = "#f8f8f8"
MONO = "DejaVuSansMono.ttf"
BOLD = "DejaVuSansMono-Bold.ttf"
ACCENTS = ("#ff534f", "#609cff", "#25d4fa")
RATES = ("#eb201a", "#125bea", "#008fe4")


@lru_cache
def font(face, size):
    return ImageFont.truetype(face, size)


def frame(streams, prompt, t):
    im = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(im)

    def panel(left, top, right, bottom, title, color):
        d.rounded_rectangle(
            (left, top, right, bottom), radius=6, outline=color, width=2
        )
        x = (left + right) // 2
        face = font(BOLD, 25)
        half = math.ceil(face.getlength(title) / 2) + 12
        d.rectangle((x - half, top - 16, x + half, top + 16), fill=BG)
        d.text((x, top), title, font=face, fill=color, anchor="mm")

    panel(14, 24, 1905, 142, "Input Prompt", "#ffef50")
    lines = textwrap.wrap(prompt, width=127)
    d.multiline_text(
        (960, 87),
        "\n".join(lines),
        font=font(BOLD, 23),
        fill=INK,
        anchor="mm",
        align="center",
        spacing=6,
    )
    for i, stream in enumerate(streams):
        left = 14 + i * 634
        elapsed = min(t, stream.times[-1])
        index = bisect.bisect_right(stream.times, t) - 1
        count = 0 if index < 0 else stream.counts[index]
        title = f"{stream.name} ({elapsed:.2f}s)"
        panel(left, 170, left + 623, 1064, title, ACCENTS[i])
        rows = []
        content = stream.text[index] if index >= 0 else ""
        for line in content.expandtabs(4).split("\n"):
            rows.extend(
                textwrap.wrap(
                    line, width=41, drop_whitespace=False, replace_whitespace=False
                )
                or [""]
            )
        for j, line in enumerate(rows[-27:]):
            d.text(
                (left + 14, 193 + j * 30),
                line,
                font=font(MONO, 24),
                fill=INK,
                anchor="lt",
            )

        # Each caption is that full run's measured decode rate, not an
        # instantaneous estimate extrapolated from the first few tokens.
        rate = (stream.counts[-1] - 1) / (stream.times[-1] - stream.times[0])
        x = left + 312
        face = font("Lato-BlackItalic.ttf", 76)
        label = f"{rate:.1f} TOK/S"
        d.text(
            (x + 2, 551),
            label,
            font=face,
            anchor="mm",
            fill="black",
            stroke_width=11,
            stroke_fill="#080808",
        )
        d.text(
            (x, 547),
            label,
            font=face,
            anchor="mm",
            fill=RATES[i],
            stroke_width=7,
            stroke_fill="white",
        )
        d.text(
            (x, 1037),
            f"{count} tokens",
            font=font(BOLD, 22),
            anchor="mm",
            fill=ACCENTS[i],
        )
    return im


def render(root, names):
    prompt = json.loads((root / "prompt.json").read_text())
    streams = [
        load(
            root / k,
            name,
            prompt["ids"],
            prompt.get("limit"),
            prompt.get("max_tokens", 1024),
        )
        for k, name in names.items()
    ]
    question = prompt["text"].split("user\n", 1)[1].split("<turn|>")[0]
    movie = root / "demo.mp4"
    duration = max(s.times[-1] for s in streams) + HOLD
    with subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            (
                "[0:v]fps=10,scale=1056:-2:flags=lanczos,split[a][b];"
                "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none:diff_mode=rectangle[gif]"
            ),
            "-map",
            "[gif]",
            "-loop",
            "0",
            root / "demo.gif",
            "-map",
            "0:v",
            "-threads",
            "4",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            movie,
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for i in range(math.ceil(duration * FPS)):
            proc.stdin.write(frame(streams, question, i / FPS).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
