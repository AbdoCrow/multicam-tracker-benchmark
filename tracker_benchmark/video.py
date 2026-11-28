"""Display-space overlays and a CPU-only, single-pass H.264 encoder."""

import subprocess
import zlib
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

INK = (26, 25, 22)
WHITE = (246, 246, 244)
AMBER = (48, 194, 255)
MUTED = (184, 185, 177)
GREEN = (160, 228, 90)


def id_color(identity):
    palette = [(248, 199, 83), (134, 228, 143), (210, 157, 255), (255, 205, 164), (154, 221, 255)]
    if identity.startswith("P") and identity[1:].isdigit():
        return palette[(int(identity[1:]) - 1) % len(palette)]
    return palette[zlib.crc32(identity.encode()) % len(palette)]


def label(img, value, x, baseline, size=0.72, color=WHITE, badge=False, thickness=2):
    value = str(value)
    (w, h), desc = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, size, thickness)
    x = max(4, min(int(x), img.shape[1] - w - 6))
    baseline = max(h + 5, min(int(baseline), img.shape[0] - desc - 3))
    if badge:
        cv2.rectangle(img, (x - 4, baseline - h - 4), (x + w + 4, baseline + desc + 1), INK, -1)
    cv2.putText(img, value, (x, baseline), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


def viewport(img, width, height, focus=None):
    ih, iw = img.shape[:2]
    x0 = y0 = 0
    if focus is not None:
        left, top, right, bottom = focus
        ch = min(ih, max(140, round((bottom - top) * 1.65), round((right - left) * 1.55 * height / width)))
        cw = min(iw, round(ch * width / height))
        x0 = int(np.clip((left + right - cw) / 2, 0, iw - cw))
        y0 = int(np.clip((top + bottom - ch) / 2, 0, ih - ch))
        img = img[y0 : y0 + ch, x0 : x0 + cw]
    h, w = img.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (width - nw) // 2, (height - nh) // 2
    out = np.full((height, width, 3), INK, np.uint8)
    out[top : top + nh, left : left + nw] = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )

    def point(x, y):
        return (round((x - x0) * nw / w) + left, round((y - y0) * nh / h) + top)

    return out, point


def outline(img, box, point, color):
    x, y = point(*box[:2])
    r, b = point(*box[2:])
    cv2.rectangle(img, (x, y), (r, b), INK, 6, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (r, b), color, 3, cv2.LINE_AA)
    return x, y, r, b


@contextmanager
def encoder(path: Path, width: int, height: int, fps: float, timescale=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-filter_threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            *(["-video_track_timescale", str(timescale)] if timescale else []),
            str(pending),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
            try:
                yield process.stdin.write
            finally:
                process.stdin.close()
            if process.wait():
                raise RuntimeError(f"Could not encode {path}")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
