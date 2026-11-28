from __future__ import annotations

from contextlib import ExitStack
from itertools import groupby
from math import ceil
from pathlib import Path

import cv2
import numpy as np

from .common import Json, lines, save
from .evaluation import grouped
from .media import timeline
from .video import AMBER, WHITE, encoder, id_color, label, outline, viewport
from .visible_bags import VisibleBags


def render(
    path: Path,
    root: Path,
    m: Json,
    rows: list[Json],
    events: list[Json],
    fps: float,
    cache: Path | None = None,
) -> float:
    lookup = grouped(rows, lambda r: (r["camera"], r["frame"]))
    cameras = [c["id"] for c in m["cameras"]]
    pw, ph = 960, 540
    panels = {c: np.zeros((ph, pw, 3), np.uint8) for c in cameras}
    cols = min(3, len(cameras))
    height = ceil(len(cameras) / cols) * ph
    bags = VisibleBags()

    def mosaic() -> np.ndarray:
        canvas = np.zeros((height, cols * pw, 3), np.uint8)
        for i, c in enumerate(cameras):
            y, x = divmod(i, cols)
            canvas[y * ph : (y + 1) * ph, x * pw : (x + 1) * pw] = panels[c]
        return canvas

    tick = None
    origin = None
    source = iter(lines(cache)) if cache else None
    with encoder(path, pw * cols, height, fps) as write:
        for t, batch in groupby(timeline(root, m, fps), key=lambda x: round(x[0], 6)):
            if tick is None:
                tick = origin = t
            while tick < t - 1e-6:
                write(memoryview(mosaic()))
                tick += 1 / fps
            for _, c, f, img in batch:
                observation = next(source) if source is not None else None
                if observation and (observation["camera"], observation["frame"]) != (c, f):
                    raise ValueError("Evidence video and detection cache are misaligned")
                frame_rows = lookup.get((c, f), [])
                panel, point = viewport(img, pw, ph)
                hands = {}
                for r in frame_rows:
                    if r["cls"] == "person" and observation:
                        hands[r["global_id"]] = observation["detections"][r["detection"]].get("hands", [])
                for r in frame_rows:
                    color = id_color(r["global_id"]) if r["cls"] == "person" else AMBER
                    a, b, x, y = outline(panel, r["bbox"], point, color)
                    tag = " ".join(
                        v for v in (r["cls"], r["global_id"], r.get("state"), r.get("carrier")) if v
                    )
                    label(panel, tag, a, b - 4, 0.72, color, True)
                    for p in hands.get(r["global_id"], []):
                        cv2.circle(panel, point(*p), 4, WHITE, -1)
                    if r.get("carrier") in hands and hands[r["carrier"]]:
                        midpoint = np.mean(np.reshape(r["bbox"], (2, 2)), axis=0)
                        hand = min(hands[r["carrier"]], key=lambda p: np.linalg.norm(midpoint - p))
                        cv2.line(panel, point(*hand), point(*midpoint), WHITE, 3, cv2.LINE_AA)
                for link in bags.update(observation, frame_rows) if observation else []:
                    if not link["object_id"]:
                        a, _, _, bottom = outline(panel, link["bag_bbox"], point, AMBER)
                        label(panel, f"{link['bag_class']} det", a, bottom + 21, 0.65, AMBER, True)
                    ends = [
                        point(*np.mean(np.reshape(link[k], (2, 2)), axis=0))
                        for k in ("person_bbox", "bag_bbox")
                    ]
                    cv2.line(panel, *ends, AMBER, 2, cv2.LINE_AA)
                last = [e for e in events if e["camera"] == c and 0 <= t - e["t"] < 1.6]
                text = " ".join(f"{e['type']} {e['object']}" for e in last)
                label(panel, f"{c}   {t:.2f}s   {text}", 8, ph - 13, 0.82, WHITE, True)
                panels[c] = panel
        if tick is not None:
            write(memoryview(mosaic()))
        if origin is None:
            raise ValueError("Cannot render an empty sequence")
    return origin


def clips(folder: Path, origin: float, misses: list[Json], events: list[Json]) -> None:
    video = cv2.VideoCapture(str(folder / "evidence.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    index = []
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        width, height = (int(video.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        requests = [(m["annotation"], "missed") for m in misses]
        requests.extend((e["clip"] | {"type": e["type"]}, "predicted") for e in events)
        for i, (w, tag) in enumerate(requests):
            start = max(0, int((w["start"] - origin - (1 if tag == "missed" else 0)) * fps))
            stop = min(count, ceil((w["end"] - origin + (1 if tag == "missed" else 0)) * fps) + 1)
            if start >= stop:
                continue
            name = f"{tag}-{i:04d}.mp4"
            video.set(cv2.CAP_PROP_POS_FRAMES, start)
            with encoder(folder / name, width, height, fps) as write:
                for _ in range(start, stop):
                    success, image = video.read()
                    if not success:
                        raise ValueError("Evidence ended before expected timestamp")
                    write(memoryview(image))
            index.append(
                {
                    "file": name,
                    "kind": tag,
                    "event": w,
                    "start": origin + start / fps,
                    "end": origin + stop / fps,
                }
            )
    finally:
        video.release()
    save(folder / "evidence-index.json", index)


def compare_videos(folder: Path, runs: list[Json], root: Path) -> None:
    if len(runs) < 2:
        return
    with ExitStack() as stack:
        readers = []
        for r in runs:
            reader = cv2.VideoCapture(
                str(root / r["artifacts"] / "evidence.mp4"), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
            )
            stack.callback(reader.release)
            if not reader.isOpened():
                raise ValueError("Missing candidate evidence video")
            readers.append(reader)
        first = readers[0]
        width, height = (int(first.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        write = stack.enter_context(
            encoder(folder / "comparison.mp4", width, height * len(runs), first.get(cv2.CAP_PROP_FPS))
        )
        while True:
            rows = [reader.read() for reader in readers]
            if not all(ok for ok, _ in rows):
                if any(ok for ok, _ in rows):
                    raise ValueError("Tracker evidence videos have different lengths")
                break
            for (_, image), r in zip(rows, runs):
                label(image, r["candidate"], 8, 35, 0.95, WHITE, True)
            write(memoryview(np.vstack([image for _, image in rows])))
