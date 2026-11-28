from __future__ import annotations

import heapq
import math
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .common import Json, load, safe_name


def validate(path: Path) -> Json:
    m = load(path)
    for key in ("dataset", "sequence", "split"):
        safe_name(m[key])
    ids = [safe_name(c["id"]) for c in m["cameras"]]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Camera IDs must be unique within a sequence")
    for c in m["cameras"]:
        if not math.isfinite(c["fps"]) or c["fps"] <= 0 or not math.isfinite(c.get("offset", 0)):
            raise ValueError(f"Invalid timing for {c['id']}")
        src = path.parent / c.get("media", c.get("images", ""))
        if not src.is_file():
            raise FileNotFoundError(src)
        if "homography" in c:
            h = np.asarray(c["homography"], dtype=float)
            if h.shape != (3, 3) or not np.isfinite(h).all() or np.linalg.matrix_rank(h) < 3:
                raise ValueError(f"Invalid ground-plane homography for {c['id']}")
    for e in m["edges"]:
        if e["from"] not in ids or e["to"] not in ids or e["from"] == e["to"]:
            raise ValueError(f"Invalid camera edge {e}")
        if e["kind"] not in ("blind", "overlap") or (e["kind"] == "blind" and not 0 <= e["min"] <= e["max"]):
            raise ValueError(f"Invalid topology window {e}")
        cams = {c["id"]: c for c in m["cameras"]}
        for side, zone in (("from", "exit_zone"), ("to", "entry_zone")):
            if zone in e and e[zone] not in cams[e[side]].get("zones", {}):
                raise ValueError(f"Unknown zone {e[zone]} on {e[side]}")
    if m.get("coverage") and not (path.parent / m["truth"]).is_file():
        raise ValueError("Scored datasets need a ground truth file")
    if m.get("coverage"):
        truth = load(path.parent / m["truth"])
        fields = {
            "mot": ["tracks"],
            "global": ["tracks"],
            "retrieval": ["tracks"],
            "events": ["events"],
            "anchors": ["tracks", "anchors"],
            "chains": ["tracks", "events", "chains"],
            "tao": ["tao"],
        }
        for metric in m["coverage"]:
            if metric not in fields or any(k not in truth for k in fields[metric]):
                raise ValueError(f"Missing ground truth for declared {metric} coverage")
    if "replay" in m and not (path.parent / m["replay"]).is_file():
        raise FileNotFoundError(path.parent / m["replay"])
    return m


def source_frames(root: Path, camera: Json) -> Iterator[tuple[int, float, object]]:
    offset = camera.get("offset", 0.0)
    if "images" in camera:
        for row in load(root / camera["images"]):
            yield row["frame"], row["t"] + offset, root / row["path"]
    else:
        import av

        with av.open(str(root / camera["media"])) as container:
            container.streams.video[0].thread_type = "AUTO"
            container.streams.video[0].codec_context.thread_count = 2
            start = None
            for f, image in enumerate(container.decode(video=0)):
                if image.time is None:
                    raise ValueError(f"Missing source PTS on {camera['id']} frame {f}")
                if start is None:
                    start = image.time
                yield f, image.time - start + offset, image


def sampled(root: Path, camera: Json, rate: float) -> Iterator[tuple[float, str, int, np.ndarray]]:
    if rate <= 0:
        raise ValueError("Sampling rate must be positive")
    origin, tick, last = None, 0, -math.inf
    for f, t, image in source_frames(root, camera):
        if f < camera.get("start_frame", 0):
            continue
        if "end_frame" in camera and f >= camera["end_frame"]:
            break
        if t <= last:
            raise ValueError(f"Non-monotonic PTS on {camera['id']} frame {f}")
        last = t
        if origin is None:
            origin = t
        if t + 1e-7 >= origin + tick / rate:
            pixels = cv2.imread(str(image)) if isinstance(image, Path) else image.to_ndarray(format="bgr24")
            if pixels is None:
                raise ValueError(f"Cannot decode {camera['id']} frame {f}")
            yield t, camera["id"], f, pixels
            tick = math.floor((t - origin + 1e-7) * rate) + 1


def timeline(root: Path, manifest: Json, rate: float) -> Iterator[tuple[float, str, int, np.ndarray]]:
    streams = [sampled(root, c, min(rate, c["fps"])) for c in manifest["cameras"]]
    yield from heapq.merge(*streams, key=lambda item: item[:2])
