"""An evaluator-only, fixed cross-camera query/gallery for encoder ablations."""

from pathlib import Path

from .common import Json, iou, lines
from .evaluation import frame_key, grouped, retrieval
from .perception import Encoders


def fixed_gallery(cache: Path, truth: Json, models: Json, settings: Json) -> Json:
    gt = grouped(truth.get("tracks", []), frame_key)
    events = grouped(truth.get("events", []), lambda e: (e["camera"], e.get("object")))
    enc = Encoders(models)
    best = {}
    for frame in lines(cache):
        for g in gt.get(frame_key(frame), []):
            person = g["cls"] == "person"
            if not person and g["cls"] not in settings["distinct_classes"]:
                continue
            if not person and not any(
                e["start"] - settings["event_tolerance"]
                <= frame["t"]
                <= e["end"] + settings["event_tolerance"]
                for e in events.get((g["camera"], g["id"]), [])
            ):
                continue
            options = [
                (iou(g["bbox"], d["bbox"]), i, d)
                for i, d in enumerate(frame["detections"])
                if g["cls"] == d["cls"] and d.get("quality", d["score"]) >= settings["min_quality"]
            ]
            if not options:
                continue
            overlap, _, det = max(options, key=lambda o: (o[0], -o[1]))
            key = (g["cls"], g["id"], g["camera"])
            if overlap < 0.5 or (key in best and best[key][0] >= overlap):
                continue
            if person and not det.get("embedding"):
                continue
            if not person and not (det.get("mask") and (det.get("crop") or det.get("fixture_features"))):
                continue
            best[key] = overlap, det, frame["frame"]
    samples = {"person": [], "masked": [], "unmasked": []}
    for (cls, gid, cam), (_, d, frame_index) in sorted(best.items()):
        modes = ["person"] if cls == "person" else ["masked", "unmasked"]
        for mode in modes:
            vector = d["embedding"] if mode == "person" else enc.object_vector(d, mode == "masked")
            if vector is not None:
                samples[mode].append(
                    {"id": gid, "camera": cam, "cls": cls, "frame": frame_index, "embedding": vector}
                )
    return {
        mode: retrieval(rows) | {"records": [{k: v for k, v in r.items() if k != "embedding"} for r in rows]}
        for mode, rows in samples.items()
    }
