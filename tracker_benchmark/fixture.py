"""Deterministic detector replay, source videos and independently stored annotations."""

from pathlib import Path

import cv2
import numpy as np

from .common import Json, save, write_lines


def generate(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    frames, truth = [], []
    cameras = []
    for camera in ("roomA", "roomB"):
        video = folder / f"{camera}.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open video writer for {video}")
        cameras.append({"id": camera, "media": video.name, "fps": 10, "offset": 0})
        try:
            for f in range(90):
                t = f / 10
                image = np.full((180, 320, 3), (46, 43, 35), np.uint8)
                detections = []

                def add(
                    cls: str,
                    x: int,
                    y: int,
                    w: int,
                    h: int,
                    identity: str,
                    feature: list[float],
                    hand: list[int] | None = None,
                ) -> None:
                    b = [x, y, x + w, y + h]
                    color = (90, 190, 240) if cls == "person" else (160, 220, 115)
                    cv2.rectangle(image, tuple(b[:2]), tuple(b[2:]), color, -1)
                    d: Json = {
                        "cls": cls,
                        "bbox": b,
                        "score": 0.98,
                        "quality": 0.98,
                        "mask": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                    }
                    if cls == "person":
                        d.update(embedding=feature, hands=[hand] if hand else [])
                    else:
                        d["fixture_features"] = {"masked": feature, "unmasked": feature}
                    detections.append(d)
                    truth.append(
                        {"camera": camera, "frame": f, "t": t, "cls": cls, "id": identity, "bbox": b}
                    )

                if camera == "roomA":
                    if f <= 38:
                        x = 60 + 3 * max(0, f - 14)
                        add("person", x - 17, 32, 42, 100, "p1", [1, 0, 0], [x + 6, 89])
                        add("laptop", x, 80, 30, 18, "item1", [0, 1, 0])
                    if f < 16 or f > 32:
                        add("bottle", 246, 90, 14, 32, "bottle1", [0, 0, 1])
                else:
                    if 48 <= f <= 85:
                        x = 55 + 3 * (f - 48)
                        add("person", x - 17, 32, 42, 100, "p1", [1, 0, 0], [x + 6, 89])
                    if f >= 48:
                        x = 55 + 3 * (min(f, 65) - 48)
                        add("laptop", x, 80, 30, 18, "item1", [0, 1, 0])
                cv2.putText(image, f"{camera}  {t:.1f}s", (8, 18), 0, 0.5, (255, 255, 255), 1)
                writer.write(image)
                frames.append(
                    {
                        "camera": camera,
                        "frame": f,
                        "t": t,
                        "width": 320,
                        "height": 180,
                        "detections": detections,
                    }
                )
        finally:
            writer.release()
    write_lines(folder / "observations.jsonl", sorted(frames, key=lambda x: (x["t"], x["camera"])))
    save(
        folder / "truth.json",
        {
            "tracks": truth,
            "events": [
                {
                    "type": "PICKED_UP",
                    "camera": "roomA",
                    "start": 1.5,
                    "end": 1.5,
                    "person": "p1",
                    "object": "item1",
                },
                {
                    "type": "PLACED",
                    "camera": "roomB",
                    "start": 6.7,
                    "end": 6.7,
                    "person": "p1",
                    "object": "item1",
                },
            ],
            "chains": [
                {
                    "person": "p1",
                    "object": "item1",
                    "source": "roomA",
                    "destination": "roomB",
                    "pickup": 1.5,
                    "placement": 6.7,
                }
            ],
            "anchors": [{"camera": "roomA", "object": "bottle1", "before": 15, "after": 33, "after_end": 43}],
            "negative_intervals": [{"camera": "roomA", "start": 0, "end": 1.0}],
            "ambiguous_intervals": [],
        },
    )
    path = folder / "manifest.json"
    save(
        path,
        {
            "dataset": "synthetic",
            "sequence": "handoff",
            "split": "fixture",
            "environment": "indoor",
            "adapter": "staged",
            "cameras": cameras,
            "replay": "observations.jsonl",
            "truth": "truth.json",
            "coverage": ["mot", "global", "events", "chains", "anchors", "retrieval"],
            "edges": [{"from": "roomA", "to": "roomB", "kind": "blind", "min": 0.5, "max": 3.0}],
        },
    )
    return path
