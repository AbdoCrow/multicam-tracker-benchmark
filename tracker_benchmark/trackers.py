from __future__ import annotations

from dataclasses import asdict
from time import perf_counter
from typing import Protocol

import numpy as np
import torch
from boxmot import (
    BotSort,
    BotSortConfig,
    ByteTrack,
    ByteTrackConfig,
    DeepOcSort,
    DeepOcSortConfig,
    OcSort,
    OcSortConfig,
)
from boxmot.structures import Boxes, Detections

from .common import Json, TrackRecord
from .perception import decode_image
from .visible_bags import BAGS


class BaseTracker(Protocol):
    def update(self, frame: Json, pixels: np.ndarray | None = None) -> list[Json]: ...


class ClassAwareTracker:
    def __init__(
        self, candidate: str, classes: list[str], rates: dict[str, float], settings: Json, sequence: str
    ):
        self.candidate, self.classes, self.sequence = candidate, classes, sequence
        self.instances = {}
        self.latencies: list[float] = []
        self.cmc = settings["cmc"]
        bag_threshold = settings.get("bag_track_confidence")
        if bag_threshold is not None and not 0 < bag_threshold <= 1:
            raise ValueError("bag_track_confidence must be greater than zero and at most one")
        for camera, fps in rates.items():
            frames = max(1, round(settings["lost_seconds"] * fps))
            for cls in classes:
                threshold = bag_threshold if cls in BAGS else None
                if candidate == "botsort":
                    bag_options = (
                        {}
                        if threshold is None
                        else dict(
                            track_high_thresh=threshold,
                            new_track_thresh=threshold,
                            track_low_thresh=min(BotSortConfig().track_low_thresh, threshold),
                        )
                    )
                    tracker = BotSort(
                        BotSortConfig(
                            use_embeddings=cls == "person",
                            use_cmc=self.cmc,
                            max_lost_frames=frames,
                            **bag_options,
                        )
                    )
                elif candidate == "deepocsort" and (cls == "person" or settings.get("deepocsort_objects")):
                    options = {"det_thresh": threshold} if threshold is not None else {}
                    tracker = DeepOcSort(
                        DeepOcSortConfig(
                            use_embeddings=cls == "person", use_cmc=self.cmc, max_age=frames, **options
                        )
                    )
                elif candidate == "deepocsort":
                    bag_options = {} if threshold is None else {"det_thresh": threshold}
                    tracker = OcSort(OcSortConfig(use_cmc=self.cmc, max_age=frames, **bag_options))
                elif candidate == "bytetrack":
                    bag_options = (
                        {}
                        if threshold is None
                        else {
                            "track_thresh": threshold,
                            "min_conf": min(ByteTrackConfig().min_conf, threshold),
                        }
                    )
                    tracker = ByteTrack(
                        ByteTrackConfig(use_cmc=self.cmc, max_lost_frames=frames, **bag_options)
                    )
                else:
                    raise ValueError(f"Unknown tracker {candidate}")
                self.instances[camera, cls] = tracker

    def update(self, frame: Json, pixels: np.ndarray | None = None) -> list[Json]:
        start = perf_counter()
        cam, number, t = frame["camera"], frame["frame"], frame["t"]
        if self.cmc and pixels is None:
            pixels = decode_image(frame["pixels"])
        out = []
        for cls in self.classes:
            selected = [(i, d) for i, d in enumerate(frame["detections"]) if d["cls"] == cls]
            items = [d for _, d in selected]
            boxes = torch.tensor([d["bbox"] for d in items], dtype=torch.float32).reshape(-1, 4)
            features = None
            if cls == "person" and self.candidate != "bytetrack" and items:
                features = torch.tensor([d["embedding"] for d in items], dtype=torch.float32)
            batch = Detections(
                Boxes(boxes),
                torch.tensor([d["score"] for d in items], dtype=torch.float32),
                torch.zeros(len(items), dtype=torch.int64),
                embeddings=features,
            )
            tracker = self.instances[cam, cls]
            image = pixels
            if image is None and tracker.requirements.frame:
                if not tracker.requirements.frame_dimensions_only:
                    raise ValueError("The configured tracker requires source pixels")
                image = np.broadcast_to(np.uint8(0), (frame["height"], frame["width"], 3))
            tracks = tracker.update(batch, image, timestamp_s=float(t))
            for row in tracks.to_aabb_rows().tolist():
                idx = int(row[7])
                if idx < 0:
                    continue
                local = f"{self.sequence}/{cam}/{cls}/{int(row[4])}"
                out.append(asdict(TrackRecord(cam, number, t, local, cls, row[:4], row[5], selected[idx][0])))
        self.latencies.append(1000 * (perf_counter() - start))
        return out
