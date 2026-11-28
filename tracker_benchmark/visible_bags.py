"""Associate observed bag detections with nearby people for review of visible carrying."""

from math import hypot

from .common import Json, center, iou

BAGS = {"backpack", "handbag", "suitcase"}


def affinity(person: Json, bag: Json) -> float:
    left, top, right, bottom = person["bbox"]
    x0, y0, x1, y1 = bag["bbox"]
    w, h = max(1, right - left), max(1, bottom - top)
    bx, by = (x0 + x1) / 2, (y0 + y1) / 2
    if not top + 0.08 * h <= by <= bottom + 0.08 * h:
        return 0.0
    overlap = max(0.0, min(right + 0.18 * w, x1) - max(left - 0.18 * w, x0)) * max(
        0.0, min(bottom, y1) - max(top, y0)
    )
    coverage = overlap / max(1.0, (x1 - x0) * (y1 - y0))
    relative_x = abs(bx - (left + right) / 2) / w
    relative_y = (by - top) / h
    if relative_x > 1.15 or coverage < 0.20:
        return 0.0
    contact = any(
        x0 - 0.08 * w <= x <= x1 + 0.08 * w and y0 - 0.05 * h <= y <= y1 + 0.05 * h
        for x, y in person.get("hands", [])
    )
    return (
        0.55 * coverage
        + 0.27 * max(0.0, 1 - relative_x)
        + 0.12 * max(0.0, 1 - abs(relative_y - 0.5) * 2)
        + 0.16 * contact
    )


class VisibleBags:
    """Track short runs of spatial evidence. A 'moves with' label requires observed co-motion."""

    def __init__(self):
        self.previous = {}

    def update(self, frame: Json, tracks: list[Json]) -> list[Json]:
        detections = frame["detections"]
        actors = [(i, d) for i, d in enumerate(detections) if d["cls"] == "person" and d["score"] >= 0.30]
        ranked = sorted(
            (i for i, d in enumerate(detections) if d["cls"] in BAGS and d["score"] >= 0.20),
            key=lambda i: -detections[i]["score"],
        )
        bags = []
        for i in ranked:
            if all(iou(detections[i]["bbox"], detections[j]["bbox"]) < 0.60 for j in bags):
                bags.append(i)
        by_detection = {r["detection"]: r for r in tracks}
        cam, t = frame["camera"], frame["t"]
        history = [r for r in self.previous.get(cam, []) if 0 < t - r["t"] <= 1.0]
        observations = []
        for i in bags:
            bag = detections[i]
            candidates = sorted(((affinity(p, bag), j) for j, p in actors), reverse=True)
            if not candidates or candidates[0][0] < 0.55:
                continue
            best, j = candidates[0]
            if len(candidates) > 1 and best - candidates[1][0] < 0.12:
                continue
            actor = detections[j]
            owner = by_detection.get(j, {})
            bag_track = by_detection.get(i, {})
            pbox, obox = actor["bbox"], bag["bbox"]
            height = max(pbox[3] - pbox[1], 1)
            # Match at most one observation to each previous bag for the same local person.
            choices = []
            for k, prev in enumerate(history):
                if not owner or prev["person_local"] != owner["local"]:
                    continue
                moved = center(pbox) - center(prev["person_bbox"])
                shifted = [v + moved[axis % 2] for axis, v in enumerate(prev["bag_bbox"])]
                overlap = iou(shifted, obox)
                if overlap >= 0.35:
                    choices.append((overlap, k))
            first_person, first_bag, start = center(pbox), center(obox), t
            n = 1
            if choices:
                prev = history.pop(max(choices)[1])
                first_person, first_bag, start = prev["first_person"], prev["first_bag"], prev["start"]
                n = prev["samples"] + 1
            pdelta = center(pbox) - first_person
            bdelta = center(obox) - first_bag
            dist = hypot(*pdelta)
            coupled = (
                n >= 2
                and t - start >= 0.18
                and dist >= 0.07 * height
                and hypot(*bdelta) >= 0.04 * height
                and pdelta @ bdelta >= 0.7 * dist * hypot(*bdelta)
                and hypot(*(pdelta - bdelta)) <= 0.20 * height
            )
            observations.append(
                {
                    "camera": cam,
                    "frame": frame["frame"],
                    "t": t,
                    "bag_index": i,
                    "person_index": j,
                    "bag_bbox": obox,
                    "person_bbox": pbox,
                    "bag_class": bag["cls"],
                    "confidence": bag["score"],
                    "person_id": owner.get("global_id"),
                    "person_local": owner.get("local"),
                    "object_id": bag_track.get("global_id"),
                    "evidence": "moves with" if coupled else "near person",
                    "start": start,
                    "samples": n,
                    "first_person": list(first_person),
                    "first_bag": list(first_bag),
                }
            )
        self.previous[cam] = observations
        return [
            {k: v for k, v in row.items() if k not in {"first_person", "first_bag"}} for row in observations
        ]
