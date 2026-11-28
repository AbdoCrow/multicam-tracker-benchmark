from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .association import GlobalMatcher
from .common import EventRecord, Json, center, iou, unit
from .perception import Encoders


@dataclass
class Item:
    gid: str
    cls: str
    camera: str
    box: list[float]
    last: float
    still_since: float
    status: str = "VISIBLE"
    person: str | None = None
    contact: dict[str, float] = field(default_factory=dict)
    vector: list[float] | None = None
    evidence: list[str] = field(default_factory=list)
    last_det: Json = field(default_factory=dict)
    missing: bool = False


class Memory:
    def __init__(self, manifest: Json, settings: Json, variant: str, encoders: Encoders):
        self.s, self.variant, self.encoders = settings, variant, encoders
        self.distinct = set(settings["distinct_classes"]) - set(manifest.get("indistinguishable_classes", []))
        self.matcher = GlobalMatcher(manifest, settings, variant != "no_topology")
        self.items: dict[str, Item] = {}
        self.locals: dict[str, str] = {}
        self.people_prev: dict[tuple[str, str], np.ndarray] = {}
        self.events: list[Json] = []
        self.features: list[Json] = []
        self.counter = 0

    def emit(
        self,
        kind: str,
        item: Item,
        person: str | None,
        frame: Json,
        evidence: list[str],
        inferred: bool = False,
    ) -> None:
        event = EventRecord(
            kind,
            frame["camera"],
            frame["frame"],
            frame["t"],
            item.gid,
            person,
            0.55 if inferred else 0.90,
            evidence,
            inferred,
        )
        self.events.append(event.record())

    def describe(self, item: Item, d: Json, frame: Json) -> list[float] | None:
        if item.cls not in self.distinct:
            return None
        vector = self.encoders.object_vector(d, self.variant != "unmasked")
        if vector is not None:
            self.features.append(
                {
                    "camera": frame["camera"],
                    "frame": frame["frame"],
                    "global_id": item.gid,
                    "cls": item.cls,
                    "embedding": vector,
                    "bbox": d["bbox"],
                }
            )
        return vector

    @staticmethod
    def touching(box: list[float], d: Json, actor: Json) -> bool:
        polygon = d.get("mask") or [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]
        radius = max(3.0, 0.12 * (box[2] - box[0]))
        return any(
            cv2.pointPolygonTest(np.float32(polygon), tuple(map(float, p)), True) >= -radius
            for p in actor.get("hands", [])
        )

    def carrier_arrived(self, item: Item, row: Json) -> bool:
        previous = [
            s.row
            for s in self.matcher.seen.values()
            if s.entity == item.person and s.row["camera"] == item.camera and s.row["t"] >= item.last - 1e-6
        ]
        return bool(previous) and self.matcher.allowed(max(previous, key=lambda r: r["t"]), row)

    def update(self, frame: Json, rows: list[Json]) -> list[Json]:
        cam, t = frame["camera"], frame["t"]
        people = [r for r in rows if r["cls"] == "person"]
        start = len(self.matcher.records)
        gids = self.matcher.update(frame, people)
        for decision in self.matcher.records[start:]:
            old = decision.get("previous_id")
            if old is None:
                continue
            new = decision["global_id"]
            previous_position = self.people_prev.pop((cam, old), None)
            if previous_position is not None:
                self.people_prev[cam, new] = previous_position
            for item in self.items.values():
                if item.person == old:
                    item.person = new
                if old in item.contact:
                    item.contact[new] = min(item.contact.get(new, t), item.contact.pop(old))
        actors = {gids[r["local"]]: (r, frame["detections"][r["detection"]]) for r in people}
        visible = set()
        objects = [r for r in rows if r["cls"] != "person"]
        active_local = {self.locals[r["local"]] for r in objects if r["local"] in self.locals}
        for r in objects:
            loc, b, cls = r["local"], r["bbox"], r["cls"]
            d = frame["detections"][r["detection"]]
            touching = [p for p, (_, actor) in actors.items() if self.touching(d["bbox"], d, actor)]
            item = self.items.get(self.locals.get(loc, ""))
            if item and item.camera != cam:
                item = None
            if item is None:
                anchors = [
                    a
                    for a in self.items.values()
                    if self.variant != "no_anchors"
                    and a.gid not in active_local
                    and a.camera == cam
                    and a.cls == cls
                    and a.status == "ANCHORED"
                    and iou(a.box, b) > self.s["anchor_iou"]
                ]
                passengers = [
                    a
                    for a in self.items.values()
                    if self.variant != "no_custody"
                    and a.gid not in active_local
                    and a.cls == cls
                    and a.camera != cam
                    and a.person in touching
                    and a.status in ("CARRYING", "LIKELY_CONCEALED")
                    and self.carrier_arrived(a, r)
                ]
                # One ambiguous hand touching two same-class arrivals cannot establish the item's identity.
                if (
                    passengers
                    and sum(
                        any(
                            self.touching(
                                frame["detections"][o["detection"]]["bbox"],
                                frame["detections"][o["detection"]],
                                actors[p][1],
                            )
                            for p in touching
                        )
                        for o in objects
                        if o["cls"] == cls
                    )
                    > 1
                ):
                    passengers = []
                candidates = anchors + passengers
                if len(candidates) == 1 and candidates[0].gid not in visible:
                    item = candidates[0]
                    if passengers:
                        item.status = "CARRYING"
                    item.box, item.camera, item.still_since = b, cam, t
                else:
                    self.counter += 1
                    item = Item(f"O{self.counter}", cls, cam, b, t, t)
                    self.items[item.gid] = item
                self.locals[loc] = item.gid
            visible.add(item.gid)
            gids[loc] = item.gid
            delta = center(d["bbox"]) - center(item.last_det.get("bbox", item.box))
            movement = max(1.0, self.s["movement_fraction"] * min(b[2] - b[0], b[3] - b[1]))
            moving = np.linalg.norm(delta) > movement
            if moving:
                item.still_since = t
            for p in touching:
                item.contact.setdefault(p, t)
            item.contact = {p: s for p, s in item.contact.items() if p in touching}
            if (
                item.status == "VISIBLE"
                and not moving
                and t - item.still_since + 1e-7 >= self.s["settle_seconds"]
            ):
                item.status = "ANCHORED"
                item.vector = self.describe(item, d, frame)
                # Visually distinctive stationary items may also return without a confirmed carrier.
                if item.vector is not None and not item.person:
                    others = [
                        (float(np.dot(unit(item.vector), unit(o.vector))), o)
                        for o in self.items.values()
                        if o is not item
                        and o.cls == cls
                        and o.camera != cam
                        and o.vector is not None
                        and o.missing
                        and self.matcher.allowed({"camera": o.camera, "t": o.last, "bbox": o.box}, r)
                    ]
                    others.sort(key=lambda a: -a[0])
                    if (
                        others
                        and others[0][0] >= self.s["merge_score"]
                        and (len(others) == 1 or others[0][0] - others[1][0] >= self.s["ambiguity_margin"])
                    ):
                        old = others[0][1]
                        prior = item.gid
                        # An open custody hypothesis can only be resolved by its carrier.
                        if old.person is None:
                            del self.items[prior]
                            item.gid = old.gid
                            self.items[item.gid] = item
                            self.locals[loc] = gids[loc] = item.gid
                            self.features[-1]["global_id"] = item.gid
                            visible.add(item.gid)
            if self.variant != "no_custody":
                eligible = []
                for p in touching:
                    row, actor = actors[p]
                    prev = self.people_prev.get((cam, p))
                    velocity = center(row["bbox"]) - prev if prev is not None else np.zeros(2)
                    coupled = (
                        moving
                        and np.linalg.norm(velocity) > 1
                        and np.dot(unit(delta), unit(velocity)) > self.s["velocity_cosine"]
                    )
                    if coupled and t - item.contact[p] + 1e-7 >= self.s["contact_seconds"]:
                        eligible.append(p)
                if item.status in ("ANCHORED", "VISIBLE") and len(eligible) == 1 and len(touching) == 1:
                    item.person, item.status = eligible[0], "CARRYING"
                    self.emit(
                        "PICKED_UP", item, item.person, frame, ["sustained_hand_contact", "coupled_motion"]
                    )
                    item.vector = self.describe(item, d, frame)
                elif (
                    item.status in ("CARRYING", "LIKELY_CONCEALED")
                    and item.person in actors
                    and item.person not in touching
                ):
                    if not moving and t - item.still_since + 1e-7 >= self.s["settle_seconds"]:
                        self.emit("PLACED", item, item.person, frame, ["settled", "carrier_separated"])
                        item.person, item.status = None, "ANCHORED"
                        item.vector = self.describe(item, d, frame)
            item.box, item.last, item.last_det, item.missing = b, t, {"bbox": d["bbox"]}, False
        for item in self.items.values():
            if item.camera != cam or item.gid in visible:
                continue
            item.missing = True
            if self.variant == "no_custody" or item.status not in ("ANCHORED", "CARRYING"):
                continue
            if item.status == "CARRYING" and item.person in actors:
                if iou(item.box, actors[item.person][0]["bbox"]) > 0:
                    item.status = "LIKELY_CONCEALED"
                    self.emit(
                        "LIKELY_CONCEALED",
                        item,
                        item.person,
                        frame,
                        ["last_carrier", "overlap", "disappearance"],
                        True,
                    )
            elif item.status == "ANCHORED" and len(item.contact) == 1:
                p = next(iter(item.contact))
                if (
                    t - item.last >= self.s["contact_seconds"]
                    and item.last - item.contact[p] >= self.s["contact_seconds"]
                    and (p not in actors or iou(item.box, actors[p][0]["bbox"]) == 0)
                ):
                    item.person, item.status = p, "LIKELY_CONCEALED"
                    self.emit(
                        "LIKELY_CONCEALED",
                        item,
                        p,
                        frame,
                        ["prior_contact", "anchor_absent_after_departure"],
                        True,
                    )
        for p, (r, _) in actors.items():
            self.people_prev[cam, p] = center(r["bbox"])
        return [r | {"global_id": gids[r["local"]]} for r in rows]
