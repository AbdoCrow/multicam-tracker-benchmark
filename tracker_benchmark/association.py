from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .common import Association, Json, unit


@dataclass
class Sighting:
    entity: str
    row: Json
    vector: np.ndarray | None
    count: int


class GlobalMatcher:
    def __init__(self, manifest: Json, settings: Json, topology: bool):
        self.edges = manifest["edges"]
        self.cameras = {c["id"]: c for c in manifest["cameras"]}
        self.s, self.topology = settings, topology
        self.seen: dict[str, Sighting] = {}
        self.records: list[Json] = []
        self.next_id = 0
        self.votes: dict[str, tuple[str, float, list[tuple[float, float | None]]]] = {}

    @staticmethod
    def foot(row: Json) -> np.ndarray:
        x, y, r, b = row["bbox"]
        return np.array([(x + r) / 2, b])

    def zone(self, row: Json, name: str | None) -> bool:
        if not name:
            return True
        polygon = self.cameras[row["camera"]]["zones"][name]
        return cv2.pointPolygonTest(np.float32(polygon), tuple(self.foot(row)), False) >= 0

    def ground_distance(self, a: Json, b: Json) -> float | None:
        positions = []
        for row in (a, b):
            h = self.cameras[row["camera"]].get("homography")
            if h is None:
                return None
            p = np.asarray(h) @ np.append(self.foot(row), 1.0)
            if abs(p[2]) < 1e-9:
                return np.inf
            positions.append(p[:2] / p[2])
        return float(np.linalg.norm(positions[0] - positions[1]))

    def allowed(self, previous: Json, row: Json) -> bool:
        if previous["camera"] == row["camera"]:
            return False
        if not self.topology:
            return True
        dt = row["t"] - previous["t"]
        for edge in self.edges:
            a, b = edge["from"], edge["to"]
            if edge["kind"] == "blind":
                if (a, b) == (previous["camera"], row["camera"]) and edge["min"] <= dt <= edge["max"]:
                    if self.zone(previous, edge.get("exit_zone")) and self.zone(row, edge.get("entry_zone")):
                        distance = (
                            self.ground_distance(previous, row)
                            if self.s.get("reid_confirmation") == "multiframe"
                            else None
                        )
                        if distance is None or distance <= self.s["max_ground_distance"] + 3.5 * dt:
                            return True
            elif {a, b} == {previous["camera"], row["camera"]} and abs(dt) <= self.s["overlap_tolerance"]:
                distance = self.ground_distance(previous, row)
                if distance is None or distance <= self.s["max_ground_distance"]:
                    return True
        return False

    def candidate_score(self, vector, row, recent):
        if any(
            row["t"] - s.row["t"] <= self.s["overlap_tolerance"] and not self.allowed(s.row, row)
            for s in recent
        ):
            return -2.0
        scores = []
        for sight in recent:
            if sight.vector is None or not self.allowed(sight.row, row):
                continue
            score = float(vector @ sight.vector)
            if (
                self.topology
                and self.s.get("reid_confirmation") == "multiframe"
                and abs(row["t"] - sight.row["t"]) <= self.s["overlap_tolerance"]
                and score >= self.s["possible_score"]
            ):
                distance = self.ground_distance(sight.row, row)
                if distance is not None:
                    score = min(
                        1.0, score + 0.08 * max(0.0, 1 - distance / max(1e-9, self.s["max_ground_distance"]))
                    )
            scores.append(score)
        return max(scores, default=-2.0)

    def update(self, frame: Json, people: list[Json]) -> dict[str, str]:
        pending = []
        occupied = set()
        features = {}
        for r in people:
            loc = r["local"]
            d = frame["detections"][r["detection"]]
            seen = self.seen.get(loc)
            good = d.get("quality", d["score"]) >= self.s["min_quality"]
            vec = d.get("embedding") if good else None
            v = unit(vec) if vec is not None else None
            if seen and seen.vector is None and v is not None:
                # First usable crop after a partial entry. Previous provisional records retain their evidence.
                pending.append(r)
                features[loc] = v
                occupied.add(seen.entity)
            elif seen:
                seen.row, seen.count = r, seen.count + 1
                if v is not None and (
                    seen.vector is None or (seen.count - 1) % self.s["person_cadence"] == 0
                ):
                    seen.vector = v if seen.vector is None else unit(0.9 * seen.vector + 0.1 * v)
                occupied.add(seen.entity)
            else:
                pending.append(r)
                features[loc] = v
        groups: dict[str, list[Sighting]] = {}
        for sight in self.seen.values():
            if sight.entity not in occupied:
                groups.setdefault(sight.entity, []).append(sight)
        ids = sorted(groups)
        scores = np.full((len(pending), len(ids)), -2.0)
        for i, r in enumerate(pending):
            v = features[r["local"]]
            if v is None:
                continue
            for j, gid in enumerate(ids):
                group = groups[gid]
                latest = max(s.row["t"] for s in group)
                recent = [s for s in group if latest - s.row["t"] <= self.s["overlap_tolerance"]]
                scores[i, j] = self.candidate_score(v, r, recent)
        # Abstention participates in assignment so a weak row cannot displace a strong one.
        padded = np.column_stack((scores, np.full((len(pending), len(pending)), self.s["merge_score"])))
        assignment = dict(zip(*linear_sum_assignment(-padded))) if pending else {}
        for i, r in enumerate(pending):
            ranked = sorted(
                [(g, float(s)) for g, s in zip(ids, scores[i]) if s >= self.s["possible_score"]],
                key=lambda pair: (-pair[1], pair[0]),
            )
            j = assignment[i]
            decision = "possible" if ranked else "new"
            self.next_id += 1
            prior = self.seen.get(r["local"])
            gid = prior.entity if prior else f"P{self.next_id}"
            if j < len(ids):
                alternatives = list(np.delete(scores[i], j)) + list(np.delete(scores[:, j], i))
                if (
                    scores[i, j] >= self.s["merge_score"]
                    and scores[i, j] - max(alternatives, default=-2) >= self.s["ambiguity_margin"]
                ):
                    gid, decision = ids[j], "merge"
            self.seen[r["local"]] = Sighting(gid, r, features[r["local"]], 1)
            self.records.append(
                asdict(Association(r["camera"], r["frame"], r["t"], r["local"], gid, decision, ranked))
            )
        if self.s.get("reid_confirmation") == "multiframe" and people:
            self.confirm_across_frames(frame, people)
        return {r["local"]: self.seen[r["local"]].entity for r in people}

    def confirm_across_frames(self, frame: Json, people: list[Json]) -> None:
        """Revisit provisional people using repeated, unambiguous, topology-valid observations."""
        groups: dict[str, list[Sighting]] = {}
        for sight in self.seen.values():
            groups.setdefault(sight.entity, []).append(sight)
        present = {self.seen[r["local"]].entity for r in people}
        ids = sorted(groups.keys() - present)
        now = frame["t"]
        scores = np.full((len(people), len(ids)), -2.0)
        for i, row in enumerate(people):
            det = frame["detections"][row["detection"]]
            if det.get("quality", det["score"]) < self.s["min_quality"] or det.get("embedding") is None:
                continue
            query = unit(det["embedding"])
            for j, entity in enumerate(ids):
                group = groups[entity]
                latest = max(s.row["t"] for s in group)
                recent = [s for s in group if latest - s.row["t"] <= self.s["overlap_tolerance"]]
                scores[i, j] = self.candidate_score(query, row, recent)
        for i, row in enumerate(people):
            loc = row["local"]
            current = self.seen[loc]
            if not ids or len(groups[current.entity]) != 1:
                self.votes.pop(loc, None)
                continue
            j = int(np.argmax(scores[i]))
            candidate, score = ids[j], float(scores[i, j])
            rivals = [*np.delete(scores[i], j), *np.delete(scores[:, j], i)]
            # A provisional identity can join an older one. The reverse would allow reciprocal ID swaps.
            if (
                int(candidate[1:]) >= int(current.entity[1:])
                or score < self.s["merge_score"] - 0.10
                or score - max(rivals, default=-2.0) < self.s["ambiguity_margin"]
            ):
                self.votes.pop(loc, None)
                continue
            previous, last, votes = self.votes.get(loc, ("", -np.inf, []))
            if previous != candidate or now - last > 1.0:
                votes = []
            elif now - last < 0.18:
                continue
            # Blind transitions can repeatedly score the same stale source view.
            # Only synchronized observations from different cameras earn the lower threshold.
            source_time = max(
                (
                    s.row["t"]
                    for s in groups[candidate]
                    if s.vector is not None
                    and 0 <= now - s.row["t"] <= self.s["overlap_tolerance"]
                    and self.allowed(s.row, row)
                ),
                default=None,
            )
            votes = (votes + [(score, source_time)])[-3:]
            self.votes[loc] = (candidate, now, votes)
            source_times = {stamp for _, stamp in votes if stamp is not None}
            required = self.s["merge_score"] - (0.06 if len(source_times) == 3 else 0.0)
            confidence = [value for value, _ in votes]
            if len(votes) == 3 and np.mean(confidence) >= required:
                previous_id = current.entity
                current.entity = candidate
                self.votes.pop(loc, None)
                entry = asdict(
                    Association(
                        row["camera"], row["frame"], now, loc, candidate, "merge", [(candidate, score)]
                    )
                )
                self.records.append(
                    entry | {"evidence": "multiframe", "scores": confidence, "previous_id": previous_id}
                )
