from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment
from trackeval.metrics import CLEAR, HOTA, Identity

from .common import Json, iou, unit


def frame_key(row: Json) -> tuple[str, int]:
    return row["camera"], row["frame"]


def grouped(rows: list[Json], key: Callable) -> dict:
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def pairs(weights: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    if not weights.size:
        return []
    valid = weights >= threshold
    values = valid * (max(weights.shape) + 1 + weights)
    a, b = linear_sum_assignment(-values)
    return [(int(i), int(j)) for i, j in zip(a, b) if valid[i, j]]


def evaluation_data(
    gt: list[Json], pred: list[Json], keys: list[tuple], field: str
) -> tuple[Json, dict, dict]:
    valid = set(keys)
    gt = [r for r in gt if frame_key(r) in valid]
    pred = [r for r in pred if frame_key(r) in valid]
    g_ids = {v: i for i, v in enumerate(sorted({r["id"] for r in gt}))}
    p_ids = {v: i for i, v in enumerate(sorted({r[field] for r in pred}))}
    gs, ps = grouped(gt, frame_key), grouped(pred, frame_key)
    data: Json = {
        "gt_ids": [],
        "tracker_ids": [],
        "similarity_scores": [],
        "num_gt_ids": len(g_ids),
        "num_tracker_ids": len(p_ids),
        "num_timesteps": len(keys),
        "num_gt_dets": len(gt),
        "num_tracker_dets": len(pred),
    }
    hits = Counter()
    observations = {}
    for k in keys:
        left, right = gs[k], ps[k]
        sim = np.array(
            [[iou(a["bbox"], b["bbox"]) if a["cls"] == b["cls"] else 0 for b in right] for a in left],
            dtype=float,
        ).reshape(len(left), len(right))
        data["gt_ids"].append(np.array([g_ids[r["id"]] for r in left], dtype=int))
        data["tracker_ids"].append(np.array([p_ids[r[field]] for r in right], dtype=int))
        data["similarity_scores"].append(sim)
        for i, j in pairs(sim, 0.5):
            pid, truth_id = right[j][field], left[i]["id"]
            hits[pid, truth_id] += 1
            observations[k + (truth_id,)] = pid
    counts = np.zeros((len(p_ids), len(g_ids)))
    for (pid, gid), n in hits.items():
        counts[p_ids[pid], g_ids[gid]] = n
    inv_g, inv_p = list(g_ids), list(p_ids)
    rr, cc = linear_sum_assignment(-counts)
    mapping = {inv_p[i]: inv_g[j] for i, j in zip(rr, cc) if counts[i, j] > 0}
    return data, mapping, observations


def pr(tp: int, predicted: int, eligible: int) -> Json:
    return {
        "tp": tp,
        "predicted": predicted,
        "eligible": eligible,
        "precision": tp / predicted if predicted else None,
        "recall": tp / eligible if eligible else None,
        "F1": 2 * tp / (predicted + eligible) if predicted + eligible else None,
    }


def retrieval(samples: list[Json]) -> Json:
    hits, aps = [], []
    for q in samples:
        gallery = [s for s in samples if s["camera"] != q["camera"] and s["cls"] == q["cls"]]
        ranking = sorted(gallery, key=lambda g: -np.dot(unit(q["embedding"]), unit(g["embedding"])))
        flags = np.array([g["id"] == q["id"] for g in ranking])
        if flags.sum():
            hits.append(int(flags[0]))
            aps.append(float(np.mean(np.cumsum(flags)[flags] / np.arange(1, len(flags) + 1)[flags])))
    return {
        "eligible": len(aps),
        "rank1": float(np.mean(hits)) if hits else None,
        "mAP": float(np.mean(aps)) if aps else None,
    }


def evaluate(
    manifest: Json,
    truth: Json,
    frames: list[Json],
    rows: list[Json],
    events: list[Json],
    associations: list[Json],
    features: list[Json],
    tolerance: float,
) -> Json:
    coverage = set(manifest["coverage"])
    unavailable = {"value": None, "reason": "Annotation coverage unavailable"}
    out = {
        k: unavailable for k in ("local", "global", "handoffs", "retrieval", "events", "chains", "anchors")
    }
    keys = sorted({frame_key(f) for f in frames})
    valid_keys = set(keys)
    if "labeled_frames" in truth:
        valid_keys &= {(r["camera"], r["frame"]) for r in truth["labeled_frames"]}
    keys = [k for k in keys if k in valid_keys]
    gt = [r for r in truth.get("tracks", []) if frame_key(r) in valid_keys]
    tracked = [r for r in rows if frame_key(r) in valid_keys]
    classes = set(truth.get("exhaustive_classes", {r["cls"] for r in gt}))
    gt = [r for r in gt if r["cls"] in classes]
    tracked = [r for r in tracked if r["cls"] in classes]
    _, mapping, observations = evaluation_data(gt, tracked, keys, "global_id")
    visible_gt = {(r["camera"], r["frame"], r["id"]) for r in gt}
    if "mot" in coverage:
        metrics = [HOTA(), Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False})]
        summaries = {}
        measures = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "Frag")

        def formatted(result: list[dict]) -> Json:
            values = {k: float(np.mean(v)) for res in result for k, v in res.items() if k in measures}
            return {k: int(v) if k in ("IDSW", "Frag") else v for k, v in values.items()}

        combined = defaultdict(dict)
        for cam in sorted({k[0] for k in keys}):
            for cls in sorted(classes):
                left = [r for r in gt if r["camera"] == cam and r["cls"] == cls]
                right = [r for r in tracked if r["camera"] == cam and r["cls"] == cls]
                if not left and not right:
                    continue
                data, _, _ = evaluation_data(left, right, [k for k in keys if k[0] == cam], "local")
                result = [m.eval_sequence(data) for m in metrics]
                name = cam + "/" + cls
                summaries[name] = formatted(result)
                for group in {cls, "overall", "objects" if cls != "person" else "person"}:
                    combined[group][name] = result
        for group, parts in combined.items():
            summaries[group] = formatted(
                [m.combine_sequences({k: v[i] for k, v in parts.items()}) for i, m in enumerate(metrics)]
            )
        out["local"] = summaries
    if "global" in coverage:
        left, right = [r for r in gt if r["cls"] == "person"], [r for r in tracked if r["cls"] == "person"]
        data, _, _ = evaluation_data(left, right, keys, "global_id")
        scores = Identity({"PRINT_CONFIG": False}).eval_sequence(data)
        out["global"] = {k: float(scores[k]) for k in ("IDF1", "IDTP", "IDFP", "IDFN")}
        kinds_by_pair = defaultdict(set)
        for edge in manifest.get("edges", []):
            kinds_by_pair[edge["from"], edge["to"]].add(edge["kind"])
            if edge["kind"] == "overlap":
                kinds_by_pair[edge["to"], edge["from"]].add("overlap")
        edge_kind = {
            pair: next(iter(kinds)) if len(kinds) == 1 else "mixed" for pair, kinds in kinds_by_pair.items()
        }
        arrivals = []
        for gid, records in grouped(left, lambda r: r["id"]).items():
            visited = {}
            for r in sorted(records, key=lambda r: (r["t"], r["camera"])):
                c, t = r["camera"], r["t"]
                other = [cam for cam in visited if cam != c and visited[cam] >= visited.get(c, -np.inf)]
                if (c not in visited or t - visited[c] > 1.5) and other:
                    origin = max(other, key=visited.get)
                    arrivals.append((gid, origin, c, t))
                visited[c] = t
        merges = [a for a in associations if a["decision"] == "merge"]
        sightings = grouped(right, lambda r: r["global_id"])
        origins = []
        for a in merges:
            prior = [
                r
                for r in sightings[a["global_id"]]
                if r["camera"] != a["camera"] and (r["t"], r["camera"]) <= (a["t"], a["camera"])
            ]
            origins.append(max(prior, key=lambda r: r["t"]) if prior else None)
        sim = np.zeros((len(arrivals), len(merges)))
        for i, (gid, source, c, t) in enumerate(arrivals):
            for j, (a, prior) in enumerate(zip(merges, origins)):
                if (
                    c == a["camera"]
                    and prior is not None
                    and prior["camera"] == source
                    and observations.get((source, prior["frame"], gid)) == a["global_id"]
                    and abs(t - a["t"]) <= tolerance
                    and mapping.get(a["global_id"]) == gid
                    and observations.get((c, a["frame"], gid)) == a["global_id"]
                ):
                    sim[i, j] = 1 / (1 + abs(t - a["t"]))
        matched = pairs(sim, 1e-8)
        n = len(matched)
        actual_kind = [edge_kind.get((a, b), "unconfigured") for _, a, b, _ in arrivals]
        predicted_kind = [
            edge_kind.get((p["camera"], a["camera"]), "unconfigured") if p else "unconfigured"
            for a, p in zip(merges, origins)
        ]
        out["handoffs"] = pr(n, len(merges), len(arrivals)) | {
            "wrong_or_unmatched_merges": len(merges) - n,
            "unresolved": sum(a["decision"] == "possible" for a in associations),
            "by_topology": {
                kind: pr(
                    sum(actual_kind[i] == kind for i, _ in matched),
                    predicted_kind.count(kind),
                    actual_kind.count(kind),
                )
                for kind in sorted({"blind", "overlap", "unconfigured"} | set(edge_kind.values()))
            },
        }
    if "retrieval" in coverage:
        samples = []
        frame_map = {frame_key(f): f for f in frames}
        for r in tracked:
            if r["cls"] == "person":
                d = frame_map[frame_key(r)]["detections"][r["detection"]]
                if d.get("embedding") and d.get("quality", d.get("score", 0)) >= 0.55:
                    samples.append(r | {"embedding": d["embedding"]})
        samples.extend(features)
        by_track = defaultdict(list)
        gt_by_frame = grouped(gt, frame_key)
        for r in samples:
            options = [
                (iou(r["bbox"], g["bbox"]), g["id"])
                for g in gt_by_frame[frame_key(r)]
                if g["cls"] == r["cls"]
            ]
            score, gid = max(options, default=(0, ""))
            if score >= 0.5:
                by_track[r["cls"], r["camera"], gid].append(r["embedding"])
        vectors = [
            {"cls": c, "camera": cam, "id": gid, "embedding": unit(np.mean(v, axis=0))}
            for (c, cam, gid), v in sorted(by_track.items())
        ]
        out["retrieval"] = {
            kind: retrieval([r for r in vectors if (r["cls"] == "person") == person])
            for kind, person in (("person", True), ("distinct_objects", False))
        }
    if "anchors" in coverage:
        recovered = wrong = 0
        for a in truth["anchors"]:
            cam, obj = a["camera"], a["object"]
            before = next(
                (
                    observations[cam, f, obj]
                    for f in range(a["before"], a.get("before_start", a["before"]) - 1, -1)
                    if (cam, f, obj) in observations
                ),
                None,
            )
            after = next(
                (
                    observations[cam, f, obj]
                    for f in range(a["after"], a.get("after_end", a["after"]) + 1)
                    if (cam, f, obj) in observations
                ),
                None,
            )
            recovered += int(before is not None and before == after)
            wrong += int(
                after is not None
                and any(
                    pid == after and g != obj and c == cam and f <= a["before"]
                    for (c, f, g), pid in observations.items()
                )
            )
        n = len(truth["anchors"])
        out["anchors"] = {
            "correct": recovered,
            "eligible": n,
            "rate": recovered / n if n else None,
            "false_rebindings": wrong,
        }
    matches = {}
    if "events" in coverage or "chains" in coverage:
        event_scores = {}
        for kind in ("PICKED_UP", "PLACED"):
            actual = [(i, e) for i, e in enumerate(truth.get("events", [])) if e["type"] == kind]
            predictions = [e for e in events if e["type"] == kind and not e.get("inferred")]
            if "event_windows" in truth:
                predictions = [
                    e
                    for e in predictions
                    if any(
                        w["camera"] == e["camera"] and w["start"] <= e["t"] <= w["end"]
                        for w in truth["event_windows"]
                    )
                ]
            sim = np.zeros((len(actual), len(predictions)))
            for i, (_, a) in enumerate(actual):
                for j, p in enumerate(predictions):
                    dt = max(a["start"] - p["t"], p["t"] - a["end"], 0)

                    def correct_identity(role: str) -> bool:
                        if a.get(role) is None:
                            return True
                        key = p["camera"], p["frame"], a[role]
                        return mapping.get(p[role]) == a[role] and (
                            key not in visible_gt or observations.get(key) == p[role]
                        )

                    if (
                        a["camera"] == p["camera"]
                        and dt <= (0 if a.get("interval") else tolerance)
                        and all(correct_identity(k) for k in ("object", "person"))
                    ):
                        sim[i, j] = 1 / (1 + dt)
            matched = pairs(sim, 1e-8)
            for i, j in matched:
                matches[actual[i][0]] = predictions[j]
            event_scores[kind] = pr(len(matched), len(predictions), len(actual))
        if "events" in coverage:
            out["events"] = event_scores
        failures = []
        for index, annotation in enumerate(truth.get("events", [])):
            if index in matches:
                continue
            margin = 0 if annotation.get("interval") else tolerance

            def within(row: Json) -> bool:
                return (
                    row["camera"] == annotation["camera"]
                    and annotation["start"] - margin <= row["t"] <= annotation["end"] + margin
                )

            window = [f for f in frames if within(f)]
            counts = Counter(d["cls"] for f in window for d in f.get("detections", []))
            local_counts = Counter(r["cls"] for r in rows if within(r))
            competing = [e["type"] for e in events if within(e)]
            if not window:
                reason = "No sampled frames in event window"
            elif not any(k != "person" for k in counts):
                reason = "No configured object class detected in event window"
            elif not any(k != "person" for k in local_counts):
                reason = "Object detections produced no local object track in event window"
            elif annotation["type"] not in competing:
                reason = "Local tracks present without the annotated custody transition"
            else:
                reason = "Event timing, identity, or one-to-one assignment mismatch"
            failures.append(
                {
                    "annotation": annotation,
                    "sampled_frames": len(window),
                    "detections": dict(counts),
                    "local_observations": dict(local_counts),
                    "predicted_events": competing,
                    "diagnostic": reason,
                }
            )
        out["missed_event_evidence"] = failures
    if "chains" in coverage:
        transfers = []
        pickups_by_object = {}
        for event in sorted(events, key=lambda e: e["t"]):
            if event.get("inferred"):
                continue
            if event["type"] == "PICKED_UP":
                pickups_by_object[event["object"]] = event
            elif event["type"] == "PLACED":
                pickup = pickups_by_object.pop(event["object"], None)
                if (
                    pickup
                    and pickup["person"] == event["person"]
                    and pickup["camera"] != event["camera"]
                    and pickup["t"] < event["t"]
                ):
                    transfers.append((pickup, event))
        details = []
        for c in truth["chains"]:
            if not c.get("verifiable", True):
                continue
            endpoints = []
            for kind, cam, when in (
                ("PICKED_UP", c["source"], c["pickup"]),
                ("PLACED", c["destination"], c["placement"]),
            ):
                choices = [
                    (abs(e["start"] - when), i)
                    for i, e in enumerate(truth["events"])
                    if e["type"] == kind
                    and e["camera"] == cam
                    and e["object"] == c["object"]
                    and e["person"] == c["person"]
                    and e["start"] - tolerance <= when <= e["end"] + tolerance
                ]
                endpoints.append(matches.get(min(choices)[1]) if choices else None)
            a, b = endpoints
            ok = any(a is pickup and b is placement for pickup, placement in transfers)
            details.append(
                c | {"correct": ok, "matched_endpoints": [e["clip"] if e else None for e in endpoints]}
            )
        correct = sum(d["correct"] for d in details)

        def in_window(e: Json, window: Json) -> bool:
            return e["camera"] == window["camera"] and window["start"] <= e["t"] <= window["end"]

        negatives = truth.get("negative_intervals", [])
        ambiguous = truth.get("ambiguous_intervals", [])
        out["chains"] = {
            "correct": correct,
            "eligible": len(details),
            "accuracy": correct / len(details) if details else None,
            "false_confirmed_on_negatives": sum(
                any(in_window(pickup, w) or in_window(placement, w) for w in negatives)
                for pickup, placement in transfers
            ),
            "negative_intervals": len(negatives),
            "ambiguous_intervals": len(ambiguous),
            "ambiguous_abstentions": sum(
                not any(in_window(pickup, w) or in_window(placement, w) for pickup, placement in transfers)
                for w in ambiguous
            ),
            "details": details,
        }
    return out
