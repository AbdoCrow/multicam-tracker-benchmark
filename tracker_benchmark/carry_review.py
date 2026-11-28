"""Render annotated tracker predictions for the prepared two-camera carrying recordings."""

from collections import defaultdict

import cv2
import numpy as np

from .common import iou, lines, load
from .evaluation import frame_key, grouped, pairs
from .video import AMBER, GREEN, INK, MUTED, WHITE, encoder, id_color, label, outline, viewport
from .visible_bags import BAGS, VisibleBags, affinity

NAMES = {
    "botsort": "BoT-SORT",
    "deepocsort": "Deep OC-SORT",
    "bytetrack": "ByteTrack",
    "trajectory_entry": "Multiframe / new tracks",
    "trajectory": "Offline trajectory Re-ID",
}
TITLES = {
    "Date01_Sub01_backpack_back": "Shoulder the backpack",
    "Date01_Sub01_backpack_hand": "Carry the backpack by hand",
    "Date01_Sub01_suitcase_lift": "Carry the suitcase",
    "red-backpack": "Red backpack",
    "black-gear-bag": "Tall black bag",
    "overlapping-backpack": "Black backpack in overlapping views",
}

TRACKERS = ["botsort", "deepocsort", "bytetrack"]
W, H = 1920, 1080
PW, PH = 612, 280


def target_row(people, target, rows):
    """Use one-to-one person matches in a crowd, including every annotated bystander."""
    if not people:
        return None
    rows = [r for r in rows if r["cls"] == "person"]
    weights = np.array([[iou(p["bbox"], r["bbox"]) for r in rows] for p in people])
    for i, j in pairs(weights, 0.5):
        if people[i]["id"] == target:
            return rows[j]
    return None


def crop_target(key, by_cam, focus, interpolate):
    if focus:
        return focus["bbox"]
    if not interpolate:
        return None
    samples = by_cam[key[0]]
    f = key[1]
    if not samples or not samples[0]["frame"] <= f <= samples[-1]["frame"]:
        return None
    after = next(r for r in samples if r["frame"] >= f)
    before = next(r for r in reversed(samples) if r["frame"] <= f)
    w = (f - before["frame"]) / max(1, after["frame"] - before["frame"])
    return (1 - w) * np.array(before["bbox"]) + w * np.array(after["bbox"])


def check_sample(frame, rows, links, person, bag):
    def hits(box, row, field="bbox"):
        return iou(box, row[field]) >= 0.5

    raw = any(d["cls"] in BAGS and hits(bag, d) for d in frame["detections"])
    objects = [r for r in rows if r["cls"] in BAGS and hits(bag, r)]
    ids = {r["global_id"] for r in rows if r["cls"] == "person" and hits(person, r)}
    linked = [link for link in links if hits(bag, link, "bag_bbox") and hits(person, link, "person_bbox")]
    return {
        "raw_bag": raw,
        "tracked_bag": bool(objects),
        "tracker_carrier": any(r.get("carrier") in ids for r in objects),
        "linked_pair": bool(linked),
        "moves_with": any(link["evidence"] == "moves with" for link in linked),
        "other_person_link": any(
            hits(bag, link, "bag_bbox") and not hits(person, link, "person_bbox") for link in links
        ),
    }


def draw_view(base, point, reference, people, target, frame, rows, links):
    img = base.copy()
    if reference is None:
        return img, None, "Outside marked view", None
    track = target_row(people, target, rows)
    detections = frame["detections"]
    raw_people = [d | {"index": i} for i, d in enumerate(detections)]
    detection = target_row(people, target, raw_people)
    if track:
        color = id_color(track["global_id"])
        x, y, _, _ = outline(img, track["bbox"], point, color)
        shown_id = track["global_id"] + ("?" if track.get("provisional") else "")
        label(img, shown_id, x, y - 6, 0.83, color, True)
    elif detection:
        x, y, _, _ = outline(img, detection["bbox"], point, WHITE)
        label(img, "Person / no ID", x, y - 5, 0.65, WHITE, True)
    index = detection["index"] if detection else None
    focused = [r for r in links if r["person_index"] == index]
    if focused:
        link = max(focused, key=lambda r: r["confidence"])
        idx = link["bag_index"]
    else:
        link = None
        candidates = [
            (affinity({"bbox": reference}, d) * d["score"], i)
            for i, d in enumerate(detections)
            if d["cls"] in BAGS and affinity({"bbox": reference}, d) > 0.25
        ]
        idx = max(candidates)[1] if candidates else None
    if idx is None:
        return img, track, "No bag detected near carrier", None
    item = detections[idx]
    obj = next((r for r in rows if r["detection"] == idx and r["cls"] in BAGS), None)
    x, _, _, bottom = outline(img, item["bbox"], point, AMBER)
    tag = obj["global_id"] if obj else "det"
    label(img, f"{item['cls']} {tag}", x, bottom + 23, 0.64, AMBER, True)
    if link:
        cx, cy = point(*np.mean(np.reshape(item["bbox"], (2, 2)), axis=0))
        px, py = point(*np.mean(np.reshape(link["person_bbox"], (2, 2)), axis=0))
        cv2.line(img, (cx, cy), (px, py), INK, 5, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (px, py), AMBER, 2, cv2.LINE_AA)
        for xy in [(cx, cy), (px, py)]:
            cv2.circle(img, xy, 4, AMBER, -1, cv2.LINE_AA)
    evidence = "Bag detection only"
    if link:
        relation = "Moves with" if link["evidence"] == "moves with" else "Near"
        evidence = f"{relation} {link['person_id'] or 'person'}"
    return img, track, evidence, (obj or {}).get("carrier")


def draw_identity_status(screen, top, name, ids, last, current, person, decisions, time, provisional=False):
    a, b = [last.get(cam) for cam in ids]
    current_ids = [current.get(cam) for cam in ids]
    if provisional:
        verdict, subtitle, tint = "Uncertain ID", "Partially visible at the image edge", AMBER
    elif a and b and any(current_ids):
        verdict = "Same ID" if a == b else "Split ID"
        subtitle = "Both cameras now" if all(current_ids) else "Compared with last sighting"
        tint = GREEN if a == b else AMBER
    else:
        verdict = "Awaiting a sighting" if any(current_ids) else "No matched person in view"
        subtitle = "Cross-camera ID"
        tint = MUTED
    label(screen, NAMES[name], 1259, top + 33, 0.98)
    label(screen, verdict, 1259, top + 85, 1.10, tint)
    label(screen, subtitle, 1259, top + 218, 0.66, MUTED)
    if person:
        history = [d for d in decisions[person["local"]] if d["t"] <= time + 1e-6]
        if history and history[-1]["decision"] == "possible" and history[-1]["candidates"]:
            candidate, score = history[-1]["candidates"][0]
            label(
                screen,
                f"Possible {candidate}   /   score {score:.2f}",
                1259,
                top + 255,
                0.71,
                AMBER,
            )
        elif history and history[-1].get("evidence") == "multiframe":
            label(screen, "Confirmed over 3 observations", 1259, top + 255, 0.71, GREEN)


def render_sequence(base, output, records, manual, cache_dir=None, review_title=None):
    seq = records[0]["sequence"]
    m = load(base / "manifest.json")
    ds = m["dataset"]
    cameras = m["cameras"]
    ids = [c["id"] for c in cameras]
    source = load(base / "source.json")
    actor = source.get("focus_person", "actor")
    truth = load(base / "truth.json")["tracks"]
    gt = grouped(truth, frame_key)
    by_cam = {
        c: sorted((r for r in truth if r["id"] == actor and r["camera"] == c), key=lambda r: r["frame"])
        for c in ids
    }
    spotted = {frame_key(g): g["xyxy"] for g in manual["samples"] if g["sequence"] == seq}
    tracks = {}
    decisions = {}
    evidence = {}
    remembered = defaultdict(dict)
    for rec in records:
        name = rec["candidate"]
        folder = output / rec["artifacts"]
        tracks[name] = grouped(lines(folder / "tracks.jsonl"), frame_key)
        decisions[name] = grouped(load(folder / "associations.json"), lambda r: r["local"])
        evidence[name] = VisibleBags()
    keys = {r["provenance"]["cache"] for r in records}
    if len(keys) != 1:
        raise ValueError("Candidates must share the same detector cache")
    source_cache = iter(lines((cache_dir or output / "cache") / (keys.pop() + ".jsonl")))
    target = output / ds / seq / "comparison.mp4"
    samples = []
    screens = 0
    fps = cameras[0]["fps"]
    if len(ids) != 2 or fps not in {2, 10} or any(c["fps"] != fps for c in cameras):
        raise ValueError("These review layouts require the synchronized real-carry camera pair")
    streams = [load(base / c["images"]) for c in cameras]
    with encoder(target, W, H, 10) as write:
        for tick in zip(*streams, strict=True):
            current = defaultdict(dict)
            provisional = defaultdict(bool)
            time = tick[0]["t"]
            batch = {obs["camera"]: obs for obs in (next(source_cache) for _ in cameras)}
            screen = np.full((H, W, 3), INK, np.uint8)
            label(screen, (review_title + "  /  " if review_title else "") + TITLES[seq], 22, 44, 1.03)
            label(screen, f"{ds}   |   {fps:g} source FPS   |   {time:.1f} s", 1266, 43, 0.84, MUTED)
            for j, (camera, f) in enumerate(zip(ids, tick, strict=True)):
                key = (camera, f["frame"])
                frame = batch[camera]
                if frame_key(frame) != key or abs(frame["t"] - time) > 1e-5 or abs(f["t"] - time) > 1e-5:
                    raise ValueError(f"Evidence and recording out of sync at {key}")
                frame["detections"] = [
                    {k: d[k] for k in ("bbox", "score", "cls", "hands") if k in d}
                    for d in frame["detections"]
                ]
                people = [r for r in gt[key] if r["cls"] == "person"]
                marked = next((r for r in people if r["id"] == actor), None)
                focus = crop_target(key, by_cam, marked, ds == "BEHAVE")
                if ds == "BEHAVE" and marked is None and focus is not None:
                    people = [{"id": actor, "bbox": focus}]
                bag = (
                    spotted.get(key)
                    if ds == "WILDTRACK"
                    else next((r["bbox"] for r in gt[key] if r["id"] == "prop"), None)
                )
                image = cv2.imread(str(base / f["path"]))
                if image is None:
                    raise FileNotFoundError(f["path"])
                panel, point = viewport(image, PW, PH, focus)
                del image
                label(screen, "Camera " + camera, 18 + j * (PW + 9), 84, 0.80, MUTED)
                for i, rec in enumerate(records):
                    name = rec["candidate"]
                    rows = tracks[name][key]
                    associated = evidence[name].update(frame, rows)
                    tile, person, description, carrier = draw_view(
                        panel, point, focus, people, actor, frame, rows, associated
                    )
                    top = 98 + i * 308
                    left = 12 + j * (PW + 9)
                    screen[top : top + PH, left : left + PW] = tile
                    gid = person["global_id"] if person else None
                    uncertain = bool(person and person.get("provisional"))
                    provisional[name] |= uncertain
                    if gid and not uncertain:
                        remembered[name][camera] = gid
                    current[name][camera] = None if uncertain else gid
                    gid_text = (gid + "?" if uncertain else gid) or (
                        "last " + remembered[name][camera] if camera in remembered[name] else "--"
                    )
                    label(
                        screen, f"{camera}   {gid_text}    |    {description}", 1260, top + 133 + j * 40, 0.77
                    )
                    if carrier:
                        label(tile, f"Tracker carrier {carrier}", 8, PH - 10, 0.68, GREEN, True)
                        screen[top : top + PH, left : left + PW] = tile
                    if j == 1:
                        draw_identity_status(
                            screen,
                            top,
                            name,
                            ids,
                            remembered[name],
                            current[name],
                            person,
                            decisions[name],
                            time,
                            provisional[name],
                        )
                    if marked is not None and bag is not None:
                        samples.append(
                            {
                                "sequence": seq,
                                "dataset": ds,
                                "candidate": name,
                                "camera": camera,
                                "frame": key[1],
                                "t": time,
                                **check_sample(frame, rows, associated, marked["bbox"], bag),
                            }
                        )
            label(
                screen,
                "P = person ID     O = object ID     det = detection only     Gold line = observed bag-person link",
                20,
                1045,
                0.80,
            )
            copies = 10 // fps
            for _ in range(int(copies)):
                write(memoryview(screen))
            screens += int(copies)
        if next(source_cache, None) is not None:
            raise ValueError("Unused observations at end of cache")
    print(f"{seq}: {screens} frames", flush=True)
    return target, samples, screens
