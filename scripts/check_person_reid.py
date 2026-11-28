"""Evaluate repeated person re-identification on frozen local tracks and camera embeddings."""

import argparse
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from trackeval.metrics import Identity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render_carry_comparisons import ORDER, reel

from tracker_benchmark.association import GlobalMatcher
from tracker_benchmark.carry_review import NAMES, TITLES, TRACKERS, render_sequence
from tracker_benchmark.common import atomic, lines, load, save, write_lines
from tracker_benchmark.evaluation import evaluation_data, frame_key, grouped
from tracker_benchmark.video import INK, MUTED, WHITE, label


def before_after(output, dest):
    clip = Path("BEHAVE/Date01_Sub01_backpack_hand/comparison.mp4")
    if not all((p / clip).is_file() for p in (output, dest)):
        return False
    screen = np.full((850, 1920, 3), INK, np.uint8)
    label(screen, "Hand-carried backpack   /   Same person in two cameras", 18, 48, 1.15)
    for i, (root, caption) in enumerate(((output, "Entry decision"), (dest, "Repeated observations"))):
        cap = cv2.VideoCapture(str(root / clip), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, 6000)
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (1080, 1920):
                return False
        finally:
            cap.release()
        y = 58 + i * 365
        label(screen, caption, 18, y + 32, 0.97, WHITE)
        label(screen, "Camera k1", 18, y + 66, 0.76, MUTED)
        label(screen, "Camera k2", 638, y + 66, 0.76, MUTED)
        screen[y + 78 : y + 358] = frame[98:378]
    label(
        screen,
        "BEHAVE   /   10.0 s on the recording clock   /   Same local BoT-SORT tracks and person embeddings",
        18,
        832,
        0.79,
        MUTED,
    )
    if not cv2.imwrite(str(dest / "before-after.png"), screen):
        raise OSError("Could not write the identity comparison")
    return True


def score(truth, tracks, actor):
    people = [r for r in truth["tracks"] if r["cls"] == "person"]
    keys = sorted({frame_key(f) for f in truth["labeled_frames"]})
    valid = set(keys)
    rows = [r for r in tracks if frame_key(r) in valid and r["cls"] == "person"]
    data, _, matched = evaluation_data(people, rows, keys, "global_id")
    identity = Identity({"PRINT_CONFIG": False}).eval_sequence(data)
    visible = defaultdict(list)
    for r in people:
        pred = matched.get((*frame_key(r), r["id"]))
        visible[r["t"]].append((r["camera"], r["id"], pred))
    paired = consistent = wrong = 0
    identities = defaultdict(lambda: defaultdict(set))
    for observations in visible.values():
        for camera, person, predicted in observations:
            if predicted is not None:
                identities[predicted][camera].add(person)
        for (cam, a, i), (other, b, j) in combinations(observations, 2):
            if cam == other:
                continue
            if a == b == actor:
                paired += 1
                consistent += int(i is not None and i == j)
            if a != b and i is not None and i == j:
                wrong += 1
    conflicts = sum(
        any(a != b for left, right in combinations(cameras.values(), 2) for a in left for b in right)
        for cameras in identities.values()
    )
    return {
        "IDF1": float(identity["IDF1"]),
        "IDTP": int(identity["IDTP"]),
        "IDFP": int(identity["IDFP"]),
        "IDFN": int(identity["IDFN"]),
        "focus_paired": paired,
        "focus_same_id": consistent,
        "simultaneous_wrong_pairs": wrong,
        "conflicting_cross_camera_ids": conflicts,
    }, matched


def replay(rec, data, output, dest, manual):
    seq, name = rec["sequence"], rec["candidate"]
    base = data / seq
    calibrated = base / "manifest-calibrated.json"
    m = load(calibrated if calibrated.is_file() else base / "manifest.json")
    truth = load(base / "truth.json")
    actor = load(base / "source.json").get("focus_person", "actor")
    folder = output / rec["artifacts"]
    old = [r for r in lines(folder / "tracks.jsonl") if r["cls"] == "person"]
    by_frame = grouped(old, frame_key)
    cache = output / "cache" / (rec["provenance"]["cache"] + ".jsonl")
    settings = rec["provenance"]["config"]["settings"] | {"reid_confirmation": "multiframe"}
    matcher = GlobalMatcher(m, settings, True)
    updated = []
    for f in lines(cache):
        rows = by_frame[frame_key(f)]
        ids = matcher.update(f, rows)
        updated.extend(r | {"global_id": ids[r["local"]]} for r in rows)
    artifact = Path(m["dataset"]) / seq / name
    write_lines(dest / artifact / "tracks.jsonl", updated)
    save(dest / artifact / "associations.json", matcher.records)
    a, old_matches = score(truth, old, actor)
    b, new_matches = score(truth, updated, actor)
    if abs(a["IDF1"] - rec["metrics"]["global"]["IDF1"]) > 1e-6:
        raise ValueError(f"Frozen baseline IDF1 does not reproduce for {seq}/{name}")
    spots = [(s["camera"], s["frame"], actor) for s in manual["samples"] if s["sequence"] == seq]
    for counts, matched in ((a, old_matches), (b, new_matches)):
        ids = [matched.get(k) for k in spots]
        counts["focus_spot_ids"] = ids
        counts["same_id_all_spots"] = bool(ids) and None not in ids and len(set(ids)) == 1
    return (rec | {"artifacts": str(artifact)}), {
        "dataset": m["dataset"],
        "sequence": seq,
        "candidate": name,
        "entry": a,
        "multiframe": b,
        "calibrated": calibrated.is_file(),
        "confirmed_retries": sum(r.get("evidence") == "multiframe" for r in matcher.records),
    }


def review(data, output, dest, video):
    cv2.setNumThreads(1)
    manual = load(Path(__file__).resolve().parents[1] / "configs/datasets/wildtrack_carry_spotchecks.json")
    records = load(output / "results.json")["runs"]
    audit = []
    movies = []
    for seq in ORDER:
        candidates = []
        for rec in sorted(
            (r for r in records if r["sequence"] == seq and r["variant"] == "full"),
            key=lambda r: TRACKERS.index(r["candidate"]),
        ):
            revised, stats = replay(rec, data, output, dest, manual)
            candidates.append(revised)
            audit.append(stats)
        if video and candidates:
            p, _, _ = render_sequence(data / seq, dest, candidates, manual, output / "cache", "Person Re-ID")
            movies.append(p)
    if not audit:
        raise ValueError("No full real-carry runs found")
    if video and movies:
        reel(dest, movies)
        before_after(output, dest)
    save(dest / "identity-checks.json", audit)
    with atomic(dest / "review.md") as f:
        print("# Person identity across cameras\n", file=f)
        if video:
            print("[Watch the six revised comparisons](tracker-review.mp4)\n", file=f)
            if (dest / "before-after.png").is_file():
                print("[Compare the same frame before and after](before-after.png)\n", file=f)
        print(
            "The detector, local track boxes and OSNet embeddings are frozen. The trial revisits provisional IDs after three time-separated, unambiguous observations. Strong entry matches can still merge immediately. The campus trial also uses the released camera calibration to check ground positions. Decisions use only observations available at that time. Earlier frames retain their IDs. The videos replay person IDs and per-frame bag detections. [WILDTRACK camera calibration](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/)\n",
            file=f,
        )
        print(
            "| Recording | Tracker | Person IDF1, entry | Person IDF1, revised | Same ID in paired carrier views, entry / revised | Conflicting cross-camera IDs, entry / revised |\n|---|---|---:|---:|---:|---:|",
            file=f,
        )
        for r in audit:
            a, b = r["entry"], r["multiframe"]
            title = TITLES[r["sequence"]]
            if video:
                title = f"[{title}]({r['dataset']}/{r['sequence']}/comparison.mp4)"
            denom = a["focus_paired"]
            focus = f"{a['focus_same_id']}/{denom} / {b['focus_same_id']}/{denom}" if denom else "No overlap"
            print(
                f"| {title} | {NAMES[r['candidate']]} | {a['IDF1']:.3f} | {b['IDF1']:.3f} | {focus} | {a['conflicting_cross_camera_ids']} / {b['conflicting_cross_camera_ids']} |",
                file=f,
            )
        print(
            "\nA conflicting cross-camera ID was assigned to different annotated people across cameras at any point in a recording. This counts each such ID once per recording and excludes missed people. IDF1 also covers gaps between camera views. The three lab clips feature one participant. [Per-recording counts and campus crossing IDs](identity-checks.json)",
            file=f,
        )
    for ds in sorted({r["dataset"] for r in audit}):
        for name in TRACKERS:
            group = [r for r in audit if r["dataset"] == ds and r["candidate"] == name]
            if group:
                for mode in ("entry", "multiframe"):
                    tp, fp, fn = [sum(r[mode][k] for r in group) for k in ("IDTP", "IDFP", "IDFN")]
                    denom = 2 * tp + fp + fn
                    print(
                        ds,
                        name,
                        mode,
                        round(2 * tp / denom, 3) if denom else 0.0,
                        "carrier",
                        sum(r[mode]["focus_same_id"] for r in group),
                        "wrong",
                        sum(r[mode]["simultaneous_wrong_pairs"] for r in group),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/real-carry"))
    p.add_argument("--output", type=Path, default=Path("runs/real-carry"))
    p.add_argument("--dest", type=Path, default=Path("runs/real-carry/reid-multiframe"))
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    review(args.data, args.output, args.dest, args.render)
