"""Summarize identity continuity on the six real carry demos, using their independent reference annotations."""

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker_benchmark.carry_review import NAMES, TITLES
from tracker_benchmark.common import iou, lines, load, save
from tracker_benchmark.evaluation import evaluation_data, frame_key, grouped

ROOT = Path(__file__).resolve().parents[1]


def paired(truth, matches, identity, cameras):
    frames = {r["frame"] for r in truth["tracks"] if r["id"] == identity}
    labeled = {(r["camera"], r["frame"]) for r in truth["tracks"] if r["id"] == identity}
    pairs = [
        [matches.get((c, f, identity)) for c in cameras]
        for f in sorted(frames)
        if all((c, f) in labeled for c in cameras)
    ]
    return {
        "eligible": len(pairs),
        "matched_in_both": sum(all(pair) for pair in pairs),
        "same_id": sum(a is not None and a == b for a, b in pairs),
    }


def analyze(data, output, rec, manual):
    seq = rec["sequence"]
    source = load(data / seq / "source.json")
    truth = load(data / seq / "truth.json")
    trackrows = list(lines(output / rec["artifacts"] / "tracks.jsonl"))
    keys = sorted({frame_key(r) for r in truth["labeled_frames"]})
    valid = set(keys)
    tracked = [r for r in trackrows if frame_key(r) in valid and r["cls"] in truth["exhaustive_classes"]]
    _, _, obs = evaluation_data(truth["tracks"], tracked, keys, "global_id")
    result = {
        "title": TITLES[seq],
        "candidate": rec["candidate"],
        "dataset": rec["dataset"],
        "sequence": seq,
        "person_global_IDF1": rec["metrics"]["global"]["IDF1"],
        "artifacts": rec["artifacts"],
    }
    if rec["dataset"] == "BEHAVE":
        result["person"] = paired(truth, obs, "actor", ["k1", "k2"])
        result["object"] = paired(truth, obs, "prop", ["k1", "k2"])
        return result
    actor = source["focus_person"]
    by_frame = grouped(trackrows, frame_key)
    audit_keys = {frame_key(s) for s in manual["samples"] if s["sequence"] == seq}
    cache_path = output / "cache" / (rec["provenance"]["cache"] + ".jsonl")
    detections = {frame_key(f): f["detections"] for f in lines(cache_path) if frame_key(f) in audit_keys}
    samples = []
    for g in manual["samples"]:
        if g["sequence"] != seq:
            continue
        key = frame_key(g)
        bag = [
            (iou(r["bbox"], g["xyxy"]), r)
            for r in by_frame[key]
            if r["cls"] in manual["accepted_bag_classes"]
        ]
        score, row = max(bag, key=lambda a: a[0], default=(0, None))
        detector_iou, det = max(
            (
                (iou(d["bbox"], g["xyxy"]), d)
                for d in detections[key]
                if d["cls"] in manual["accepted_bag_classes"]
            ),
            key=lambda pair: pair[0],
            default=(0.0, None),
        )
        samples.append(
            {
                "camera": key[0],
                "frame": key[1],
                "matched_person_id": obs.get((*key, actor)),
                "bag_iou": score,
                "detector_bag_iou": detector_iou,
                "detector_bag_score": det["score"] if detector_iou >= 0.5 else None,
                "matched_bag_id": row["global_id"] if score >= 0.5 else None,
                "bag_class": row["cls"] if score >= 0.5 else None,
            }
        )
    a, b = source["source_camera"], source["destination_camera"]
    sightings = {
        c: sorted(r["t"] for r in truth["tracks"] if r["id"] == actor and r["camera"] == c) for c in (a, b)
    }
    result.update(
        {
            "focus_person": actor,
            "source": a,
            "destination": b,
            "last_source_s": max(sightings[a]),
            "first_destination_s": min(sightings[b]),
            "shared_observation_times_s": sorted(set(sightings[a]) & set(sightings[b])),
            "samples": samples,
        }
    )
    if len(samples) != 4 or {key: sum(s["camera"] == key for s in samples) for key in (a, b)} != {a: 2, b: 2}:
        raise ValueError(f"Expected four independent review samples in {seq}")
    for role in ("person", "bag"):
        ids = [s[f"matched_{role}_id"] for s in samples]
        result[role] = {
            "matched": sum(k is not None for k in ids),
            "same_id_all_four": None not in ids and len(set(ids)) == 1,
        }
    return result


def render_overview(data, output, manual):
    width, height = 1280, 448
    movie = output / "carry-examples.mp4"
    pending = movie.with_suffix(".pending.mp4")
    order = [
        "red-backpack",
        "black-gear-bag",
        "overlapping-backpack",
        "Date01_Sub01_backpack_hand",
        "Date01_Sub01_backpack_back",
        "Date01_Sub01_suitcase_lift",
    ]
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        "10",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(pending),
    ]
    chapters = []
    count = 0
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        try:
            for seq in order:
                folder = data / seq
                manifest = load(folder / "manifest.json")
                source = load(folder / "source.json")
                gt = grouped(load(folder / "truth.json")["tracks"], frame_key)
                bags = {frame_key(r): r["xyxy"] for r in manual["samples"] if r["sequence"] == seq}
                actor = source.get("focus_person")
                cams = manifest["cameras"]
                frames = [load(folder / c["images"]) for c in cams]
                chapters.append({"sequence": seq, "video_start_s": count / 10})
                for left, right in zip(*frames, strict=True):
                    if left["t"] != right["t"]:
                        raise ValueError("Mismatched release clocks")
                    screen = np.full((height, width, 3), 24, np.uint8)
                    cv2.putText(screen, TITLES[seq], (12, 30), 0, 0.85, (245, 245, 245), 2, cv2.LINE_AA)
                    cv2.putText(
                        screen,
                        f"{manifest['dataset']}   {left['t']:.1f} s",
                        (975, 28),
                        0,
                        0.60,
                        (220, 220, 220),
                        1,
                        cv2.LINE_AA,
                    )
                    for j, (c, f) in enumerate(zip(cams, (left, right))):
                        im = cv2.imread(str(folder / f["path"]))
                        if im is None:
                            raise FileNotFoundError(f["path"])
                        scale = min(640 / im.shape[1], 360 / im.shape[0])
                        x, y = j * 640 + (640 - round(im.shape[1] * scale)) // 2, 44
                        panel = cv2.resize(
                            im,
                            (round(im.shape[1] * scale), round(im.shape[0] * scale)),
                            interpolation=cv2.INTER_AREA,
                        )
                        key = (c["id"], f["frame"])
                        person = next((r["bbox"] for r in gt[key] if r["id"] == actor), None)
                        for box, color in [(person, (0, 213, 255)), (bags.get(key), (90, 235, 75))]:
                            if box:
                                x0, y0, x1, y1 = np.rint(np.asarray(box) * scale).astype(int)
                                cv2.rectangle(panel, (x0, y0), (x1, y1), color, 3, cv2.LINE_AA)
                        h, w = panel.shape[:2]
                        screen[y : y + h, x : x + w] = panel
                        caption = c["id"]
                        if actor:
                            caption += "  |  carrier in view" if person else "  |  carrier outside this view"
                        cv2.putText(
                            screen, caption, (j * 640 + 12, 434), 0, 0.60, (230, 230, 230), 1, cv2.LINE_AA
                        )
                    repeat = round(10 / cams[0]["fps"])
                    for _ in range(repeat):
                        encoder.stdin.write(screen.tobytes())
                    count += repeat
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Could not encode carry overview")
    pending.replace(movie)
    save(output / "overview-chapters.json", chapters)


def markdown(output, rows):
    out = [
        "# Real multi-camera carry examples",
        "",
        *(
            [
                "[Revised person Re-ID comparisons](reid-multiframe/tracker-review.mp4) · [Same-frame identity comparison](reid-multiframe/before-after.png)",
                "",
            ]
            if (output / "reid-multiframe/before-after.png").is_file()
            else []
        ),
        "[Watch the 1080p tracker predictions](tracker-review.mp4) · [Visible bag links and camera IDs](visual-review.md)",
        "",
        "[Watch all six recordings](carry-examples.mp4) · [Full tracker comparison](comparison.md) · [Per-sample decisions](carry-checks.json)",
        "",
        "The overview uses raw camera views. On the campus clips, the yellow box identifies the person from the published annotations. The green box marks a bag on four manually reviewed frames. The individual comparison videos show tracker predictions.",
        "",
        "## Crossings on campus",
        "",
        "All three runs use the same detections at the released 2 FPS. Each example has two reviewed frames in the source camera and two in the destination. A match needs box IoU of at least 0.50. The bag check accepts backpack, handbag or suitcase predictions. The ID columns require a match on all four frames with one consistent predicted ID.",
        "",
        "| Recording | Tracker | Person matches | One person ID | Bag matches | One bag ID |",
        "|---|---|---:|---|---:|---|",
    ]
    for r in rows:
        if r["dataset"] != "WILDTRACK":
            continue
        title, seq, c = r["title"], r["sequence"], r["candidate"]
        out.append(
            f"| [{title}](WILDTRACK/{seq}/comparison.mp4) | {NAMES[c]} | {r['person']['matched']}/4 | {'Yes' if r['person']['same_id_all_four'] else 'No'} | {r['bag']['matched']}/4 | {'Yes' if r['bag']['same_id_all_four'] else 'No'} |"
        )
    spots = [
        s for r in rows if r["dataset"] == "WILDTRACK" and r["candidate"] == "botsort" for s in r["samples"]
    ]
    out.extend(
        [
            "",
            f"The shared detector matched a marked bag on {sum(s['detector_bag_iou'] >= 0.5 for s in spots)}/{len(spots)} reviewed frames before tracking. Per-frame IoU, confidence and tracker IDs are in carry-checks.json.",
            "",
            "The red backpack and tall black bag leave C7 before entering C4. C7 and C4 also overlap elsewhere. The forward travel window was estimated from other people outside all three excerpts. The third crossing uses the overlapping C1 and C4 views. [WILDTRACK, Chavdarova et al., CVPR 2018](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/)",
            "",
        ]
    )
    for r in rows:
        if r["dataset"] != "WILDTRACK" or r["candidate"] != "botsort":
            continue
        last, first = r["last_source_s"], r["first_destination_s"]
        overlap = r["shared_observation_times_s"]
        detail = (
            f"both cameras see the carrier at {', '.join(f'{t:g}' for t in overlap)} s"
            if overlap
            else f"the endpoint timestamps are {first - last:g} s apart"
        )
        out.append(
            f"- **{r['title']}**. Last {r['source']} observation at {last:g} s, first {r['destination']} observation at {first:g} s. In this crossing {detail}."
        )
    out.extend(
        [
            "",
            "## Backpack and suitcase in the lab",
            "",
            "These are three separate BEHAVE recordings of the same participant. Each take uses K1 and K2 at 10 FPS. The counts use only paired release times with a nonempty reference mask for the entity in both views. The numerator requires a matching class, box IoU of at least 0.50 in both cameras, and the same predicted global ID.",
            "",
            "| Recording | Tracker | Same person ID | Object matched in both views | Same object ID |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for r in rows:
        if r["dataset"] != "BEHAVE":
            continue
        p, o = r["person"], r["object"]
        out.append(
            f"| [{r['title']}](BEHAVE/{r['sequence']}/comparison.mp4) | {NAMES[r['candidate']]} | {p['same_id']}/{p['eligible']} | {o['matched_in_both']}/{o['eligible']} | {o['same_id']}/{o['eligible']} |"
        )
    out.extend(
        [
            "",
            "BEHAVE provides person masks and rendered object masks. The latter can include occluded object regions. Each scored RGB frame was checked against the corresponding released reference image. [BEHAVE, Bhatnagar et al., CVPR 2022](https://virtualhumans.mpi-inf.mpg.de/behave/)",
            "",
            "These clips were selected for visible carrying and changes of viewpoint. WILDTRACK supplies the official person annotations. Its 12 bag boxes are single-reviewer project annotations. Complete pickup-to-placement custody accuracy requires independent event labels and remains unscored here.",
        ]
    )
    (output / "examples.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/real-carry"))
    p.add_argument("--output", type=Path, default=Path("runs/real-carry"))
    args = p.parse_args()
    manual = load(ROOT / "configs/datasets/wildtrack_carry_spotchecks.json")
    rows = [
        analyze(args.data, args.output, r, manual)
        for r in load(args.output / "results.json")["runs"]
        if r["variant"] == "full" and r["sequence"] in TITLES
    ]
    save(args.output / "carry-checks.json", rows)
    render_overview(args.data, args.output, manual)
    markdown(args.output, rows)
