"""Replay only local bag tracking on the saved detections and score a second confidence setting."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_carry_detector import ROOT, samples

from tracker_benchmark.common import iou, lines, load, save
from tracker_benchmark.visible_bags import BAGS


def score(rows, box):
    overlaps = [iou(r["bbox"], box) for r in rows if r["cls"] in BAGS]
    hit = max(overlaps, default=0) >= 0.5
    return {"matched": hit, "additional_boxes": len(overlaps) - int(hit)}


def replay(data, output, threshold):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch

    from tracker_benchmark.trackers import ClassAwareTracker

    torch.set_num_threads(1)
    manual = load(ROOT / "configs/datasets/wildtrack_carry_spotchecks.json")
    marks = {(r["sequence"], r["camera"], r["frame"]): r["bag"] for r in samples(data, manual)}
    results = load(output / "results.json")["runs"]
    checked = []
    for rec in results:
        seq, name = rec["sequence"], rec["candidate"]
        if rec["variant"] != "full" or not any(k[0] == seq for k in marks):
            continue
        m = load(data / seq / "manifest.json")
        settings = rec["provenance"]["config"]["settings"] | {"bag_track_confidence": threshold}
        rates = rec["provenance"]["effective_fps"]
        tracker = ClassAwareTracker(name, sorted(BAGS), rates, settings, seq)
        baseline = lines((output / rec["artifacts"]).parent / "local.jsonl")
        cache = lines(output / "cache" / (rec["provenance"]["cache"] + ".jsonl"))
        for old, frame in zip(baseline, cache, strict=True):
            key = (seq, frame["camera"], frame["frame"])
            if key[1:] != (old["camera"], old["frame"]):
                raise ValueError(f"Local outputs do not align with detections at {key}")
            rows = tracker.update(frame)
            if key in marks:
                checked.append(
                    {
                        "dataset": m["dataset"],
                        "sequence": seq,
                        "camera": key[1],
                        "frame": key[2],
                        "candidate": name,
                        "default": score(old["tracks"], marks[key]),
                        "trial": score(rows, marks[key]),
                    }
                )
    if not checked:
        raise ValueError("No real-carry samples found")
    save(output / "bag-threshold-check.json", {"bag_track_confidence": threshold, "samples": checked})
    for ds, name in sorted({(r["dataset"], r["candidate"]) for r in checked}):
        group = [r for r in checked if r["dataset"] == ds and r["candidate"] == name]
        counts = [
            sum(r[mode][metric] for r in group)
            for mode in ("default", "trial")
            for metric in ("matched", "additional_boxes")
        ]
        print(ds, name, len(group), counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bag-track-confidence", type=float, default=0.25)
    p.add_argument("--data", type=Path, default=Path("data/real-carry"))
    p.add_argument("--output", type=Path, default=Path("runs/real-carry"))
    args = p.parse_args()
    replay(args.data, args.output, args.bag_track_confidence)
