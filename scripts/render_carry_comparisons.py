"""Render the six prepared carry examples directly from images and existing predictions."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_carry_examples import ROOT

from tracker_benchmark.carry_review import NAMES, TITLES, TRACKERS, render_sequence
from tracker_benchmark.common import atomic, load, save
from tracker_benchmark.evaluation import grouped

ORDER = [
    "red-backpack",
    "black-gear-bag",
    "overlapping-backpack",
    "Date01_Sub01_backpack_hand",
    "Date01_Sub01_backpack_back",
    "Date01_Sub01_suitcase_lift",
]


def reel(output, files):
    with NamedTemporaryFile(dir=output, suffix=".txt", delete=False) as temp:
        listing = Path(temp.name)
    with NamedTemporaryFile(dir=output, suffix=".mp4", delete=False) as temp:
        dest = Path(temp.name)
    try:
        listing.write_text(
            "".join("file '" + str(p.resolve().as_posix()).replace("'", "'\\''") + "'\n" for p in files),
            encoding="utf-8",
        )
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            check=True,
        )
        dest.replace(output / "tracker-review.mp4")
    finally:
        listing.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)


def review(data, output):
    cv2.setNumThreads(1)
    manual = load(ROOT / "configs/datasets/wildtrack_carry_spotchecks.json")
    records = load(output / "results.json")["runs"]
    checks = []
    clips = []
    chapters = []
    frames = 0
    for seq in ORDER:
        recs = [r for r in records if r["sequence"] == seq and r["variant"] == "full"]
        if not recs:
            continue
        if len({r["candidate"] for r in recs}) != len(recs):
            raise ValueError(f"Select one configuration per tracker for {seq}")
        recs.sort(key=lambda r: TRACKERS.index(r["candidate"]))
        p, rows, count = render_sequence(data / seq, output, recs, manual)
        clips.append(p)
        checks.extend(rows)
        chapters.append(
            {
                "sequence": seq,
                "start": frames / 10,
                "seconds": count / 10,
                "video": p.relative_to(output).as_posix(),
            }
        )
        frames += count
    if not clips:
        raise ValueError("No full real-carry runs in results.json")
    reel(output, clips)
    save(output / "visibility-review.json", {"chapters": chapters, "samples": checks})
    with atomic(output / "visual-review.md") as f:
        print("# Real carry tracker review\n\n[Watch the tracker comparisons](tracker-review.mp4)\n", file=f)
        for c in chapters:
            print(f"- {c['start']:.1f} s, [{TITLES[c['sequence']]}]({c['video']})", file=f)
        print(
            "\nThe candidates use the same frozen detections. The reference person frames the crop. On BEHAVE the crop follows the actor between annotated times. The outlines show observations on the displayed frame. A previous camera ID is explicitly marked last.\n",
            file=f,
        )
        print(
            "| Dataset | Tracker | Checked | Bag detected | Bag tracked | Both boxes linked | Observed co-motion | Tracker assigned carrier |\n|---|---|---:|---:|---:|---:|---:|---:|",
            file=f,
        )
        for (ds, name), rows in grouped(checks, lambda r: (r["dataset"], r["candidate"])).items():
            counts = [
                sum(r[k] for r in rows)
                for k in ("raw_bag", "tracked_bag", "linked_pair", "moves_with", "tracker_carrier")
            ]
            print(f"| {ds} | {NAMES[name]} | {len(rows)} | " + " | ".join(map(str, counts)) + " |", file=f)
        print(
            "\nEach checked camera-frame has a reference person and bag. A linked pair needs IoU of at least 0.50 for both boxes. A gold line indicates an unambiguous spatial association among current detections. Co-motion requires repeated observations and displacement. The tracker carrier column uses the original custody output. Campus bag checks use hand-marked positives. Precision and full custody accuracy require additional labels. The BEHAVE mask-derived reference can include occluded bag regions. [Frame decisions](visibility-review.json) · [Benchmark results](comparison.md)",
            file=f,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/real-carry"))
    parser.add_argument("--output", type=Path, default=Path("runs/real-carry"))
    args = parser.parse_args()
    review(args.data, args.output)
