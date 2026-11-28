"""Prepare three real camera crossings from the WILDTRACK annotated image release."""

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker_benchmark.common import load, save

# Native release frame number = tick * 5. Consecutive annotated samples are 0.5 s apart.
CASES = (
    ("red-backpack", 451, 7, 4, 181, 193),
    ("black-gear-bag", 617, 7, 4, 334, 348),
    ("overlapping-backpack", 175, 1, 4, 230, 237),
)


def bbox(view):
    if view["xmin"] < 0:
        return None
    box = [max(0, view["xmin"]), max(0, view["ymin"]), min(1920, view["xmax"]), min(1080, view["ymax"])]
    return box if box[2] > box[0] and box[3] > box[1] else None


def calibrated_manifest(source, folder):
    manifest = load(folder / "manifest.json")
    # Published 480 x 1440 floor grid, 2.5 cm cells, origin (-3, -9) metres.
    manifest["ground_bounds_m"] = [-3.0, -9.0, 9.0, 27.0]
    names = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]
    for camera in manifest["cameras"]:
        name = names[int(camera["id"][1:]) - 1]
        intrinsic = source / "calibrations" / "intrinsic_zero" / f"intr_{name}.xml"
        extrinsic = source / "calibrations" / "extrinsic" / f"extr_{name}.xml"
        if not intrinsic.exists() or not extrinsic.exists():
            return
        K = np.fromstring(ET.parse(intrinsic).findtext("camera_matrix/data"), sep=" ").reshape(3, 3)
        ext = ET.parse(extrinsic)
        R, _ = cv2.Rodrigues(np.fromstring(ext.findtext("rvec"), sep=" "))
        translation_m = np.fromstring(ext.findtext("tvec"), sep=" ") / 100
        camera["homography"] = np.linalg.inv(K @ np.column_stack((R[:, :2], translation_m))).tolist()
        camera["projection_m"] = (K @ np.column_stack((R, translation_m))).tolist()
    save(folder / "manifest-calibrated.json", manifest)


def travel_prior(annotations, source, destination):
    """Estimate durations only on independent trajectories outside every review excerpt."""
    excluded = {case[1] for case in CASES}
    reserved = {t for *_, a, b in CASES for t in range(a, b + 1)}
    histories = defaultdict(list)
    for t, people in annotations.items():
        if t in reserved:
            continue
        for actor in people:
            if actor["personID"] not in excluded:
                views = {v["viewNum"] + 1: v for v in actor["views"]}
                status = int(bool(bbox(views[source]))) + 2 * int(bool(bbox(views[destination])))
                histories[actor["personID"]].append((t, status))
    samples = []
    for gid, records in histories.items():
        last, departure = None, None
        for now, status in sorted(records):
            if last is None or now != last + 1:
                departure = None
            if status == 1:
                departure = now
            elif status == 2 and departure is not None:
                if now - departure > 1:
                    samples.append(
                        {"id": gid, "last_source_s": departure / 2, "first_destination_s": now / 2}
                    )
                departure = None
            elif status == 3:
                departure = None
            last = now
    return samples


def prepare(source, output):
    annotations = {
        int(p.stem) // 5: load(p) for p in sorted((source / "annotations_positions").glob("*.json"))
    }
    if len(annotations) != 400:
        raise ValueError("Supply the 400 WILDTRACK annotation files for independent camera-route calibration")
    for name, identity, src, dst, start, end in CASES:
        folder = output / name
        truth = {"tracks": [], "exhaustive_classes": ["person"], "labeled_frames": []}
        edges = [{"kind": "overlap", "from": f"C{src}", "to": f"C{dst}"}]
        priors = {}
        if (src, dst) == (7, 4):
            for a, b in ((src, dst), (dst, src)):
                prior = travel_prior(annotations, a, b)
                if prior:
                    gaps = [p["first_destination_s"] - p["last_source_s"] for p in prior]
                    edges.append(
                        {
                            "kind": "blind",
                            "from": f"C{a}",
                            "to": f"C{b}",
                            "min": max(0.5, min(gaps) - 0.5),
                            "max": max(gaps) + 0.5,
                        }
                    )
                    priors[f"C{a}->C{b}"] = prior
        cams = []
        for c in (src, dst):
            camera = f"C{c}"
            frames = []
            for t in range(start, end + 1):
                f = t * 5
                image = source / "Image_subsets" / camera / f"{f:08}.png"
                if not image.is_file():
                    raise FileNotFoundError(image)
                frames.append(
                    {"frame": f, "t": t / 2, "path": Path(os.path.relpath(image, folder)).as_posix()}
                )
                truth["labeled_frames"].append({"camera": camera, "frame": f})
                for actor in annotations[t]:
                    view = next(v for v in actor["views"] if v["viewNum"] + 1 == c)
                    box = bbox(view)
                    if box:
                        truth["tracks"].append(
                            {
                                "camera": camera,
                                "frame": f,
                                "t": t / 2,
                                "bbox": box,
                                "id": str(actor["personID"]),
                                "cls": "person",
                            }
                        )
            save(folder / f"{camera}.json", frames)
            cams.append({"id": camera, "fps": 2, "images": f"{camera}.json"})
        save(
            folder / "manifest.json",
            {
                "dataset": "WILDTRACK",
                "sequence": name,
                "split": "pilot",
                "environment": "outdoor",
                "adapter": "prepared",
                "coverage": ["mot", "global"],
                "sample_fps": 2,
                "truth": "truth.json",
                "cameras": cams,
                "edges": edges,
            },
        )
        save(folder / "truth.json", truth)
        calibrated_manifest(source, folder)
        save(
            folder / "source.json",
            {
                "release": "https://www.epfl.ch/labs/cvlab/data/data-wildtrack/",
                "archive": "https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip",
                "focus_person": str(identity),
                "source_camera": f"C{src}",
                "destination_camera": f"C{dst}",
                "native_frames": [start * 5, end * 5],
                "source_interval_s": [start / 2, end / 2],
                "calibration_transitions": priors,
            },
        )
        print(name, edges, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Extracted Wildtrack_dataset directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.output.resolve())
