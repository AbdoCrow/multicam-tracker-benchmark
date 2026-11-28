"""Prepare three real BEHAVE carry excerpts from original RGB recordings, clocks and masks."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker_benchmark.common import load, save, sha

TAKES = {
    "Date01_Sub01_backpack_back": (15, 30, "backpack"),
    "Date01_Sub01_backpack_hand": (4, 20, "backpack"),
    "Date01_Sub01_suitcase_lift": (12, 26, "suitcase"),
}
CAMERAS = (1, 2)
RATE = 10


def thumbnail(image):
    return cv2.resize(image, (384, 288), interpolation=cv2.INTER_AREA)


def mask_box(file, shape):
    mask = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != shape:
        raise ValueError(f"Invalid release mask {file}")
    x, y, w, h = cv2.boundingRect((mask > 127).astype(np.uint8))
    return [x, y, x + w, y + h] if w and h else None


def prepare(src, out, take, start, stop, item):
    folder = out / take
    truth = {"tracks": [], "labeled_frames": [], "exhaustive_classes": ["person", item]}
    cameras, audit = [], {}
    for sensor in CAMERAS:
        camera = f"k{sensor}"
        movie = src / f"{take}.{sensor}.color.mp4"
        clock = src / f"{take}.{sensor}.time.json"
        times = np.asarray(load(clock)["color"]) / 1e6
        if not np.all(np.diff(times) > 0):
            raise ValueError(f"Non-monotonic camera timestamps in {clock}")
        ticks = np.arange((stop - start) * RATE + 1)
        targets = start + ticks / RATE
        native = np.array([np.abs(times - t).argmin() for t in targets])
        if np.any(np.diff(native) <= 0) or np.max(np.abs(times[native] - targets)) > 0.035:
            raise ValueError(f"Missing synchronized capture for {take}/{camera}")
        cap = cv2.VideoCapture(str(movie))
        if round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(times):
            raise ValueError(f"Raw RGB and device timestamps disagree for {movie}")
        (folder / camera).mkdir(parents=True, exist_ok=True)
        images, provenance = [], []
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(native[0]))
        try:
            i = 0
            for frame in range(native[0], native[-1] + 1):
                if not cap.grab():
                    raise ValueError(f"Unusable source frame {movie}/{frame}")
                if frame != native[i]:
                    continue
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode {movie}/{frame}")
                t = float(targets[i])
                row = {"frame": i, "t": t, "native_frame": frame, "capture_s": times[frame]}
                if i % RATE == 0:
                    reference = src / take / f"t{t:08.3f}"
                    jpg = reference / f"{camera}.color.jpg"
                    if jpg.exists():
                        released = cv2.imread(str(jpg))
                        if released is None or released.shape != image.shape:
                            raise ValueError(f"Frame dimensions differ from {jpg}")
                        error = float(cv2.absdiff(thumbnail(released), thumbnail(image)).mean())
                        row["release_image_mean_abs_error_8bit"] = error
                        if error > 3:
                            raise ValueError(f"Release/reference mismatch {jpg}: {error:.2f}")
                        truth["labeled_frames"].append({"camera": camera, "frame": i})
                        for cls, suffix, identity in (
                            ("person", "person_mask", "actor"),
                            (item, "obj_rend_mask", "prop"),
                        ):
                            box = mask_box(reference / f"{camera}.{suffix}.jpg", image.shape[:2])
                            if box:
                                truth["tracks"].append(
                                    {
                                        "camera": camera,
                                        "frame": i,
                                        "t": t,
                                        "id": identity,
                                        "cls": cls,
                                        "bbox": box,
                                    }
                                )
                path = Path(camera) / f"{i:04d}.jpg"
                if not cv2.imwrite(str(folder / path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                    raise OSError(f"Cannot write {path}")
                images.append({"frame": i, "t": t, "path": path.as_posix()})
                provenance.append(row)
                i += 1
        finally:
            cap.release()
        save(folder / f"{camera}.json", images)
        cameras.append({"id": camera, "fps": RATE, "images": f"{camera}.json"})
        audit[camera] = {"rgb_sha256": sha(movie), "clock_sha256": sha(clock), "samples": provenance}
    annotated = {
        c["id"]: {r["frame"] for r in truth["labeled_frames"] if r["camera"] == c["id"]} for c in cameras
    }
    if len(set.intersection(*annotated.values())) < 2:
        raise ValueError("Paired reference annotations are missing")
    save(folder / "truth.json", truth)
    save(
        folder / "source.json",
        {
            "release": "https://virtualhumans.mpi-inf.mpg.de/behave/license.html",
            "source_split": "train",
            "sequence": take,
            "source_interval_s": [start, stop],
            "camera_clocks": audit,
            "object_boxes": "Bounding rectangles of released rendered object masks. Person boxes use person masks.",
        },
    )
    save(
        folder / "manifest.json",
        {
            "dataset": "BEHAVE",
            "sequence": take,
            "split": "pilot",
            "environment": "indoor",
            "adapter": "prepared",
            "cameras": cameras,
            "edges": [{"kind": "overlap", "from": "k1", "to": "k2"}],
            "coverage": ["mot", "global"],
            "truth": "truth.json",
        },
    )
    print(
        f"{take}: {len(images)} samples per camera, {len(truth['labeled_frames'])} labeled camera-frames",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory with the released MP4s, timestamp JSONs and sequence annotation folders",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for take, params in TAKES.items():
        prepare(args.source, args.output, take, *params)
