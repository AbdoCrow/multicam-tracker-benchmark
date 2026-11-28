"""Compare two segmentation checkpoints on independently marked real bags using CPU inference."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker_benchmark.common import iou, load, save, sha

ROOT = Path(__file__).resolve().parents[1]


def samples(data, manual):
    campus = {(g["sequence"], g["camera"], g["frame"]): g["xyxy"] for g in manual["samples"]}
    for path in sorted(data.glob("*/manifest.json")):
        m = load(path)
        seq = m["sequence"]
        ds = m["dataset"]
        if ds not in {"WILDTRACK", "BEHAVE"}:
            continue
        truth = load(path.parent / "truth.json")["tracks"]
        target = load(path.parent / "source.json").get("focus_person", "actor")
        people = {(r["camera"], r["frame"]): r["bbox"] for r in truth if r["id"] == target}
        props = {(r["camera"], r["frame"]): r["bbox"] for r in truth if r["id"] == "prop"}
        for camera in m["cameras"]:
            c = camera["id"]
            for f in load(path.parent / camera["images"]):
                k = c, f["frame"]
                prop = campus.get((seq, *k)) if ds == "WILDTRACK" else props.get(k)
                if prop is not None and k in people:
                    yield {
                        "dataset": ds,
                        "sequence": seq,
                        "camera": c,
                        "frame": k[1],
                        "t": f["t"],
                        "image": path.parent / f["path"],
                        "bag": prop,
                        "person": people[k],
                    }


def compare(profile, data, out):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    import psutil

    process = psutil.Process()
    if sys.platform == "win32":
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        process.cpu_affinity(process.cpu_affinity()[-1:])
    import cv2
    import torch
    from ultralytics import YOLO

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = load(profile)
    path = (profile.parent / models["segmentation"]).resolve()
    model = YOLO(str(path))
    manual = load(ROOT / "configs/datasets/wildtrack_carry_spotchecks.json")
    bags = set(manual["accepted_bag_classes"])
    classes = load(ROOT / "configs/benchmark.yaml")["classes"]
    ids = [i for i, n in model.names.items() if n in classes]
    rows = []
    for sample in samples(data, manual):
        img = cv2.imread(str(sample["image"]))
        if img is None:
            raise FileNotFoundError(sample["image"])
        prediction = model.predict(
            img,
            device="cpu",
            imgsz=models["image_size"],
            classes=ids,
            conf=models["confidence_floor"],
            verbose=False,
        )[0]
        boxes = prediction.boxes.data.cpu().tolist()

        def match(accepted, reference):
            hits = [
                (iou(b[:4], reference), b[4], model.names[int(b[5])])
                for b in boxes
                if model.names[int(b[5])] in accepted
            ]
            overlap, score, name = max(hits, default=(0.0, 0.0, None), key=lambda h: h[0])
            return {
                "iou": overlap,
                "score": score if overlap >= 0.5 else None,
                "class": name if overlap >= 0.5 else None,
            }

        rows.append(
            {k: v for k, v in sample.items() if k not in {"image", "bag", "person"}}
            | {"bag": match(bags, sample["bag"]), "person": match({"person"}, sample["person"])}
        )
    result = {
        "checkpoint": path.name,
        "sha256": sha(path),
        "device": "cpu",
        "precision": "FP32",
        "input_size": models["image_size"],
        "confidence_floor": models["confidence_floor"],
        "box_iou_threshold": 0.5,
        "samples": rows,
    }
    save(out, result)
    for ds in sorted({r["dataset"] for r in rows}):
        group = [r for r in rows if r["dataset"] == ds]
        print(
            f"{ds}   {len(group)} frames   bag {sum(r['bag']['iou'] >= 0.5 for r in group)}   "
            f"person {sum(r['person']['iou'] >= 0.5 for r in group)}",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/real-carry"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    compare(args.models, args.data, args.output)
