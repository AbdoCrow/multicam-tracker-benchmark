from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from trackeval.datasets import TAO
from trackeval.metrics import TrackMAP

from .common import Json, load, save


def native_tao(root: Path, target: Path, truth: Json, rows: list[Json], sampled: set[int]) -> Json:
    spec = truth["tao"]
    raw = load(root / spec["native"])
    images = {int(k): v for k, v in spec["images"].items()}
    if not set(images) <= sampled:
        raise ValueError(
            "Sampling skipped native TAO annotation frames. Use the released 1 FPS image stream or the full source rate."
        )
    cat = {v: int(k) for k, v in spec["classes"].items()}
    present = {a["category_id"] for a in raw["annotations"]}
    wanted = [c["name"] for c in raw["categories"] if c["id"] in set(cat.values()) & present]
    output = []
    ids = {}
    for r in rows:
        if r["frame"] not in images or r["cls"] not in cat:
            continue
        b = r["bbox"]
        output.append(
            {
                "image_id": images[r["frame"]],
                "video_id": spec["video_id"],
                "category_id": cat[r["cls"]],
                "track_id": ids.setdefault(r["local"], len(ids) + 1),
                "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                "score": r["score"],
            }
        )
    save(target / "gt" / "native.json", raw)
    save(target / "tracker" / "candidate" / "data" / "results.json", output)
    save(target / "classes.json", list(cat.values()))
    return score(target, wanted, len(images))


def score(target: Path, wanted: list[str], count: int) -> Json:
    if not wanted:
        return {"value": None, "reason": "No mapped positive TAO categories"}
    ds = TAO(
        {
            "GT_FOLDER": str(target / "gt"),
            "TRACKERS_FOLDER": str(target / "tracker"),
            "TRACKERS_TO_EVAL": ["candidate"],
            "CLASSES_TO_EVAL": wanted,
            "PRINT_CONFIG": False,
        }
    )
    metric = TrackMAP(
        {
            "IOU_THRESHOLDS": np.array([0.5]),
            "PRINT_CONFIG": False,
            "USE_AREA_RANGES": False,
            "USE_TIME_RANGES": False,
        }
    )
    partial = {cls: {} for cls in ds.class_list}
    for seq in ds.seq_list:
        data = ds.get_raw_seq_data("candidate", seq)
        for cls in ds.class_list:
            partial[cls][seq] = metric.eval_sequence(ds.get_preprocessed_seq_data(data, cls))
    ap = {cls: float(metric.combine_sequences(seqs)["AP_all"][0]) for cls, seqs in partial.items()}
    return {
        "protocol": "TAO federated track AP@0.50, selected videos/classes",
        "AP50": float(np.mean(list(ap.values()))),
        "per_class": ap,
        "annotated_frames": count,
        "positive_classes": len(ap),
    }


def aggregate_tao(root: Path, records: list[Json]) -> Json:
    if len(records) == 1:
        return records[0]["metrics"]["tao"]
    merged = {k: [] for k in ("videos", "images", "annotations", "tracks")}
    categories, cat_ids, files = {}, set(), []
    for r in records:
        path = root / r["artifacts"] / "tao"
        gt = load(path / "gt" / "native.json")
        for k in merged:
            merged[k].extend(gt[k])
        categories.update({c["id"]: c for c in gt["categories"]})
        cat_ids.update(load(path / "classes.json"))
        files.extend(load(path / "tracker" / "candidate" / "data" / "results.json"))
    present = {a["category_id"] for a in merged["annotations"]}
    wanted = [categories[k]["name"] for k in sorted(cat_ids & present)]
    merged["categories"] = list(categories.values())
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        save(folder / "gt" / "native.json", merged)
        save(folder / "tracker" / "candidate" / "data" / "results.json", files)
        return score(folder, wanted, len(merged["images"]))
