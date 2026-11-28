"""Import native annotations into camera manifests. Annotation data is evaluation-only."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .common import Json, load, safe_name, save


def image_list(folder: Path, camera: Json, rows: list[Json]) -> None:
    if not rows:
        raise ValueError(f"No images found for {camera['id']}")
    camera["images"] = camera["id"] + ".images.json"
    save(folder / camera["images"], sorted(rows, key=lambda r: r["frame"]))


def mmptrack(spec: Json, source: Path, folder: Path, truth: Json) -> list[str]:
    truth["exhaustive_classes"] = ["person"]
    truth["labeled_frames"] = []
    for cam in spec["cameras"]:
        rows = []
        for file in sorted(
            (source / cam.pop("folder", ".")).glob("rgb_*_" + str(cam.pop("native_id", cam["id"])) + ".jpg")
        ):
            f = int(file.stem.split("_")[-2])
            rows.append({"frame": f, "t": f / cam["fps"], "path": str(file.resolve())})
            ann = (
                (source / cam.get("label_folder", "") / file.with_suffix(".json").name)
                if "label_folder" in cam
                else file.with_suffix(".json")
            )
            if ann.is_file():
                truth["labeled_frames"].append({"camera": cam["id"], "frame": f})
                for identity, b in load(ann).items():
                    if len(b) == 4 and b[2] > b[0] and b[3] > b[1]:
                        truth["tracks"].append(
                            {
                                "camera": cam["id"],
                                "frame": f,
                                "t": f / cam["fps"] + cam.get("offset", 0),
                                "id": str(identity),
                                "cls": "person",
                                "bbox": b,
                            }
                        )
        image_list(folder, cam, rows)
    if not truth["labeled_frames"]:
        raise ValueError("Selected MMPTrack sequence has no labeled frames")
    return ["mot", "global", "retrieval"]


def intervals(localization: Json) -> list[tuple[int, int]]:
    points = sorted((int(k), int(v)) for k, v in localization.items())
    result = []
    start = None
    for f, active in points:
        if active and start is None:
            start = f
        if not active and start is not None:
            result.append((start, f))
            start = None
    if start is not None:
        raise ValueError("ActEV interval needs an exclusive end frame")
    return result


def meva(spec: Json, source: Path, folder: Path, truth: Json) -> list[str]:
    labels = {"person_picks_up_object": "PICKED_UP", "person_puts_down_object": "PLACED"}
    truth["events"], truth["event_windows"] = [], []
    for cam in spec["cameras"]:
        key = cam.get("file_id", Path(cam["media"]).name)
        offset = cam.get("offset", 0)
        reference = load(source / (cam.get("annotations") or spec["annotations"]))
        file_index = load(source / (cam.get("file_index") or spec["file_index"]))[key]
        annotation_rate = file_index.get("framerate", cam["fps"])

        def seconds(f: int) -> float:
            return (f - cam.get("annotation_first_frame", 0)) / annotation_rate + cam.get(
                "annotation_offset", offset
            )

        for a, b in intervals(file_index["selected"]):
            start = max(seconds(a), cam.get("start_frame", 0) / cam["fps"] + offset)
            end = min(seconds(b), cam.get("end_frame", float("inf")) / cam["fps"] + offset) - 1e-8
            if start <= end:
                truth["event_windows"].append({"camera": cam["id"], "start": start, "end": end})
        for event in reference["activities"]:
            if event["activity"] in labels and key in event["localization"]:
                for a, b in intervals(event["localization"][key]):
                    for w in truth["event_windows"]:
                        if w["camera"] != cam["id"]:
                            continue
                        start, end = max(seconds(a), w["start"]), min(seconds(b) - 1e-8, w["end"])
                        if start <= end:
                            truth["events"].append(
                                {
                                    "type": labels[event["activity"]],
                                    "camera": cam["id"],
                                    "start": start,
                                    "end": end,
                                    "interval": True,
                                }
                            )
    return ["events"]


def tao(spec: Json, source: Path, folder: Path, truth: Json) -> list[str]:
    raw = load(source / spec["annotations"])
    if len(spec["cameras"]) != 1:
        raise ValueError("Use one TAO video per sequence manifest")
    cam = spec["cameras"][0]
    vid = spec["video_id"]
    videos = [v for v in raw["videos"] if v["id"] == vid]
    if len(videos) != 1:
        raise ValueError(f"Unknown TAO video {vid}")
    frames = sorted((im for im in raw["images"] if im["video_id"] == vid), key=lambda im: im["frame_index"])
    image_ids = {im["id"] for im in frames}
    tracks = [t for t in raw["tracks"] if t["video_id"] == vid]
    anns = [a for a in raw["annotations"] if a["image_id"] in image_ids]
    save(
        folder / "tao-native.json",
        raw | {"videos": videos, "images": frames, "tracks": tracks, "annotations": anns},
    )
    cats = {
        str(c["id"]): spec["class_map"][c["name"]]
        for c in raw["categories"]
        if c["name"] in spec["class_map"]
    }
    if len(set(cats.values())) != len(cats):
        raise ValueError("TAO evaluation requires an unambiguous detector class to native category mapping")
    truth["tao"] = {
        "native": "tao-native.json",
        "classes": cats,
        "video_id": vid,
        "images": {str(im["frame_index"]): im["id"] for im in frames},
    }
    if "media" not in cam:
        # Released annotation-frame images form a sparse stream; its cadence is explicit.
        cam["fps"] = 1.0
        image_list(
            folder,
            cam,
            [
                {
                    "frame": im["frame_index"],
                    "t": float(i),
                    "path": str((source / spec.get("frames_dir", "frames") / im["file_name"]).resolve()),
                }
                for i, im in enumerate(frames)
            ],
        )
    return ["tao"]


def staged(spec: Json, source: Path, folder: Path, truth: Json) -> list[str]:
    def xy(node: ET.Element) -> np.ndarray:
        return np.array([float(node.attrib[k]) for k in ("xtl", "ytl", "xbr", "ybr")])

    truth.update(load(source / spec["annotations"]))
    truth.setdefault("tracks", [])
    for cam in spec["cameras"]:
        if not cam.get("cvat"):
            continue
        root = ET.parse(source / cam["cvat"]).getroot()
        last_frame = int(root.findtext(".//task/stop_frame", "0"))
        for track in root.findall("track"):
            keys = sorted(track.findall("box"), key=lambda b: int(b.attrib["frame"]))
            ids = {a.text for a in track.findall(".//attribute[@name='global_id']") if a.text}
            if len(ids) != 1:
                raise ValueError(f"CVAT track {track.attrib['id']} needs one shared global_id attribute")
            for i, b in enumerate(keys):
                if b.get("outside", "0") == "1":
                    continue
                start = int(b.attrib["frame"])
                end = int(keys[i + 1].attrib["frame"]) if i + 1 < len(keys) else max(last_frame, start) + 1
                delta = xy(keys[i + 1]) - xy(b) if i + 1 < len(keys) else np.zeros(4)
                for f in range(start, end):
                    truth["tracks"].append(
                        {
                            "camera": cam["id"],
                            "frame": f,
                            "t": f / cam["fps"] + cam.get("offset", 0),
                            "bbox": (xy(b) + delta * (f - start) / (end - start)).tolist(),
                            "id": next(iter(ids)),
                            "cls": track.attrib["label"],
                        }
                    )
    return spec["coverage"]


def prepare(spec_path: Path, folder: Path) -> Path:
    spec = load(spec_path)
    source = (spec_path.parent / spec.get("root", ".")).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    for c in spec["cameras"]:
        safe_name(c["id"])
        if "calibration" in c:
            calibration = load(source / c["calibration"])
            k = np.asarray(calibration["K"], float).reshape(3, 3)
            rotation = np.asarray(calibration["world_to_camera_R"], float).reshape(3, 3)
            translation = np.asarray(calibration["world_to_camera_t_m"], float).reshape(3)
            # Ground plane z=0 in a common metric world coordinate system.
            c["homography"] = np.linalg.inv(k @ np.column_stack((rotation[:, :2], translation))).tolist()
    truth: Json = {"tracks": []}
    adapters = {"staged": staged, "mmptrack": mmptrack, "tao": tao, "meva": meva}
    spec["coverage"] = adapters[spec["adapter"]](spec, source, folder, truth)
    for c in spec["cameras"]:
        if "media" in c:
            c["media"] = str((source / c["media"]).resolve())
    save(folder / "truth.json", truth)
    keep = ("dataset", "sequence", "split", "environment", "adapter", "cameras", "edges", "coverage")
    save(
        folder / "manifest.json",
        {k: spec[k] for k in keep}
        | {k: spec[k] for k in ("sample_fps", "indistinguishable_classes") if k in spec}
        | {"truth": "truth.json"},
    )
    return folder / "manifest.json"
