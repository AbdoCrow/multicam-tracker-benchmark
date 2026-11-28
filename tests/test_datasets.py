import cv2
import numpy as np

from tracker_benchmark.common import load, save
from tracker_benchmark.datasets import prepare
from tracker_benchmark.media import timeline, validate
from tracker_benchmark.tao_eval import native_tao


def config(tmp_path, adapter, camera, **extra):
    spec = dict(
        dataset="data",
        sequence="s",
        split="dev",
        environment="indoor",
        adapter=adapter,
        cameras=[camera],
        edges=[],
        **extra,
    )
    path = tmp_path / "spec.json"
    save(path, spec)
    return prepare(path, tmp_path / "prepared")


def test_mmp_native_images_labels_and_offset(tmp_path):
    for f in (0, 1, 2):
        cv2.imwrite(str(tmp_path / f"rgb_{f}_01.jpg"), np.zeros((40, 40, 3), np.uint8))
        if f != 1:
            save(tmp_path / f"rgb_{f}_01.json", {"4": [2, 4, 15, 30]})
    mpath = config(tmp_path, "mmptrack", dict(id="A", native_id="01", fps=15, offset=2))
    m = validate(mpath)
    truth = load(mpath.parent / "truth.json")
    assert len(truth["labeled_frames"]) == 2
    assert truth["tracks"][0]["id"] == "4"
    times = [(t, i) for t, _, i, _ in timeline(mpath.parent, m, 10)]
    assert times == [(2, 0), (2 + 2 / 15, 2)]


def test_overlapping_mmp_cameras_share_identity_and_calibration(tmp_path):
    for suffix in ("01", "02"):
        cv2.imwrite(str(tmp_path / f"rgb_0_{suffix}.jpg"), np.zeros((40, 40, 3), np.uint8))
        save(tmp_path / f"rgb_0_{suffix}.json", {"42": [3, 5, 18, 30]})
    save(
        tmp_path / "calibration.json",
        {"K": np.eye(3).tolist(), "world_to_camera_R": np.eye(3).tolist(), "world_to_camera_t_m": [0, 0, 2]},
    )
    cameras = [
        {"id": c, "fps": 15, "native_id": n, "calibration": "calibration.json"}
        for c, n in (("left", "01"), ("right", "02"))
    ]
    spec = {
        "dataset": "MMPTrack",
        "sequence": "pair",
        "split": "dev",
        "environment": "indoor",
        "adapter": "mmptrack",
        "cameras": cameras,
        "sample_fps": 5,
        "edges": [{"from": "left", "to": "right", "kind": "overlap"}],
    }
    save(tmp_path / "spec.json", spec)
    manifest = prepare(tmp_path / "spec.json", tmp_path / "prepared")
    m = validate(manifest)
    assert m["sample_fps"] == 5
    assert np.allclose(m["cameras"][1]["homography"], np.diag([1, 1, 0.5]))
    assert [(t, cam) for t, cam, _, _ in timeline(manifest.parent, m, m["sample_fps"])] == [
        (0, "left"),
        (0, "right"),
    ]
    assert [(r["camera"], r["id"]) for r in load(manifest.parent / "truth.json")["tracks"]] == [
        ("left", "42"),
        ("right", "42"),
    ]


def test_tao_native_perfect_and_empty_predictions(tmp_path):
    cv2.imwrite(str(tmp_path / "1.jpg"), np.zeros((40, 40, 3), np.uint8))
    raw = dict(
        videos=[{"id": 1, "name": "seq", "neg_category_ids": [], "not_exhaustive_category_ids": []}],
        images=[{"id": 1, "video_id": 1, "frame_index": 5, "file_name": "1.jpg"}],
        tracks=[{"id": 2, "category_id": 8, "video_id": 1}],
        categories=[{"id": 8, "name": "laptop"}],
        annotations=[
            {"id": 2, "video_id": 1, "image_id": 1, "track_id": 2, "category_id": 8, "bbox": [1, 2, 10, 12]}
        ],
    )
    save(tmp_path / "native.json", raw)
    mpath = config(
        tmp_path,
        "tao",
        dict(id="A", fps=1),
        video_id=1,
        annotations="native.json",
        frames_dir=".",
        class_map={"laptop": "laptop"},
    )
    truth = load(mpath.parent / "truth.json")
    pred = [{"camera": "A", "frame": 5, "local": "a", "cls": "laptop", "score": 0.95, "bbox": [1, 2, 11, 14]}]
    assert np.isclose(native_tao(mpath.parent, tmp_path / "eval", truth, pred, {5})["AP50"], 1)
    assert native_tao(mpath.parent, tmp_path / "empty", truth, [], {5})["AP50"] == 0


def test_meva_selection_windows_and_offsets(tmp_path):
    save(
        tmp_path / "ref.json",
        {
            "activities": [
                {"activity": "person_picks_up_object", "localization": {"a.avi": {"20": 1, "28": 0}}}
            ]
        },
    )
    save(tmp_path / "index.json", {"a.avi": {"selected": {"0": 1, "50": 0}, "framerate": 10}})
    m = config(
        tmp_path,
        "meva",
        dict(id="A", media="a.avi", fps=10, offset=0.5),
        annotations="ref.json",
        file_index="index.json",
    )
    event = load(m.parent / "truth.json")["events"][0]
    assert event["start"] == 2.5 and abs(event["end"] - 3.3) < 1e-6
    assert event["interval"]


def test_cvat_physical_id_and_outside_interpolation(tmp_path):
    (tmp_path / "annotations.xml").write_text(
        '<annotations><track id="5" label="laptop"><box frame="0" xtl="0" ytl="0" xbr="10" ybr="10"><attribute name="global_id">red</attribute></box><box frame="2" outside="1" xtl="4" ytl="0" xbr="14" ybr="10"/></track></annotations>'
    )
    save(tmp_path / "events.json", {"events": []})
    m = config(
        tmp_path,
        "staged",
        dict(id="A", media="a.mp4", fps=10, cvat="annotations.xml"),
        annotations="events.json",
        coverage=["mot"],
    )
    gt = load(m.parent / "truth.json")["tracks"]
    assert [(r["frame"], r["id"], r["bbox"][0]) for r in gt] == [(0, "red", 0), (1, "red", 2)]
