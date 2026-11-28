from pathlib import Path

import numpy as np
import pytest

from tracker_benchmark.common import load
from tracker_benchmark.video import id_color, viewport
from tracker_benchmark.visible_bags import VisibleBags


def observe(matcher, t, x=0, bag=True, crowd=False, bag_dx=0):
    def detection(cls, box):
        return {"cls": cls, "bbox": box, "score": 0.8}

    detections = [detection("person", [x, 0, x + 80, 200])]
    if bag:
        detections.append(detection("backpack", [x + 25 + bag_dx, 60, x + 70 + bag_dx, 125]))
    if crowd:
        detections.append(detection("person", [x + 1, 0, x + 81, 200]))
    frame = {"camera": "A", "frame": round(t * 10), "t": t, "detections": detections}
    return matcher.update(frame, [{"detection": 0, "local": "cam/p1", "global_id": "P1"}])


def test_visible_links_abstain_in_crowd_and_on_dropout():
    matcher = VisibleBags()
    first = observe(matcher, 0)[0]
    assert (first["evidence"], first["person_id"], first["object_id"]) == ("near person", "P1", None)
    assert not observe(matcher, 0.25, crowd=True)
    assert not observe(matcher, 0.5, bag=False)
    assert observe(matcher, 0.75, x=30)[0]["samples"] == 1


def test_repeated_displacement_required_for_comotion():
    matcher = VisibleBags()
    observe(matcher, 0)
    assert observe(matcher, 0.25)[0]["evidence"] == "near person"
    assert observe(matcher, 0.5, x=20)[0]["evidence"] == "moves with"
    assert observe(matcher, 2.0, x=40)[0]["evidence"] == "near person"
    assert observe(matcher, 2.5, x=60, bag_dx=-20)[0]["evidence"] == "near person"


def test_render_coordinates_preserve_aspect_and_identity():
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    display, point = viewport(img, 960, 540)
    assert display.shape == (540, 960, 3)
    assert point(0, 0) == (120, 0) and point(320, 240) == (840, 540)
    assert id_color("P1") != id_color("P2")
    _, zoom = viewport(img, 960, 540, [110, 70, 190, 170])
    assert zoom(150, 120) == pytest.approx((480, 270), abs=4)


def test_medium_changes_only_detector_weights():
    config = Path(__file__).resolve().parents[1] / "configs"
    small, medium = (load(config / name) for name in ("models.yaml", "models-medium.yaml"))
    assert {k for k in small if small[k] != medium[k]} == {"segmentation"}
    assert medium["masks"] and medium["segmentation"].endswith("yolo26m-seg.pt")
