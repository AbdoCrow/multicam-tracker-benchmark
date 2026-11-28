import numpy as np
import pytest

from tracker_benchmark.model_catalog import ROLES, checkpoints, mask_file, selection


def test_choices_do_not_leak_default_encoders():
    assert all(len(models) >= 5 for models in ROLES.values())
    selected = selection(
        dict(detector="rtdetr", segmenter="sam21", person_encoder="fastreid", object_encoder="clip")
    )
    assert set(checkpoints(selected)) == {
        "rtdetr-l.pt",
        "sam2.1_t.pt",
        "market_bot_R50.pth",
        "clip.bin",
        "yolo26n-pose.pt",
    }
    assert mask_file(selection({"detector": "large"})) == "yolo26l-seg.pt"
    assert mask_file(selection({"detector": "rtdetr"})) == "yolo26m-seg.pt"
    with pytest.raises(ValueError):
        selection({"object_encoder": "osnet"})


def test_mask_assignment_keeps_missing_and_reordered_indices():
    from types import SimpleNamespace

    import torch

    from tracker_benchmark.model_inference import InstanceMasks

    boxes = [[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]]

    def result(indices):
        return SimpleNamespace(
            boxes=Boxes(indices), masks=SimpleNamespace(xy=[np.array([i]) for i in indices])
        )

    class Boxes:
        def __init__(self, ids):
            self.xyxy = torch.tensor([boxes[i] for i in ids])
            self.cls = torch.tensor([0 for _ in ids])

        def __len__(self):
            return len(self.cls)

    masker = InstanceMasks("same", "same", "cpu")
    masker.net = SimpleNamespace(ckpt_path="yolo.pt", predict=lambda *a, **kw: [result([2, 0])])
    first, missing, last = masker.polygons(None, result([0, 1, 2]))
    assert first.tolist() == [0] and missing.size == 0 and last.tolist() == [2]
