"""Adapters for independently selected Studio segmentation and retrieval models."""

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .common import iou, unit
from .model_catalog import TIMM


def detection_model(weights):
    from ultralytics import RTDETR, YOLO

    return (RTDETR if Path(weights).name.startswith("rtdetr") else YOLO)(str(weights))


class InstanceMasks:
    def __init__(self, detector_weights, mask_weights, device):
        self.net = None
        self.prompted = False
        self.device = device
        if Path(detector_weights) == Path(mask_weights):
            return
        from ultralytics import SAM, YOLO, FastSAM

        name = Path(mask_weights).name
        self.prompted = name.startswith(("sam2", "mobile_sam"))
        backend = SAM if self.prompted else FastSAM if name.startswith("FastSAM") else YOLO
        self.net = backend(str(mask_weights))

    def polygons(self, image, result):
        boxes = result.boxes.xyxy.cpu().tolist()
        if self.net is None:
            return result.masks.xy if result.masks is not None else [np.empty((0, 2)) for _ in boxes]
        empty = np.empty((0, 2))
        if not boxes:
            return []
        if self.prompted:
            # SAM's multiple boxes are independent prompts. Process separately so a
            # missing mask cannot shift subsequent detections onto the wrong person.
            self.net.predictor = self.net.predictor or self.net._smart_load("predictor")(
                overrides={
                    "task": "segment",
                    "mode": "predict",
                    "imgsz": 1024,
                    "device": self.device,
                    "verbose": False,
                    "save": False,
                    "retina_masks": True,
                }
            )
            predictor = self.net.predictor
            if predictor.model is None:
                predictor.setup_model(model=self.net.model, verbose=False)
            predictor.set_image(image)
            try:
                polygons = []
                for box in boxes:
                    masks = predictor(source=image, bboxes=[box])[0].masks
                    polygons.append(masks.xy[0] if masks is not None and len(masks) else empty)
                return polygons
            finally:
                predictor.reset_image()
        other = self.net.predict(image, device=self.device, verbose=False, conf=0.05, retina_masks=True)[0]
        out = [empty for _ in boxes]
        if other.masks is None or not len(other.boxes):
            return out
        proposals = other.boxes.xyxy.cpu().tolist()
        scores = np.array([[iou(a, b) for b in proposals] for a in boxes])
        if not Path(self.net.ckpt_path).name.startswith("FastSAM"):
            scores *= np.equal.outer(result.boxes.cls.cpu().numpy(), other.boxes.cls.cpu().numpy())
        for i, j in zip(*linear_sum_assignment(-np.where(scores >= 0.3, scores, 0))):
            if scores[i, j] >= 0.3:
                out[i] = other.masks.xy[j]
        return out


class RetrievalEncoder:
    def __init__(self, key, weights, device):
        self.device = device
        self.key = key
        self.transform = None
        if key == "fastreid":
            from torchvision.models import resnet50

            net = resnet50(weights=None)
            net.maxpool = torch.nn.MaxPool2d(3, stride=2, ceil_mode=True)
            net.layer4[0].conv2.stride = net.layer4[0].downsample[0].stride = (1, 1)
            net.fc = torch.nn.BatchNorm1d(2048)
            state = torch.load(weights, map_location="cpu", weights_only=True)["model"]
            mapping = {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")}
            mapping.update(
                {
                    "fc." + k.removeprefix("heads.bnneck."): v
                    for k, v in state.items()
                    if k.startswith("heads.bnneck.")
                }
            )
            net.load_state_dict(mapping, strict=True)
        else:
            import timm
            from timm.data import create_transform, resolve_model_data_config

            options = {"act_layer": "quick_gelu"} if key == "clip" else {}
            net = timm.create_model(
                TIMM[key], pretrained=True, pretrained_cfg_overlay={"file": str(weights)}, **options
            )
            self.transform = create_transform(**resolve_model_data_config(net), is_training=False)
        self.net = net.eval().to(device)

    @torch.inference_mode()
    def __call__(self, crops):
        if self.transform is None:
            from .perception import prep

            batch = torch.from_numpy(np.stack([prep(c, (128, 256)) for c in crops]))
        else:
            from PIL import Image

            batch = torch.stack(
                [self.transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops]
            )
        vectors = self.net(batch.to(self.device)).float().cpu().numpy()
        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid {self.key} embeddings")
        return [unit(v).tolist() for v in vectors]
