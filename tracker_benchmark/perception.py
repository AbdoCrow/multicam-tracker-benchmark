from __future__ import annotations

import base64
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from .common import Json, iou, unit


def encode_image(image: np.ndarray, extension: str = ".png") -> str:
    ok, data = cv2.imencode(extension, image)
    if not ok:
        raise ValueError("Image encoding failed")
    return base64.b64encode(data).decode("ascii")


def decode_image(data: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)


def prep(crop: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), size, interpolation=cv2.INTER_CUBIC)
    rgb = image.astype(np.float32) / 255
    rgb -= np.float32([0.485, 0.456, 0.406])
    rgb /= np.float32([0.229, 0.224, 0.225])
    return rgb.transpose(2, 0, 1)


class Encoders:
    def __init__(self, config: Json):
        self.config = config
        self.device = config["device"]
        self.half = config["half"]
        self.nets = {}
        self.times: dict[str, list[float]] = {"person": [], "object": []}

    @torch.inference_mode()
    def vectors(self, kind: str, crops: list[np.ndarray]) -> list[list[float]]:
        from .model_catalog import TIMM

        key = self.config.get(kind + "_encoder")
        if key in (*TIMM, "fastreid"):
            from .model_inference import RetrievalEncoder

            if kind not in self.nets:
                self.nets[kind] = RetrievalEncoder(key, self.config[kind], self.device)
            start = perf_counter()
            result = self.nets[kind](crops)
            self.times[kind].extend([1000 * (perf_counter() - start) / len(crops)] * len(crops))
            return result
        if kind not in self.nets:
            if kind == "person" and key != "dinov2":
                from boxmot.reid.core.registry import ReIDModelRegistry

                weights = Path(self.config[kind])
                net = ReIDModelRegistry.build_model(
                    "osnet_x1_0", weights, 1041, pretrained=False, use_gpu=self.device.startswith("cuda")
                )
                ReIDModelRegistry.load_pretrained_weights(net, weights)
            else:
                import timm

                weights = self.config[kind]
                if self.device == "cpu" and Path(weights).suffix == ".safetensors":
                    from safetensors.torch import load_file

                    # Bind the checkpoint tensors directly instead of allocating a
                    # second complete set of weights while a Windows worker starts.
                    net = timm.create_model(
                        "vit_small_patch14_dinov2",
                        num_classes=0,
                        pretrained=False,
                        device="meta",
                        weight_init="skip",
                    )
                    net.load_state_dict(load_file(weights, device="cpu"), strict=True, assign=True)
                else:
                    net = timm.create_model(
                        "vit_small_patch14_dinov2", num_classes=0, pretrained=False, checkpoint_path=weights
                    )
            net = net.eval().to(self.device)
            self.nets[kind] = net.half() if self.half else net.float()
        start = perf_counter()
        size = (128, 256) if kind == "person" and key!="dinov2" else (518, 518)
        batch = torch.from_numpy(np.stack([prep(crop, size) for crop in crops])).to(
            self.device, dtype=torch.float16 if self.half else torch.float32
        )
        result = self.nets[kind](batch).float().cpu().numpy()
        self.times[kind].extend([1000 * (perf_counter() - start) / len(crops)] * len(crops))
        return [unit(row).tolist() for row in result]

    def vector(self, kind: str, crop: np.ndarray) -> list[float]:
        return self.vectors(kind, [crop])[0]

    def object_vector(self, det: Json, masked: bool) -> list[float] | None:
        mode = "masked" if masked else "unmasked"
        if "fixture_features" in det:
            return det["fixture_features"].get(mode)
        if ("crop" not in det and "_crop" not in det) or (masked and len(det.get("mask", [])) < 3):
            return None
        crop = det["_crop"] if "_crop" in det else decode_image(det["crop"])
        if masked:
            polygon = np.rint(np.asarray(det["mask"]) - det["crop_origin"]).astype(np.int32)
            mask = cv2.fillPoly(np.zeros(crop.shape[:2], np.uint8), [polygon], 255)
            crop = cv2.bitwise_and(crop, crop, mask=mask)
        return self.vector("object", crop)


class Detector:
    def __init__(self, config: Json, classes: list[str], encoders: Encoders):
        from ultralytics import YOLO

        self.config, self.classes, self.encoders = config, classes, encoders
        from .model_inference import InstanceMasks, detection_model

        weights = config["segmentation" if config["masks"] else "detection"]
        self.model = detection_model(weights)
        self.masker = InstanceMasks(weights, config.get("mask_weights", weights), config["device"])
        self.pose = YOLO(config["pose"])
        self.ids = [i for i, name in self.model.names.items() if name in classes]
        self.kw = dict(
            device=config["device"],
            quantize=16 if config["half"] else None,
            imgsz=config["image_size"],
            verbose=False,
        )

    @torch.inference_mode()
    def detect(
        self, image: np.ndarray, person_features: bool = True, persist_crops: bool = True
    ) -> list[Json]:
        result = self.model.predict(image, classes=self.ids, conf=self.config["confidence_floor"], **self.kw)[
            0
        ]
        masks = self.masker.polygons(image, result)
        detections = []
        people = []
        for i, (x1, y1, x2, y2, conf, category) in enumerate(result.boxes.data.float().cpu().tolist()):
            x, y = max(0, int(x1)), max(0, int(y1))
            crop = image[y : min(image.shape[0], int(np.ceil(y2))), x : min(image.shape[1], int(np.ceil(x2)))]
            if crop.size == 0:
                continue
            name = self.model.names[int(category)]
            d: Json = {
                "cls": name,
                "bbox": [x1, y1, x2, y2],
                "score": conf,
                "quality": conf,
                "mask": masks[i].tolist() if i < len(masks) else [],
            }
            if name == "person":
                d["hands"] = []
                people.append((d, crop, x, y))
            if name != "person" or not person_features:
                if persist_crops:
                    d["crop"] = encode_image(crop)
                else:
                    d["_crop"] = crop
                d["crop_origin"] = [x, y]
            detections.append(d)
        batch_size = self.config.get("person_batch", 4)
        for start in range(0, len(people), batch_size):
            batch = people[start : start + batch_size]
            crops = [entry[1] for entry in batch]
            poses = self.pose.predict(
                crops, **(self.kw | {"imgsz": self.config.get("pose_size", 256), "rect": False})
            )
            vectors = self.encoders.vectors("person", crops) if person_features else [None] * len(batch)
            for (d, crop, x, y), pose, vector in zip(batch, poses, vectors, strict=True):
                if vector is not None:
                    d["embedding"] = vector
                if pose.keypoints is None or not len(pose.boxes):
                    continue
                boxes = pose.boxes.xyxy.float().cpu().tolist()
                index = max(
                    range(len(boxes)), key=lambda j: iou([0, 0, crop.shape[1], crop.shape[0]], boxes[j])
                )
                points = pose.keypoints.data[index].float().cpu().numpy()
                d["keypoints"] = (points + [x, y, 0]).tolist()
                for elbow, wrist in ((7, 9), (8, 10)):
                    if min(points[elbow, 2], points[wrist, 2]) >= 0.5:
                        hand = points[wrist, :2] + 0.25 * (points[wrist, :2] - points[elbow, :2])
                        d["hands"].append((hand + [x, y]).tolist())
        for d in detections:
            if d["cls"] == "person":
                other = max(
                    (iou(d["bbox"], o["bbox"]) for o in detections if o is not d and o["cls"] == "person"),
                    default=0,
                )
                d["quality"] *= 1 - other
        return detections
