"""Selectable Studio components and their locally stored checkpoints."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DETECTORS = {
    "small": ("YOLO26s", "yolo26s-seg.pt"),
    "medium": ("YOLO26m", "yolo26m-seg.pt"),
    "large": ("YOLO26l", "yolo26l-seg.pt"),
    "yolo11": ("YOLO11m", "yolo11m-seg.pt"),
    "yolov8": ("YOLOv8m", "yolov8m-seg.pt"),
    "yolov10": ("YOLOv10m", "yolov10m.pt"),
    "rtdetr": ("RT-DETR-L", "rtdetr-l.pt"),
}
MASKS = {
    "auto": ("Detector masks / YOLO26m for box-only detectors", None),
    "yolo26": ("YOLO26m segmentation", "yolo26m-seg.pt"),
    "yolo11": ("YOLO11m segmentation", "yolo11m-seg.pt"),
    "sam21": ("SAM 2.1 Tiny", "sam2.1_t.pt"),
    "mobilesam": ("MobileSAM", "mobile_sam.pt"),
    "fastsam": ("FastSAM-s", "FastSAM-s.pt"),
}
TIMM = {
    "clip": "vit_base_patch16_clip_224.openai",
    "siglip2": "vit_base_patch16_siglip_224.v2_webli",
    "dino": "vit_small_patch16_224.dino",
    "dinov2b": "vit_base_patch14_dinov2.lvd142m",
}
OBJECTS = {
    "dinov2": ("DINOv2 ViT-S/14", "dinov2_vits14.safetensors"),
    "dinov2b": ("DINOv2 ViT-B/14", "dinov2b.safetensors"),
    "clip": ("CLIP ViT-B/16", "clip.bin"),
    "siglip2": ("SigLIP 2 B/16", "siglip2.safetensors"),
    "dino": ("DINO ViT-S/16", "dino.safetensors"),
}
PEOPLE = {
    "fusion": ("OSNet + Youtu + crowd refinement", "osnet_x1_0_msmt17.pt"),
    "osnet": ("OSNet x1.0 MSMT17", "osnet_x1_0_msmt17.pt"),
    "youtu": ("YoutuReID INT8", "person_reid_youtu_2021nov_int8.onnx"),
    "fastreid": ("FastReID BoT R50 Market1501", "market_bot_R50.pth"),
    "clip": OBJECTS["clip"],
    "dinov2": OBJECTS["dinov2"],
}
ROLES = {"detector": DETECTORS, "segmenter": MASKS, "person_encoder": PEOPLE, "object_encoder": OBJECTS}
DEFAULTS = dict(zip(ROLES, ("small", "auto", "fusion", "dinov2"), strict=True))


def selection(spec):
    selected = {role: spec.get(role, default) for role, default in DEFAULTS.items()}
    if "detector" not in spec and spec.get("detector_weights"):
        selected["detector"] = next(
            (key for key, (_, name) in DETECTORS.items() if name == spec["detector_weights"]),
            selected["detector"],
        )
    for role, value in selected.items():
        if not isinstance(value, str) or value not in ROLES[role]:
            raise ValueError(f"Choose a supported device and model combination: unknown {role} {value}")
    return selected


def mask_file(selected):
    detector = DETECTORS[selected["detector"]][1]
    return MASKS[selected["segmenter"]][1] or (
        detector if detector.endswith("-seg.pt") else MASKS["yolo26"][1]
    )


def checkpoints(spec):
    s = selection(spec)
    names = {
        DETECTORS[s["detector"]][1],
        mask_file(s),
        PEOPLE[s["person_encoder"]][1],
        OBJECTS[s["object_encoder"]][1],
        "yolo26n-pose.pt",
    }
    if s["person_encoder"] == "fusion":
        names.update((PEOPLE["youtu"][1], OBJECTS["dinov2"][1]))
    return {name: MODELS / name for name in sorted(names)}


def catalog():
    return {
        role: [
            {"id": key, "label": label, "installed": not file or (MODELS / file).is_file()}
            for key, (label, file) in options.items()
        ]
        for role, options in ROLES.items()
    }
