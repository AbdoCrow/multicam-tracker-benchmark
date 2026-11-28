"""Fetch the pinned neural checkpoints or the public MEVA and TAO pilot recordings."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
import zlib
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker_benchmark.common import save, sha
from tracker_benchmark.datasets import prepare

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "yolo26s.pt": (
        "https://huggingface.co/Ultralytics/YOLO26/resolve/main/yolo26s.pt",
        "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    ),
    "yolo26s-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-seg.pt",
        "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4",
    ),
    "yolo26n-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt",
        "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9",
    ),
    "osnet_x1_0_msmt17.pt": (
        "https://drive.usercontent.google.com/download?id=112EMUfBPYeYg70w-syK6V6Mx8-Qb9Q1M&export=download&confirm=t",
        "b7d73dc67c016fd044e4027ff856019496392a7aca8fa0ed56d862a1632c1cf2",
    ),
    "dinov2_vits14.safetensors": (
        "https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/main/model.safetensors",
        "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",
    ),
}


def fetch(path: Path, url: str, digest: str | None = None) -> None:
    if path.is_file() and (digest is None or sha(path) == digest):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with (
            urlopen(Request(url, headers={"User-Agent": "tracker-benchmark/1.0"}), timeout=90) as response,
            tmp.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        if digest and sha(tmp) != digest:
            raise ValueError(f"Checksum mismatch for {path.name}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def meva_pilot() -> None:
    folder = ROOT / "data" / "meva-pilot"
    api = "https://gitlab.kitware.com/api/v4/projects/meva%2Fmeva-data-repo/repository/blobs/"
    views = [
        (
            "2018-03-11.13-50-00.13-54-59.school.G330",
            "342aeefb6c05f1c2c3a0e340f8ba6195453a1867",
            "ee80113484d071e55a25ebcb951aee4e7622892c",
        ),
        (
            "2018-03-11.13-50-00.13-55-00.school.G299",
            "10568f27f5704335f9566f3ebd36eade70d1b0cf",
            "092573a36407945068a45c035ecac76857cc8354",
        ),
    ]
    cameras, provenance = [], []
    for i, (stem, activities, index) in enumerate(views):
        c = stem.split(".")[-1]
        prefix = "" if i == 0 else c + "-"
        for name, blob in (("activities", activities), ("file-index", index)):
            fetch(folder / (prefix + name + ".json"), api + blob + "/raw")
        url = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-11/13/" + stem + ".r13.avi"
        source = folder / (prefix + "source.avi")
        fetch(source, url)
        clip = folder / (c + ".mkv")
        if not clip.exists():
            temp = clip.with_suffix(".partial.mkv")
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    "92",
                    "-i",
                    str(source),
                    "-t",
                    "10",
                    "-an",
                    "-c:v",
                    "ffv1",
                    "-threads",
                    "2",
                    str(temp),
                ],
                check=True,
            )
            temp.replace(clip)
        key = stem + ".avi"
        fps = json.loads((folder / (prefix + "file-index.json")).read_text())[key]["framerate"]
        cameras.append(
            {
                "id": c,
                "fps": fps,
                "offset": 92,
                "file_id": key,
                "media": clip.name,
                "annotations": prefix + "activities.json",
                "file_index": prefix + "file-index.json",
                "annotation_first_frame": 1,
                "annotation_offset": 0,
                "end_frame": round(10 * fps),
            }
        )
        provenance.append(
            {"video": url, "annotations": api + activities + "/raw", "source_sha256": sha(source)}
        )
    spec = {
        "adapter": "meva",
        "dataset": "MEVA",
        "sequence": "school-pickup",
        "split": "pilot",
        "environment": "outdoor",
        "edges": [],
        "cameras": cameras,
    }
    save(folder / "spec.json", spec)
    prepare(folder / "spec.json", folder)
    save(
        folder / "source.json",
        {
            "views": provenance,
            "source_seconds": [92, 102],
            "credit": "Multiview Extended Video with Activities (MEVA), Kitware and NIST",
        },
    )


def tao_pilot() -> None:
    folder = ROOT / "data" / "tao-pilot"
    labels = folder / "TAOLabels.zip"
    fetch(
        labels,
        "https://motchallenge.net/data/TAOLabels.zip",
        "a4f941529d2c57ea00286bf7e4969bf0ec644a076923b3030a6489fbae6a4e7a",
    )
    archive = "https://ai2-public-datasets.s3.us-west-2.amazonaws.com/charades/Charades_v1.zip"
    video = folder / "J7BOV.mp4"
    checksum = "d2964cadc533d2593761c402f7c679933f86934f6d406bbeaa719765b27f1d34"
    if not video.exists() or sha(video) != checksum:
        # The ZIP member Charades_v1/J7BOV.mp4 in this exact public archive is DEFLATE-compressed.
        start, length = 13850821635, 10621652
        request = Request(
            archive,
            headers={
                "Range": f"bytes={start}-{start + length - 1}",
                "If-Match": '"fa450a0dd79ec4e5453a6d0f9dd9bd34-7011"',
            },
        )
        with urlopen(request, timeout=90) as response:
            if response.status != 206:
                raise ValueError("The Charades server must support byte ranges for the pilot")
            data = zlib.decompress(response.read(length + 1), -15)
        if sha256(data).hexdigest() != checksum:
            raise ValueError("Charades source clip checksum mismatch")
        video.write_bytes(data)
    with zipfile.ZipFile(labels) as z:
        raw = json.load(z.open("TAO_val/gt/gt.json"))
    # Select the annotated native frames before converting to the evaluator's 1 FPS input format.
    images = sorted((im for im in raw["images"] if im["video_id"] == 2134), key=lambda im: im["frame_index"])
    image_ids = {im["id"] for im in images}
    reduced = raw | {
        "videos": [v for v in raw["videos"] if v["id"] == 2134],
        "images": images,
        "annotations": [a for a in raw["annotations"] if a["image_id"] in image_ids],
        "tracks": [t for t in raw["tracks"] if t["video_id"] == 2134],
    }
    save(folder / "annotations.json", reduced)
    expression = "+".join(f"eq(n\\,{im['frame_index']})" for im in images)
    with TemporaryDirectory(dir=folder) as tmp:
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                str(video),
                "-vf",
                "select=" + expression,
                "-fps_mode",
                "vfr",
                "-q:v",
                "2",
                str(Path(tmp) / "%04d.jpg"),
            ],
            check=True,
        )
        for index, im in enumerate(images, 1):
            output = folder / "frames" / im["file_name"]
            output.parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / f"{index:04d}.jpg").replace(output)
    spec = {
        "adapter": "tao",
        "dataset": "TAO",
        "sequence": "J7BOV",
        "split": "pilot",
        "environment": "indoor",
        "annotations": "annotations.json",
        "video_id": 2134,
        "frames_dir": "frames",
        "class_map": {"laptop_computer": "laptop"},
        "cameras": [{"id": "charades", "fps": 1}],
        "edges": [],
    }
    save(folder / "spec.json", spec)
    prepare(folder / "spec.json", folder)
    # A three-frame stride on this 29.639 FPS source includes every TAO annotation (every 30th frame).
    dense = folder / "dense"
    save(
        dense / "spec.json",
        spec
        | {
            "root": "..",
            "sample_fps": 29.639 / 3,
            "cameras": [{"id": "charades", "fps": 29.639, "media": video.name}],
        },
    )
    prepare(dense / "spec.json", dense)
    save(
        folder / "source.json",
        {
            "video": archive,
            "member": "Charades_v1/J7BOV.mp4",
            "sha256": checksum,
            "labels": "https://motchallenge.net/data/TAOLabels.zip",
            "video_id": 2134,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", choices=["models", "medium-detector", "meva-pilot", "tao-pilot"])
    args = p.parse_args()
    if args.asset == "meva-pilot":
        meva_pilot()
    elif args.asset == "tao-pilot":
        tao_pilot()
    elif args.asset == "medium-detector":
        fetch(
            ROOT / "models" / "yolo26m-seg.pt",
            "https://huggingface.co/Ultralytics/YOLO26/resolve/main/yolo26m-seg.pt",
            "16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5",
        )
    else:
        for name, (url, digest) in ASSETS.items():
            fetch(ROOT / "models" / name, url, digest)
