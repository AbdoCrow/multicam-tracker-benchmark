from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import platform
from itertools import zip_longest
from pathlib import Path
from typing import Iterator

import numpy as np

from . import __version__
from .carry_review import TITLES, TRACKERS, render_sequence
from .common import Json, atomic, lines, load, save, sha, signature, write_lines
from .custody import Memory
from .evaluation import evaluate
from .fixture import generate
from .media import timeline, validate
from .perception import Detector, Encoders, encode_image
from .profile import profile
from .render import clips, compare_videos, render
from .report import report
from .retrieval import fixed_gallery
from .tao_eval import native_tao
from .trackers import ClassAwareTracker


def model_config(path: Path) -> Json:
    model = load(path)
    for k in ("segmentation", "detection", "pose", "person", "object"):
        model[k] = str((path.parent / model[k]).resolve())
    if model["half"] and not model["device"].startswith("cuda"):
        raise ValueError("Choose half: false for CPU inference")
    return model


def model_hashes(models: Json) -> Json:
    return {
        k: sha(Path(models[k]))
        for k in ("segmentation" if models["masks"] else "detection", "pose", "person", "object")
    }


def sources(root: Path, m: Json) -> Json:
    files = {}
    for c in m["cameras"]:
        if "media" in c:
            files[c["id"]] = sha(root / c["media"])
        else:
            rows = load(root / c["images"])
            files[c["id"]] = signature([(r["frame"], r["t"], sha(root / r["path"])) for r in rows])
    if "replay" in m:
        files["observations"] = sha(root / m["replay"])
    return files


def cache_frames(root: Path, m: Json, cfg: Json, models: Json, rate: float) -> Iterator[Json]:
    if "replay" in m:
        # A recorded detection stream can be downsampled by the same timestamp grid.
        last, origin, tick = {}, {}, {}
        previous = (-float("inf"), "")
        cameras = {c["id"]: c for c in m["cameras"]}
        pixel_source = iter(timeline(root, m, rate)) if cfg["settings"]["cmc"] else None
        for f in lines(root / m["replay"]):
            c, t = f["camera"], f["t"]
            if (t, c) < previous or t <= last.get(c, -float("inf")):
                raise ValueError("Replay must be ordered by synchronized timestamp and camera")
            previous, last[c] = (t, c), t
            origin.setdefault(c, t)
            fps = min(cameras[c]["fps"], rate)
            if t + 1e-7 >= origin[c] + tick.get(c, 0) / fps:
                tick[c] = int(np.floor((t - origin[c] + 1e-7) * fps)) + 1
                if pixel_source is not None:
                    sample = next(pixel_source, None)
                    if sample is None or (c, f["frame"]) != (sample[1], sample[2]):
                        raise ValueError("CMC replay and source video have different sample identifiers")
                    f["pixels"] = encode_image(sample[3])
                yield f
        return
    detector = Detector(models, cfg["classes"], Encoders(models))
    for t, c, n, img in timeline(root, m, rate):
        f = {
            "camera": c,
            "frame": n,
            "t": t,
            "width": img.shape[1],
            "height": img.shape[0],
            "detections": detector.detect(img),
        }
        if cfg["settings"]["cmc"]:
            f["pixels"] = encode_image(img)
        yield f


def track(target: Path, cache: Path, tracker: ClassAwareTracker) -> None:
    def records() -> Iterator[Json]:
        for f in lines(cache):
            yield {"camera": f["camera"], "frame": f["frame"], "tracks": tracker.update(f)}

    write_lines(target, records())


def associate(folder: Path, cache: Path, tracked: Path, mem: Memory) -> None:
    def records() -> Iterator[Json]:
        for f, r in zip_longest(lines(cache), lines(tracked)):
            if f is None or r is None or (f["camera"], f["frame"]) != (r["camera"], r["frame"]):
                raise ValueError("Cache and tracks are misaligned")
            for row in mem.update(f, r["tracks"]):
                if row["cls"] != "person":
                    item = mem.items[row["global_id"]]
                    row.update(state=item.status, carrier=item.person)
                yield row

    write_lines(folder / "tracks.jsonl", records())
    save(folder / "associations.json", mem.matcher.records)
    save(folder / "events.json", mem.events)
    save(folder / "object-features.json", mem.features)
    graph = {
        "entities": [
            {
                "id": i.gid,
                "class": i.cls,
                "status": i.status,
                "last_observed": i.last,
                "camera": i.camera,
                "bbox": i.box,
                "carrier": i.person,
            }
            for i in mem.items.values()
        ],
        "people": sorted({s.entity for s in mem.matcher.seen.values()}),
        "events": mem.events,
    }
    save(folder / "custody-graph.json", graph)
    # Only generated IDs and enumerated event types are used in the Cypher statements.
    with atomic(folder / "custody.cypher") as f:
        for item in graph["entities"]:
            f.write(f"MERGE (:Object {{id: {json.dumps(item['id'])}}});\n")
        for person in graph["people"]:
            f.write(f"MERGE (:Person {{id: {json.dumps(person)}}});\n")
        for e in mem.events:
            if e["person"]:
                f.write(
                    f"MATCH (p:Person {{id: {json.dumps(e['person'])}}}), (o:Object {{id: {json.dumps(e['object'])}}}) "
                    f"MERGE (p)-[:{e['type']} {{t: {e['t']}, camera: {json.dumps(e['camera'])}}}]->(o);\n"
                )


def evaluation_frames(cache: Path) -> list[Json]:
    frames = []
    for f in lines(cache):
        frames.append(
            {k: f[k] for k in ("camera", "t", "frame")}
            | {
                "detections": [
                    {k: v for k, v in d.items() if k in ("embedding", "score", "quality", "cls")}
                    for d in f["detections"]
                ]
            }
        )
    return frames


def require(path: Path, stage: str) -> None:
    if not path.exists():
        raise ValueError(f"Missing {path}. Run --stage {stage} for this configuration first.")


def run(
    config_path: Path,
    stage: str = "all",
    render_video: bool = False,
    candidates: list[str] | None = None,
    variants: list[str] | None = None,
    datasets: list[Path] | None = None,
    output_override: Path | None = None,
    models_override: Path | None = None,
    bag_track_confidence: float | None = None,
    reid_confirmation: str | None = None,
) -> list[Json]:
    cfg = load(config_path)
    if reid_confirmation is not None:
        cfg["settings"]["reid_confirmation"] = reid_confirmation
    if bag_track_confidence is not None:
        cfg["settings"]["bag_track_confidence"] = bag_track_confidence
    threshold = cfg["settings"].get("bag_track_confidence")
    root = config_path.parent
    if models_override is not None:
        cfg["models"] = str(models_override.resolve())
    models = model_config(root / cfg["models"])
    output = (output_override or root / cfg["output"]).resolve()
    versions = {
        p: metadata.version(p)
        for p in (
            "torch",
            "torchvision",
            "ultralytics",
            "timm",
            "boxmot",
            "trackeval",
            "av",
            "numpy",
            "scipy",
        )
    }
    modules = {p.stem: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    code = signature(modules)
    runs = []

    def running(s: str) -> bool:
        return stage in ("all", s)

    candidate_names = candidates or cfg["candidates"]
    variants = variants or cfg["variants"]
    if not set(candidate_names) <= set(("botsort", "deepocsort", "bytetrack")) or not set(variants) <= set(
        ("full", "no_topology", "no_anchors", "unmasked", "no_custody")
    ):
        raise ValueError("Unknown candidate or ablation")
    seen = set()
    for name in [str(p.resolve()) for p in datasets] if datasets else cfg["datasets"]:
        path = (root / name).resolve()
        if cfg.get("generate_fixture") and not path.exists() and name == cfg["generate_fixture"]:
            generate(path.parent)
        m = validate(path)
        key = (m["dataset"], m["sequence"])
        if key in seen:
            raise ValueError(f"Duplicate sequence or split leakage for {key}")
        seen.add(key)
        base = path.parent
        rate = m.get("sample_fps", cfg["sample_fps"][m["environment"]])
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError(f"Invalid sample_fps for {m['sequence']}")
        rates = {c["id"]: min(c["fps"], rate) for c in m["cameras"]}
        live = "replay" not in m
        weights = model_hashes(models) if live or stage == "profile" else {"replay": "provided features"}
        if stage == "validate":
            print(f"Validated {path}  |  effective FPS {rates}  |  scores {m['coverage']}")
            continue
        media = sources(base, m)
        detector_meta = {
            "code": [modules[n] for n in ("common", "media", "perception")],
            "schema": 1,
            "versions": versions,
            "sources": media,
            "models": models if live else "replay",
            "weights": weights if live else "replay",
            "classes": cfg["classes"],
            "rate": rate,
            "cameras": [
                {k: v for k, v in c.items() if k not in {"homography", "zones"}} for c in m["cameras"]
            ],
            "cmc_pixels": cfg["settings"]["cmc"],
        }
        fingerprint = signature(detector_meta)
        cache = output / "cache" / (fingerprint + ".jsonl")
        if running("cache") and not cache.exists():
            write_lines(cache, cache_frames(base, m, cfg, models, rate))
        if stage == "cache":
            continue
        truth_digest = sha(base / m["truth"]) if m.get("truth") else "none"
        if m["adapter"] == "tao":
            truth_digest = signature([truth_digest, sha(base / load(base / m["truth"])["tao"]["native"])])
        reference_scores = None
        if running("evaluate") and "retrieval" in m["coverage"]:
            retrieval_key = signature(
                [truth_digest, fingerprint, cfg["settings"], modules["retrieval"], modules["evaluation"]]
            )
            gallery_path = output / "cache" / ("gallery-" + retrieval_key + ".json")
            if not gallery_path.exists():
                require(cache, "cache")
                save(gallery_path, fixed_gallery(cache, load(base / m["truth"]), models, cfg["settings"]))
            reference_scores = load(gallery_path)
        for candidate in candidate_names:
            track_key = signature(
                [fingerprint, candidate, cfg["settings"]["lost_seconds"], modules["trackers"], threshold]
            )
            folder = output / m["dataset"] / m["sequence"] / candidate / track_key[:12]
            tracked = folder / "local.jsonl"
            if running("track"):
                require(cache, "cache")
                if not tracked.exists():
                    track(
                        tracked,
                        cache,
                        ClassAwareTracker(candidate, cfg["classes"], rates, cfg["settings"], m["sequence"]),
                    )
            profile_config = [
                cfg["settings"],
                m["edges"],
                models,
                [modules[n] for n in ("profile", "association", "custody", "perception")],
            ]
            spatial = [{k: c[k] for k in ("id", "homography", "zones") if k in c} for c in m["cameras"]]
            if any(len(c) > 1 for c in spatial):
                profile_config.append(spatial)
            if m.get("indistinguishable_classes"):
                profile_config.append(m["indistinguishable_classes"])
            profile_path = folder / ("profile-" + signature(profile_config)[:12] + ".json")
            if stage == "profile":
                with_info = profile(base, m, cfg, models, candidate, rate)
                save(profile_path, with_info | {"weights": weights, "versions": versions, "code": code})
                continue
            if stage == "track":
                continue
            for variant in variants:
                assoc_key = signature(
                    [
                        cfg["settings"],
                        m["edges"],
                        spatial,
                        m.get("indistinguishable_classes", []),
                        variant,
                        modules["association"],
                        modules["custody"],
                        "track-record-state-v1",
                    ]
                )
                dest = folder / (variant + "-" + assoc_key[:8])
                result = dest / (
                    "evaluation-"
                    + signature(
                        [
                            truth_digest,
                            m["coverage"],
                            m["split"],
                            modules["evaluation"],
                            modules["retrieval"],
                            modules["tao_eval"],
                        ]
                    )[:10]
                    + ".json"
                )
                if running("associate"):
                    require(tracked, "track")
                    if not (dest / "complete.json").is_file():
                        associate(dest, cache, tracked, Memory(m, cfg["settings"], variant, Encoders(models)))
                        save(
                            dest / "complete.json",
                            {"cache": fingerprint, "tracker": track_key, "association": assoc_key},
                        )
                if running("evaluate"):
                    require(dest / "complete.json", "associate")
                    fs = evaluation_frames(cache)
                    tr = list(lines(dest / "tracks.jsonl"))
                    truth = load(base / m["truth"]) if m.get("truth") else {}
                    scores = evaluate(
                        m,
                        truth,
                        fs,
                        tr,
                        load(dest / "events.json"),
                        load(dest / "associations.json"),
                        load(dest / "object-features.json"),
                        cfg["settings"]["event_tolerance"],
                    )
                    if m["adapter"] == "tao":
                        scores["tao"] = native_tao(base, dest / "tao", truth, tr, {f["frame"] for f in fs})
                    if reference_scores is not None:
                        scores["fixed_gallery"] = reference_scores
                    save(result, scores)
                if running("report"):
                    require(result, "evaluate")
                    rec = {
                        "dataset": m["dataset"],
                        "sequence": m["sequence"],
                        "split": m["split"],
                        "candidate": candidate,
                        "variant": variant,
                        "metrics": load(result),
                        "artifacts": str(dest.relative_to(output)),
                        "provenance": {
                            "software": __version__,
                            "code": code,
                            "python": platform.python_version(),
                            "versions": versions,
                            "config": cfg,
                            "models": models,
                            "model_hashes": weights,
                            "manifest": m,
                            "cache": fingerprint,
                            "media": media,
                            "truth": truth_digest,
                            "effective_fps": rates,
                            "input": "video" if live else "detection replay",
                        },
                    }
                    if profile_path.is_file() and variant == "full":
                        recorded = load(profile_path)
                        if live or all(Path(models[k]).is_file() for k in recorded["weights"]):
                            current_weights = weights if live else model_hashes(models)
                            if recorded["weights"] == current_weights:
                                rec["profile"] = recorded
                    runs.append(rec)
                    if render_video and variant == "full":
                        events = load(dest / "events.json")
                        origin = render(
                            dest / "evidence.mp4",
                            base,
                            m,
                            list(lines(dest / "tracks.jsonl")),
                            events,
                            rate,
                            cache,
                        )
                        clips(dest, origin, rec["metrics"].get("missed_event_evidence", []), events)
        if render_video and running("report"):
            selected = [
                r
                for r in runs
                if r["dataset"] == m["dataset"] and r["sequence"] == m["sequence"] and r["variant"] == "full"
            ]
            if (
                m["sequence"] in TITLES
                and m["dataset"] in {"WILDTRACK", "BEHAVE"}
                and path.name in {"manifest.json", "manifest-calibrated.json"}
                and (base / "source.json").is_file()
                and len(m["cameras"]) == 2
                and len(selected) == 3
                and rate in (2, 10)
                and all("images" in c and c["fps"] == rate for c in m["cameras"])
            ):
                selected.sort(key=lambda r: TRACKERS.index(r["candidate"]))
                render_sequence(base, output, selected, {"samples": []})
            else:
                compare_videos(output / m["dataset"] / m["sequence"], selected, output)
    if running("report"):
        report(output, runs)
        print(output / "comparison.md")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Class-aware MOT and multi-camera custody benchmark")
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument(
        "--stage",
        choices=("all", "validate", "cache", "track", "associate", "evaluate", "report", "profile"),
        default="all",
    )
    parser.add_argument("--candidate", action="append", choices=("botsort", "deepocsort", "bytetrack"))
    parser.add_argument(
        "--variant", action="append", choices=("full", "no_topology", "no_anchors", "unmasked", "no_custody")
    )
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--dataset", type=Path, action="append", help="Override the configured manifests (repeatable)"
    )
    parser.add_argument("--output", type=Path, help="Override the output folder")
    parser.add_argument("--models", type=Path, help="Override the model profile for this run")
    parser.add_argument(
        "--reid-confirmation",
        choices=("entry", "multiframe"),
        help="How to confirm cross-camera person identities",
    )
    parser.add_argument(
        "--bag-track-confidence", type=float, help="Override the high-confidence tracking threshold for bags"
    )
    args = parser.parse_args()
    run(
        args.config.resolve(),
        args.stage,
        args.render,
        args.candidate,
        args.variant,
        args.dataset,
        args.output,
        args.models,
        args.bag_track_confidence,
        args.reid_confirmation,
    )
