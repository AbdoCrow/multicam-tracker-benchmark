from __future__ import annotations

import gc
import os
from collections import Counter
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import torch

from .common import Json
from .custody import Memory
from .media import timeline
from .perception import Detector, Encoders
from .trackers import ClassAwareTracker


class GpuMemory:
    def __init__(self, device: str):
        import pynvml as nv

        nv.nvmlInit()
        self.nv = nv
        self.handle = nv.nvmlDeviceGetHandleByIndex(int(device.split(":")[-1]) if ":" in device else 0)
        self.name = nv.nvmlDeviceGetName(self.handle)
        self.stop = Event()
        self.peak = 0
        self.measurement = "NVML process used bytes"
        self.thread = Thread(target=self.poll, daemon=True)

    def sample(self) -> None:
        try:
            usage = next(
                p.usedGpuMemory
                for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
                if p.pid == os.getpid() and isinstance(p.usedGpuMemory, int) and 0 < p.usedGpuMemory < 2**60
            )
            if self.measurement.startswith("NVML device"):
                usage = self.nv.nvmlDeviceGetMemoryInfo(self.handle).used
        except (StopIteration, self.nv.NVMLError):
            self.measurement = "NVML device total used bytes (includes other processes)"
            usage = self.nv.nvmlDeviceGetMemoryInfo(self.handle).used
        self.peak = max(self.peak, usage)

    def poll(self) -> None:
        while not self.stop.wait(0.02):
            self.sample()

    def __enter__(self) -> GpuMemory:
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop.set()
        self.thread.join()
        self.sample()
        self.nv.nvmlShutdown()


def profile(root: Path, m: Json, cfg: Json, models: Json, candidate: str, fps: float) -> Json:
    if not models["device"].startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("The hardware profile requires CUDA-enabled PyTorch and an NVIDIA GPU")
    enc = Encoders(models)
    det = Detector(models, cfg["classes"], enc)
    rates = {c["id"]: min(c["fps"], fps) for c in m["cameras"]}
    reps = []
    for repetition in range(4):
        tracker = ClassAwareTracker(candidate, cfg["classes"], rates, cfg["settings"], m["sequence"])
        mem = Memory(m, cfg["settings"], "full", enc)
        counts = Counter()
        for times in enc.times.values():
            times.clear()
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with GpuMemory(models["device"]) as gpu:
            start = perf_counter()
            for t, cam, f, image in timeline(root, m, fps):
                ds = det.detect(image, person_features=candidate != "bytetrack", persist_crops=False)
                frame = {
                    "t": t,
                    "camera": cam,
                    "frame": f,
                    "width": image.shape[1],
                    "height": image.shape[0],
                    "detections": ds,
                }
                tracks = tracker.update(frame, image)
                if candidate == "bytetrack":
                    for r in tracks:
                        d = ds[r["detection"]]
                        if r["cls"] != "person" or d["quality"] < cfg["settings"]["min_quality"]:
                            continue
                        sight = mem.matcher.seen.get(r["local"])
                        if (
                            not sight
                            or sight.vector is None
                            or sight.count % cfg["settings"]["person_cadence"] == 0
                        ):
                            d["embedding"] = enc.vector("person", d["_crop"])
                mem.update(frame, tracks)
                counts[cam] += 1
            torch.cuda.synchronize()
            seconds = perf_counter() - start
        if not counts:
            raise ValueError("Cannot profile an empty video")
        if repetition:
            reps.append(
                {
                    "seconds": seconds,
                    "sampled_frames": dict(counts),
                    "aggregate_fps": sum(counts.values()) / seconds,
                    "camera_fps": {c: n / seconds for c, n in counts.items()},
                    "tracker_p50_ms": float(np.percentile(tracker.latencies, 50)),
                    "tracker_p95_ms": float(np.percentile(tracker.latencies, 95)),
                    "encoders": {
                        k: {"calls": len(v), "mean_ms": float(np.mean(v)) if v else None}
                        for k, v in enc.times.items()
                    },
                    "peak_gpu_bytes": gpu.peak,
                    "memory_method": gpu.measurement,
                    "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                }
            )
    return {
        "gpu": gpu.name,
        "backend": "PyTorch",
        "half": models["half"],
        "device": models["device"],
        "target_fps": rates,
        "repetitions": reps,
        "warmup_passes": 1,
        "raw_video": True,
        "under_4_5_GB": max(r["peak_gpu_bytes"] for r in reps) < 4_500_000_000,
        "sustains_rate": all(all(r["camera_fps"][c] >= rate for c, rate in rates.items()) for r in reps),
    }
