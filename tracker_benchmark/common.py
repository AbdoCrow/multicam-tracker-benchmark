from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterator

import numpy as np
import yaml

Json = dict[str, Any]
Box = list[float]


def load(path: Path) -> Any:
    with path.open(encoding="utf-8-sig") as stream:
        return yaml.safe_load(stream) if path.suffix in {".yaml", ".yml"} else json.load(stream)


@contextmanager
def atomic(path: Path) -> Iterator[Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, newline="") as f:
        tmp = Path(f.name)
        try:
            yield f
            f.close()
            os.replace(tmp, path)
        finally:
            f.close()
            tmp.unlink(missing_ok=True)


def save(path: Path, data: Any) -> None:
    with atomic(path) as f:
        json.dump(data, f, allow_nan=False, indent=2)


def lines(path: Path) -> Iterator[Json]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_lines(path: Path, rows: Any) -> None:
    with atomic(path) as f:
        for item in rows:
            f.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]


def safe_name(name: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) is None:
        raise ValueError(f"Invalid identifier {name!r}")
    return name


def iou(a: Box, b: Box) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    return intersection / max(
        1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    )


def center(b: Box) -> np.ndarray:
    return (np.asarray(b[:2]) + b[2:]) / 2


def unit(v: Any) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    return a / max(1e-12, np.linalg.norm(a))


@dataclass
class TrackRecord:
    camera: str
    frame: int
    t: float
    local: str
    cls: str
    bbox: Box
    score: float
    detection: int


@dataclass
class Association:
    camera: str
    frame: int
    t: float
    local: str
    global_id: str
    decision: str
    candidates: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class EventRecord:
    type: str
    camera: str
    frame: int
    t: float
    object: str
    person: str | None
    confidence: float
    evidence: list[str]
    inferred: bool = False

    def record(self) -> Json:
        return asdict(self) | {"clip": {"camera": self.camera, "start": self.t - 1.5, "end": self.t + 1.5}}
