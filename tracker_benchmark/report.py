from __future__ import annotations

import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from .common import Json, atomic, save


def flatten(data: Json, prefix: str = "") -> dict:
    result = {}
    for k, v in data.items():
        name = prefix + "." + k if prefix else k
        if isinstance(v, dict):
            result.update(flatten(v, name))
        elif not isinstance(v, list):
            result[name] = v
    return result


def compare(rows: list[Json]) -> Json:
    test = [
        r
        for r in rows
        if r["split"] in ("test", "heldout")
        and r["variant"] == "full"
        and "eligible" in r["metrics"]["chains"]
    ]
    candidates = sorted({r["candidate"] for r in test})
    groups = {c: {(r["dataset"], r["sequence"]): r for r in test if r["candidate"] == c} for c in candidates}
    paired = {}
    for a, b in combinations(candidates, 2):
        keys = sorted(
            k
            for k in groups[a].keys() & groups[b].keys()
            if groups[a][k]["metrics"]["chains"]["eligible"] and groups[b][k]["metrics"]["chains"]["eligible"]
        )
        if not keys:
            continue
        diffs = [
            groups[a][k]["metrics"]["chains"]["accuracy"] - groups[b][k]["metrics"]["chains"]["accuracy"]
            for k in keys
        ]
        denominator = np.array([groups[a][k]["metrics"]["chains"]["eligible"] for k in keys])
        if any(groups[b][k]["metrics"]["chains"]["eligible"] != n for k, n in zip(keys, denominator)):
            raise ValueError("Paired candidates have different ground truth transfer counts")
        correct_delta = np.array(
            [
                groups[a][k]["metrics"]["chains"]["correct"] - groups[b][k]["metrics"]["chains"]["correct"]
                for k in keys
            ]
        )
        ci = None
        if len(keys) > 1:
            draw = np.random.default_rng(2026).integers(0, len(keys), (5000, len(keys)))
            ci = np.percentile(
                correct_delta[draw].sum(axis=1) / denominator[draw].sum(axis=1), [2.5, 97.5]
            ).tolist()
        paired[a + " minus " + b] = {
            "sessions": len(keys),
            "mean_session_difference": float(np.mean(diffs)),
            "pooled_accuracy_difference": float(correct_delta.sum() / denominator.sum()),
            "95pct_paired_bootstrap": ci,
        }
    if any(not r.get("profile") for r in test):
        return {
            "paired_comparisons": paired,
            "default": None,
            "reason": "A held-out candidate is missing its hardware profile",
        }
    if test and (
        len(candidates) < 2
        or any(
            sum(r["metrics"]["chains"]["eligible"] > 0 for r in sessions.values()) < 2
            for sessions in groups.values()
        )
    ):
        return {
            "paired_comparisons": paired,
            "default": None,
            "reason": "A comparison needs at least two candidates and two held-out sessions with verifiable transfers per candidate",
        }
    eligible = [
        c
        for c in candidates
        if all(
            r.get("profile", {}).get("under_4_5_GB") and "4060" in r["profile"]["gpu"]
            for r in groups[c].values()
        )
    ]
    if not eligible:
        return {
            "paired_comparisons": paired,
            "default": None,
            "reason": "Requires held-out custody sessions and a passing RTX 4060 profile",
        }
    if any(set(groups[c]) != set(groups[eligible[0]]) for c in candidates):
        return {"paired_comparisons": paired, "default": None, "reason": "Candidate session coverage differs"}

    def custody(c: str) -> float:
        metrics = [r["metrics"]["chains"] for r in groups[c].values()]
        return sum(m["correct"] for m in metrics) / sum(m["eligible"] for m in metrics)

    leader = max(eligible, key=custody)
    ties = [leader]
    for c in eligible:
        if c == leader:
            continue
        a, b = sorted([leader, c])
        interval = paired[a + " minus " + b]["95pct_paired_bootstrap"]
        if interval is None or interval[0] <= 0 <= interval[1]:
            ties.append(c)

    def tiebreak(c: str) -> tuple:
        rs = list(groups[c].values())
        idf = [r["metrics"]["global"]["IDF1"] for r in rs if "IDF1" in r["metrics"]["global"]]
        return (
            sum(r["metrics"]["chains"]["false_confirmed_on_negatives"] for r in rs),
            -np.mean(idf) if idf else 0,
            np.mean([rep["tracker_p95_ms"] for r in rs for rep in r["profile"]["repetitions"]]),
        )

    return {
        "paired_comparisons": paired,
        "custody_tie": ties,
        "default": min(ties, key=tiebreak),
        "eligible": eligible,
        "reason": "Held-out transfer accuracy, then false confirmations, person IDF1 and latency",
    }


def report(path: Path, records: list[Json]) -> None:
    decision = compare(records)

    groups = defaultdict(list)
    for r in records:
        groups[r["dataset"], r["split"], r["candidate"], r["variant"]].append(r)
    datasets = []
    for (dataset, split, candidate, variant), rs in groups.items():
        summary = {
            "dataset": dataset,
            "split": split,
            "candidate": candidate,
            "variant": variant,
            "sequences": len(rs),
        }
        local_scores = [flatten(r["metrics"]["local"]) for r in rs]
        summary["local_sequence_macro"] = {
            key: float(np.mean([s[key] for s in local_scores if key in s]))
            for key in sorted(set.union(*(set(s) for s in local_scores)))
            if key.endswith((".HOTA", ".MOTA", ".IDF1")) and "/" not in key
        }
        chains = [r["metrics"]["chains"] for r in rs if "eligible" in r["metrics"]["chains"]]
        if chains:
            total = sum(c["eligible"] for c in chains)
            summary["custody"] = {
                "correct": sum(c["correct"] for c in chains),
                "eligible": total,
                "accuracy": sum(c["correct"] for c in chains) / total if total else None,
            }
        ids = [r["metrics"]["global"] for r in rs if "IDTP" in r["metrics"]["global"]]
        if ids:
            tp, fp, fn = (sum(s[key] for s in ids) for key in ("IDTP", "IDFP", "IDFN"))
            summary["global_IDF1"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        if any("tao" in r["metrics"] for r in rs):
            from .tao_eval import aggregate_tao

            summary["tao"] = aggregate_tao(path, rs)
        datasets.append(summary)
    save(path / "results.json", {"runs": records, "datasets": datasets, "selection": decision})
    rows = []
    for r in records:
        row = flatten({k: v for k, v in r.items() if k not in ("provenance", "profile")})
        if "profile" in r:
            reps = r["profile"]["repetitions"]
            row["uncached_fps_median"] = float(np.median([a["aggregate_fps"] for a in reps]))
            row["peak_gpu_GB"] = max(a["peak_gpu_bytes"] for a in reps) / 1e9
            row["sustains_rate"] = r["profile"]["sustains_rate"]
        rows.append(row)
    if not rows:
        raise ValueError("No evaluated runs available")
    with atomic(path / "results.csv") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set.union(*(set(r) for r in rows))))
        writer.writeheader()
        writer.writerows(rows)
    with atomic(path / "comparison.md") as f:
        f.write("# Multi-camera tracking benchmark\n\n")
        f.write(
            "| Dataset / sequence | Split | Tracker | Variant | Person HOTA | Global IDF1 | TAO AP50 | Pickup F1 | Anchor recovery | Custody | False transfers | Raw FPS | Peak GB |\n"
        )
        f.write("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r, row in zip(records, rows):
            m = r["metrics"]
            chains = m["chains"]
            fraction = f"{chains['correct']}/{chains['eligible']}" if chains.get("eligible") else "N/A"

            def fmt(value: float | None) -> str:
                return f"{value:.3f}" if value is not None else "N/A"

            f.write(
                f"| {r['dataset']} / {r['sequence']} | {r['split']} | {r['candidate']} | {r['variant']} | "
                f"{fmt(m['local'].get('person', {}).get('HOTA'))} | {fmt(m['global'].get('IDF1'))} | "
                f"{fmt(m.get('tao', {}).get('AP50'))} | {fmt(m['events'].get('PICKED_UP', {}).get('F1'))} | "
                f"{fmt(m['anchors'].get('rate'))} | {fraction} | {chains.get('false_confirmed_on_negatives', 'N/A')} | "
                f"{fmt(row.get('uncached_fps_median'))} | {fmt(row.get('peak_gpu_GB'))} |\n"
            )
        f.write(
            "\n"
            + (f"Operational default **{decision['default']}**. " if decision["default"] else "")
            + decision["reason"]
            + ".\n"
        )
        f.write(
            "\nFixture scores verify software behavior. Per-class scores, counts, profile repetitions and evidence are in results.json and the run directories.\n"
        )
