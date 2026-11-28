# Final Verified Online Streaming Evaluation Run (`TRacker`)

- **Run Date:** 2026-11-28
- **Evaluation Policy:** **Strictly causal online streaming only** — every prediction at timestamp `t` uses only frames `≤ t` (no future lookahead, no bidirectional offline trajectory stitching, no whole-video post-hoc object linking), matching the real deployed multi-camera platform.
- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA FP16)
- **Software Verification:** `pytest -q` — **42 passed, 0 failed** (cleaned online benchmark suite, including 3 regression tests for the evaluation bugs fixed during audit)
- **Scope:** Full online `TRacker` benchmark suite (`e:\KOLYA\GP\TRacker`)

---

## 1. Evaluation Audit, Bug Fixes & Cleanup

### Verified Bugs Found and Fixed
1. **`tracker_benchmark/evaluation.py` (`evaluation_data`) — Out-of-window detections in TrackEval denominator:**
   Filtered both `gt` and `pred` to `set(keys)` before computing `g_ids`, `p_ids`, `num_gt_dets`, and `num_tracker_dets` so out-of-window rows can never silently inflate `IDFN`/`IDFP`.
2. **`tracker_benchmark/evaluation.py` (`evaluate`, `chains`) — Pickup endpoint missed in negative & ambiguous interval checks:**
   Updated `false_confirmed_on_negatives` and `ambiguous_abstentions` to check **both** `pickup` and `placement` endpoints of every transfer (previously only `placement` was checked, missing false pickups on the source camera).
3. **`tracker_benchmark/evaluation.py` (`evaluate`, `retrieval`) — Missing `score` fallback:**
   Changed `d.get("quality", 0) >= 0.55` to `d.get("quality", d.get("score", 0)) >= 0.55` to stay consistent with `association.py` and `retrieval.py`.
4. **`scripts/check_person_reid.py` — Zero-denominator guard:**
   Added a safe zero-denominator guard for empty or zero-pair cross-camera Re-ID slices.

### Non-Evaluation & Obsolete Offline Code Removed
- Removed document/figure scripts (`scripts/build_combined_literature_review.py`, `scripts/make_review_figures.py`), stray `.runtime/` scratch scripts/logs, and unused duplicate library copies.
- Removed obsolete non-causal offline / Object Studio modules, scripts, tests, and previous offline experiment outputs so the repository contains only the reproducible strictly causal online benchmark.

---

## 2. Synthetic Two-Camera Handoff Fixture & Online Ablations

Source: `runs/comparison.md` (`data/synthetic/manifest.json`, strictly causal `ClassAwareTracker` + online `GlobalMatcher` + online `Memory`, 3 trackers × 5 variants = 15 runs).

| Tracker | Variant | Person HOTA | Global IDF1 | Pickup F1 | Anchor Recovery | Custody | False Transfers |
|---|---|---:|---:|---:|---:|---:|---:|
| BoT-SORT | `full` | 0.983 | 0.993 | 1.000 | 1.000 | 1/1 | 0 |
| BoT-SORT | `no_topology` | 0.983 | 0.993 | 1.000 | 1.000 | 1/1 | 0 |
| BoT-SORT | `no_anchors` | 0.983 | 0.993 | 1.000 | 0.000 | 1/1 | 0 |
| BoT-SORT | `unmasked` | 0.983 | 0.993 | 1.000 | 1.000 | 1/1 | 0 |
| BoT-SORT | `no_custody` | 0.983 | 0.993 | 0.000 | 1.000 | 0/1 | 0 |
| Deep OC-SORT | `full` | 0.962 | 0.980 | 1.000 | 1.000 | 1/1 | 0 |
| Deep OC-SORT | `no_topology` | 0.962 | 0.980 | 1.000 | 1.000 | 1/1 | 0 |
| Deep OC-SORT | `no_anchors` | 0.962 | 0.980 | 1.000 | 0.000 | 1/1 | 0 |
| Deep OC-SORT | `unmasked` | 0.962 | 0.980 | 1.000 | 1.000 | 1/1 | 0 |
| Deep OC-SORT | `no_custody` | 0.962 | 0.980 | 0.000 | 1.000 | 0/1 | 0 |
| ByteTrack | `full` | 0.983 | 0.993 | 1.000 | 1.000 | 1/1 | 0 |
| ByteTrack | `no_topology` | 0.983 | 0.993 | 1.000 | 1.000 | 1/1 | 0 |
| ByteTrack | `no_anchors` | 0.983 | 0.993 | 1.000 | 0.000 | 1/1 | 0 |
| ByteTrack | `unmasked` | 0.983 | 0.993 | 1.000 | 1.000 | 1/1 | 0 |
| ByteTrack | `no_custody` | 0.983 | 0.993 | 0.000 | 1.000 | 0/1 | 0 |

---

## 3. Deployed Online Multi-Camera Evaluation on Real Carry Footage (6 Recordings)

Sources: `runs/online-deployed/comparison.md`, `runs/online-deployed/results.json`, `runs/online-deployed/examples.md`, and `runs/real-carry/reid-multiframe/review.md`.

**Configuration:** Strictly causal `scripts/run_benchmark.py --variant full --reid-confirmation multiframe --bag-track-confidence 0.25` using calibrated WILDTRACK manifests (`C1/C4/C7`, 2 FPS) and BEHAVE manifests (`k1/k2`, 10 FPS) on shared frozen `YOLO26s-seg` + `YOLO26n-pose` + `OSNet` observations.

### 3.1 Per-Sequence Online Tracking & Cross-Camera Person Re-ID

| Dataset / Sequence | Tracker | Person HOTA (DetA / AssA) | IDSW | Objects HOTA | Global IDF1 (Entry → Multiframe) | Paired Carrier Same ID (Entry → Multiframe) | Conflicts |
|---|---|---:|---:|---:|---:|---:|---:|
| WILDTRACK / `black-gear-bag` | BoT-SORT | 0.497 (0.372 / 0.674) | 5 | N/A | 0.595 → 0.595 | No overlap | 0 |
| WILDTRACK / `black-gear-bag` | Deep OC-SORT | 0.485 (0.345 / 0.690) | 3 | N/A | 0.578 → 0.578 | No overlap | 0 |
| WILDTRACK / `black-gear-bag` | ByteTrack | **0.510** (0.379 / 0.695) | 3 | N/A | 0.598 → **0.598** | No overlap | 0 |
| WILDTRACK / `overlapping-backpack` | BoT-SORT | 0.289 (0.152 / 0.557) | 4 | N/A | 0.299 → 0.299 | 0/2 → 0/2 | 0 |
| WILDTRACK / `overlapping-backpack` | Deep OC-SORT | 0.295 (0.166 / 0.532) | 6 | N/A | 0.315 → **0.315** | 0/2 → 0/2 | 0 |
| WILDTRACK / `overlapping-backpack` | ByteTrack | **0.302** (0.167 / 0.561) | 7 | N/A | 0.309 → 0.309 | 0/2 → 0/2 | 0 |
| WILDTRACK / `red-backpack` | BoT-SORT | 0.376 (0.266 / 0.542) | 14 | N/A | 0.424 → 0.437 | No overlap | 0 |
| WILDTRACK / `red-backpack` | Deep OC-SORT | 0.358 (0.266 / 0.490) | 11 | N/A | 0.439 → 0.443 | No overlap | 0 |
| WILDTRACK / `red-backpack` | ByteTrack | **0.407** (0.310 / 0.544) | 15 | N/A | 0.465 → **0.501** | No overlap | 0 |
| BEHAVE / `backpack_back` | BoT-SORT | 0.915 (0.914 / 0.916) | 0 | 0.165 | 0.500 → 0.857 | 0/14 → 10/14 | 0 |
| BEHAVE / `backpack_back` | Deep OC-SORT | **0.960** (0.958 / 0.961) | 0 | 0.195 | 0.500 → 0.857 | 0/14 → 10/14 | 0 |
| BEHAVE / `backpack_back` | ByteTrack | 0.853 (0.852 / 0.854) | 0 | **0.251** | 0.500 → 0.857 | 0/14 → 10/14 | 0 |
| BEHAVE / `backpack_hand` | BoT-SORT | 0.921 (0.917 / 0.925) | 0 | 0.152 | 0.500 → **0.971** | 0/17 → 16/17 | 0 |
| BEHAVE / `backpack_hand` | Deep OC-SORT | **0.936** (0.936 / 0.937) | 0 | 0.231 | 0.500 → **0.971** | 0/17 → 16/17 | 0 |
| BEHAVE / `backpack_hand` | ByteTrack | 0.775 (0.773 / 0.776) | 0 | **0.240** | 0.500 → 0.941 | 0/17 → 15/17 | 0 |
| BEHAVE / `suitcase_lift` | BoT-SORT | 0.891 (0.890 / 0.892) | 0 | 0.334 | 0.500 → **0.967** | 0/15 → 14/15 | 0 |
| BEHAVE / `suitcase_lift` | Deep OC-SORT | **0.910** (0.909 / 0.911) | 0 | **0.398** | 0.500 → **0.967** | 0/15 → 14/15 | 0 |
| BEHAVE / `suitcase_lift` | ByteTrack | 0.844 (0.842 / 0.846) | 0 | 0.381 | 0.500 → **0.967** | 0/15 → 14/15 | 0 |

### 3.2 Pooled Online Dataset Summaries

| Dataset | Tracker | Local Person HOTA | Local Person IDF1 | Local Objects HOTA | Local Objects IDF1 | Online Global IDF1 (Entry → Multiframe) | Conflicts |
|---|---|---:|---:|---:|---:|---:|---:|
| WILDTRACK (2 FPS, 3 clips) | BoT-SORT | 0.387 | 0.474 | N/A | N/A | 0.442 → 0.447 | 0 |
| WILDTRACK (2 FPS, 3 clips) | Deep OC-SORT | 0.379 | 0.478 | N/A | N/A | 0.449 → 0.451 | 0 |
| WILDTRACK (2 FPS, 3 clips) | ByteTrack | **0.407** | **0.499** | N/A | N/A | 0.464 → **0.478** | 0 |
| BEHAVE (10 FPS, 3 clips) | BoT-SORT | 0.909 | **1.000** | 0.217 | 0.301 | 0.500 → **0.935** (40/46) | 0 |
| BEHAVE (10 FPS, 3 clips) | Deep OC-SORT | **0.935** | **1.000** | 0.275 | 0.306 | 0.500 → **0.935** (40/46) | 0 |
| BEHAVE (10 FPS, 3 clips) | ByteTrack | 0.824 | 0.990 | **0.291** | **0.331** | 0.500 → 0.924 (39/46) | 0 |

---

## 4. Online Detector–Tracker Coupling (Capacity & Bag Confidence Threshold)

Sources: `runs/real-carry/bag-threshold-check.json`, `runs/real-carry/detector-small-cpu.json`, `runs/real-carry/detector-medium-cpu.json`, and `runs/online-deployed/examples.md`.

### 4.1 Detector Capacity on the 104 Marked Real Frames (CPU FP32, `conf >= 0.05`, `IoU >= 0.50`)
- **`YOLO26s-seg`:** WILDTRACK bags `10/12`, BEHAVE bags `75/92` (`85/104` total); persons `104/104` (`100%`).
- **`YOLO26m-seg`:** WILDTRACK bags `11/12`, BEHAVE bags `81/92` (`92/104` total, **+7 bags**); persons `104/104` (`100%`).

### 4.2 Online Bag Tracking Threshold (`default` vs. `0.25`) Across BoxMOT Trackers

| Dataset | Tracker | Marked Bags Tracked (Default) | Marked Bags Tracked (`0.25`) | Additional Bag Boxes (Default → `0.25`) | Paired Both-View Bag Matches (Default → `0.25`) |
|---|---|---:|---:|---:|---:|
| WILDTRACK (12 frames) | BoT-SORT | 0 / 12 | 3 / 12 | 10 → 47 | — |
| WILDTRACK (12 frames) | Deep OC-SORT | 0 / 12 | **5 / 12** | 8 → 51 | — |
| WILDTRACK (12 frames) | ByteTrack | 0 / 12 | 3 / 12 | 10 → 53 | — |
| BEHAVE (92 frames) | BoT-SORT | 30 / 92 | 37 / 92 | 1 → 1 | 5/46 → 8/46 |
| BEHAVE (92 frames) | Deep OC-SORT | 25 / 92 | 54 / 92 | 2 → 4 | 5/46 → 14/46 |
| BEHAVE (92 frames) | ByteTrack | 44 / 92 | **64 / 92** | 5 → 10 | 9/46 → **17/46** |

### 4.3 Online Cross-Camera Object Continuity Finding (`Memory` Custody Gap)
Under strictly causal online execution (`runs/online-deployed/examples.md`), `GlobalMatcher` unified **40/46** paired BEHAVE carrier views (BoT-SORT & Deep OC-SORT) and **39/46** (ByteTrack) with `0` conflicts, and lowering the bag threshold to `0.25` boosted simultaneous both-view bag tracking up to **17/46** frames (ByteTrack). However, strict online `Memory` (`custody.py`) still yielded **0/46** cross-camera same-object IDs on BEHAVE and **0/3** campus crossings because `custody.py` currently requires an observed in-view hand-keypoint pickup + coupled motion *before* camera handoff and exact class-name equality across views—whereas real bags often enter already carried, occlude hand keypoints, or flip between `backpack`, `handbag`, and `suitcase` labels across viewpoints. Closing this gap **causally** (using class-family grouping, online torso/co-motion carrier attachment, and online masked DINOv2 verification without future lookahead) is a concrete next milestone for the deployed platform.

---

## 5. Live Uncached RTX 4060 Online Hardware Profiles

Sources: `runs/online-deployed/results.json`, `runs/meva-pilot/results.json`, and `runs/tao-dense/results.json` (1 warmup + 3 timed passes of full uncached online pipeline: video decode + YOLO26s-seg + YOLO26n-pose + OSNet + BoxMOT + online `GlobalMatcher` + online `Memory`, CUDA FP16, `imgsz=640`).

| Benchmark | Tracker | Task Outcome | Median Raw FPS | Mean Tracker p95 (ms) | Peak GPU VRAM (GB) | Under 4.5 GB Budget |
|---|---|---|---:|---:|---:|---|
| BEHAVE `backpack_hand` (2 indoor cams, 10 FPS) | BoT-SORT | Person HOTA `0.921`, G-IDF1 `0.971` | 8.962 | 8.058 | **1.076** | Pass |
| BEHAVE `backpack_hand` (2 indoor cams, 10 FPS) | Deep OC-SORT | Person HOTA `0.936`, G-IDF1 `0.971` | 9.822 | 8.438 | 1.752 | Pass |
| BEHAVE `backpack_hand` (2 indoor cams, 10 FPS) | ByteTrack | Person HOTA `0.775`, Obj HOTA `0.240` | **9.907** | 15.556 | 1.348 | Pass |
| MEVA `school-pickup` (2 outdoor cams, 15 FPS) | BoT-SORT | Pickup F1 `0.000`* | 3.215 | 9.532 | 2.192 | Pass |
| MEVA `school-pickup` (2 outdoor cams, 15 FPS) | Deep OC-SORT | Pickup F1 `0.000`* | 3.208 | 8.917 | **1.331** | Pass |
| MEVA `school-pickup` (2 outdoor cams, 15 FPS) | ByteTrack | Pickup F1 `0.000`* | **5.183** | 12.672 | 1.776 | Pass |
| TAO `J7BOV` dense (1 cam, 9.88 FPS) | BoT-SORT | Track AP50 `0.000`† | 10.685 | 7.455 | 1.565 | Pass |
| TAO `J7BOV` dense (1 cam, 9.88 FPS) | Deep OC-SORT | Track AP50 `0.000`† | 10.470 | 6.811 | **1.163** | Pass |
| TAO `J7BOV` dense (1 cam, 9.88 FPS) | ByteTrack | Track AP50 `0.000`† | **11.523** | 13.891 | 1.747 | Pass |

*\*MEVA diagnostic: 0 configured non-person object classes detected in the 41-frame pickup window (`533` person detections).*  
*†TAO dense diagnostic: `laptop_computer` produced only 1–3 tracked boxes across the 32 annotated frames (tube IoU < 0.50).*  
*Note on excluded offline benchmarks: Non-causal offline benchmarks (`trajectory_reid.py` bidirectional pass and `compare_carried_objects.py` whole-video segment stitching) are deliberately excluded from this report because they access future frames unavailable in a live deployed multi-camera stream.*
