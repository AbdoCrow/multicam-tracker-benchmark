# Multi-Camera Online Tracking Benchmark (`TRacker`)

Reproducible, **strictly causal (online streaming)** evaluation comparing BoxMOT implementations of **BoT-SORT**, **Deep OC-SORT** (with OC-SORT for motion-only objects), and **ByteTrack** on identical detections, followed by causal cross-camera person Re-ID (`GlobalMatcher`) and online object custody (`Memory`). Every decision at timestamp `t` uses only frames `≤ t` (zero future lookahead), matching a live deployed multi-camera platform.

Latest verified online benchmark summary: **[final_run.md](final_run.md)**.

## Setup

Use 64-bit Python 3.12. Install a CUDA-enabled PyTorch/torchvision pair first for RTX 4060 GPU profiling:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Fetch the pinned perception weights (`YOLO26s-seg`, `YOLO26s`, `YOLO26n-pose`, `OSNet x1.0 MSMT17`, `DINOv2 ViT-S/14`) and optional `YOLO26m-seg`:

```powershell
.\.venv\Scripts\python.exe scripts/fetch_assets.py models
.\.venv\Scripts\python.exe scripts/fetch_assets.py medium-detector
```

## Reproducing the Online Evaluation (`final_run.md`)

### 1. Synthetic Two-Camera Handoff Fixture & Online Ablations
Runs all 3 trackers × 5 variants (`full`, `no_topology`, `no_anchors`, `unmasked`, `no_custody`) on a deterministic two-camera handoff sequence:

```powershell
.\.venv\Scripts\python.exe scripts/run_benchmark.py --render
```

### 2. Real Multi-Camera Carry Suite (WILDTRACK Calibrated + BEHAVE)
Prepare the 6 real multi-camera carry excerpts from original releases (`scripts/prepare_wildtrack_examples.py`, `scripts/prepare_behave_examples.py`), then run the deployed strictly causal online configuration (`--reid-confirmation multiframe --bag-track-confidence 0.25`):

```powershell
$manifests = @(
    'data/real-carry/black-gear-bag/manifest-calibrated.json',
    'data/real-carry/overlapping-backpack/manifest-calibrated.json',
    'data/real-carry/red-backpack/manifest-calibrated.json',
    'data/real-carry/Date01_Sub01_backpack_back/manifest.json',
    'data/real-carry/Date01_Sub01_backpack_hand/manifest.json',
    'data/real-carry/Date01_Sub01_suitcase_lift/manifest.json'
)
$inputs = foreach ($m in $manifests) { '--dataset'; (Resolve-Path $m).Path }
.\.venv\Scripts\python.exe scripts/run_benchmark.py @inputs --variant full --reid-confirmation multiframe --bag-track-confidence 0.25 --output runs/online-deployed
.\.venv\Scripts\python.exe scripts/review_carry_examples.py --data data/real-carry --output runs/online-deployed
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset data/real-carry/Date01_Sub01_backpack_hand/manifest.json --variant full --reid-confirmation multiframe --bag-track-confidence 0.25 --output runs/online-deployed --stage profile
.\.venv\Scripts\python.exe scripts/run_benchmark.py @inputs --variant full --reid-confirmation multiframe --bag-track-confidence 0.25 --output runs/online-deployed --stage report
```

To run the baseline entry-only comparison, detector capacity check (`YOLO26s-seg` vs. `YOLO26m-seg`), bag confidence threshold ablation (`default` vs. `0.25`), and causal entry vs. multiframe Re-ID replay:

```powershell
$recordings = Get-ChildItem data/real-carry/*/manifest.json
$baseInputs = foreach ($r in $recordings) { '--dataset'; $r.FullName }
.\.venv\Scripts\python.exe scripts/run_benchmark.py @baseInputs --variant full --output runs/real-carry
.\.venv\Scripts\python.exe scripts/check_bag_tracking.py --output runs/real-carry
.\.venv\Scripts\python.exe scripts/check_person_reid.py --output runs/real-carry --dest runs/real-carry/reid-multiframe --render
.\.venv\Scripts\python.exe scripts/check_carry_detector.py --models configs/models.yaml --output runs/real-carry/detector-small-cpu.json
.\.venv\Scripts\python.exe scripts/check_carry_detector.py --models configs/models-medium.yaml --output runs/real-carry/detector-medium-cpu.json
```

### 3. Public MEVA & TAO Dense Pilots + RTX 4060 Live Hardware Profiles

```powershell
.\.venv\Scripts\python.exe scripts/fetch_assets.py meva-pilot
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset data/meva-pilot/manifest.json --output runs/meva-pilot
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset data/meva-pilot/manifest.json --output runs/meva-pilot --stage profile
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset data/meva-pilot/manifest.json --output runs/meva-pilot --stage report

.\.venv\Scripts\python.exe scripts/fetch_assets.py tao-pilot
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset data/tao-pilot/dense/manifest.json --output runs/tao-dense
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset data/tao-pilot/dense/manifest.json --output runs/tao-dense --stage profile
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset data/tao-pilot/dense/manifest.json --output runs/tao-dense --stage report
```

### 4. Custom Staged / MMPTrack / MEVA / TAO Datasets
Copy an example spec from `configs/datasets/` and run:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_dataset.py configs/datasets/staged.example.yaml --output data/team/session01
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset data/team/session01/manifest.json --stage validate
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset data/team/session01/manifest.json --output runs/team --render
```

See [docs/recording.md](docs/recording.md) for the held-out custody collection and annotation protocol.

## Pipeline Stages

| Stage | Description |
|---|---|
| `validate` | Verifies media paths, synchronized timing, topology edges, homographies, and declared annotation coverage. |
| `cache` | Content-addressed JSONL cache of sampled YOLO26 detections, segmentation masks, pose keypoints, and OSNet person embeddings. |
| `track` | Per-camera class-aware BoxMOT tracking (`botsort`, `deepocsort`, `bytetrack`) with configurable `--bag-track-confidence`. |
| `associate` | Causal online `GlobalMatcher` (`entry` or `multiframe` confirmation) + `Memory` custody graph (JSON & Neo4j Cypher). |
| `evaluate` | TrackEval HOTA/DetA/AssA, IDF1, CLEAR (MOTA/IDSW/Frag), Global IDF1, handoffs, retrieval, events, anchor recovery, custody chains, and TAO AP50. |
| `profile` | Uncached live GPU video inference (1 warmup + 3 timed repeats): median FPS, tracker p50/p95 ms, NVML peak VRAM (4.5 GB budget). |
| `report` | Generates `comparison.md`, `results.csv`, `results.json`, paired bootstrap statistics, and optional `--render` videos. |
