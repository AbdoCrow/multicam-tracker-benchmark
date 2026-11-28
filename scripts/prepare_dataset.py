import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracker_benchmark.datasets import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert staged/CVAT, MMPTrack, TAO, or MEVA ActEV data")
    parser.add_argument("spec", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.spec, args.output).resolve())
