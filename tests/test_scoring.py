import pytest

from tracker_benchmark.common import save
from tracker_benchmark.evaluation import evaluate
from tracker_benchmark.report import compare
from tracker_benchmark.runner import cache_frames
from tracker_benchmark.tao_eval import aggregate_tao, native_tao


def test_only_annotation_frames_enter_mot_denominator():
    gt = {"camera": "A", "frame": 0, "t": 0, "id": "item", "cls": "bottle", "bbox": [1, 1, 11, 11]}
    p = gt | {"local": "A-1", "global_id": "O1"}
    scores = evaluate(
        {"coverage": ["mot"]},
        {"tracks": [gt], "labeled_frames": [{"camera": "A", "frame": 0}]},
        [{"camera": "A", "frame": 0}, {"camera": "A", "frame": 1}],
        [p, p | {"frame": 1}],
        [],
        [],
        [],
        1.0,
    )
    assert scores["local"]["bottle"]["MOTA"] == 1


def test_replay_sampling_respects_original_indices_and_clock(tmp_path):
    replay = tmp_path / "frames.jsonl"
    from tracker_benchmark.common import write_lines

    write_lines(replay, ({"camera": "A", "frame": i, "t": 2 + i / 25, "detections": []} for i in range(25)))
    m = {"replay": replay.name, "cameras": [{"id": "A", "fps": 25}]}
    frames = list(cache_frames(tmp_path, m, {"settings": {"cmc": False}}, {}, 10))
    assert len(frames) == 10
    assert [r["frame"] for r in frames[:4]] == [0, 3, 5, 8]
    assert frames[0]["t"] == 2


def result(c, session, correct, eligible, false_transfers, latency=2.0):
    return {
        "candidate": c,
        "dataset": "team",
        "sequence": session,
        "split": "heldout",
        "variant": "full",
        "metrics": {
            "chains": {
                "eligible": eligible,
                "correct": correct,
                "accuracy": correct / eligible if eligible else None,
                "false_confirmed_on_negatives": false_transfers,
            },
            "global": {"IDF1": 0.8},
        },
        "profile": {"under_4_5_GB": True, "gpu": "RTX 4060", "repetitions": [{"tracker_p95_ms": latency}]},
    }


def test_selection_counts_negative_only_sessions_and_excludes_untimed_runs():
    rows = []
    for c in ["botsort", "deepocsort"]:
        rows += [
            result(c, "one", 8, 10, 0),
            result(c, "two", 6, 10, 0),
            result(c, "negatives", 0, 0, int(c == "botsort")),
        ]
    score = compare(rows)
    assert set(score["custody_tie"]) == {"botsort", "deepocsort"}
    assert score["default"] == "deepocsort"
    assert score["paired_comparisons"]["botsort minus deepocsort"]["95pct_paired_bootstrap"] == [0, 0]
    rows[0].pop("profile")
    assert compare(rows)["default"] is None


def test_selection_needs_multiple_held_out_sessions_and_comparable_candidates():
    rows = [result(c, "one", 8, 10, 0) for c in ("botsort", "deepocsort")]
    assert compare(rows)["default"] is None
    assert compare([rows[0], result("botsort", "two", 7, 10, 0)])["default"] is None


def test_federated_tao_aggregation_across_videos(tmp_path):
    records = []
    for vid in (1, 2):
        episode = tmp_path / str(vid)
        raw = {
            "videos": [
                {"id": vid, "name": str(vid), "neg_category_ids": [], "not_exhaustive_category_ids": []}
            ],
            "images": [{"id": vid, "video_id": vid, "frame_index": 0}],
            "categories": [{"id": 10, "name": "bottle"}],
            "tracks": [{"id": vid, "category_id": 10, "video_id": vid}],
            "annotations": [
                {
                    "id": vid,
                    "video_id": vid,
                    "image_id": vid,
                    "track_id": vid,
                    "category_id": 10,
                    "bbox": [0, 0, 10, 10],
                }
            ],
        }
        save(episode / "native.json", raw)
        pred = (
            [{"frame": 0, "local": "id/0", "cls": "bottle", "bbox": [0, 0, 10, 10], "score": 0.9}]
            if vid == 1
            else []
        )
        truth = {
            "tao": {
                "native": "native.json",
                "images": {"0": vid},
                "video_id": vid,
                "classes": {"10": "bottle"},
            }
        }
        scores = native_tao(episode, episode / "tao", truth, pred, {0})
        records.append({"artifacts": str(vid), "metrics": {"tao": scores}})
    scores = aggregate_tao(tmp_path, records)
    assert 0.50 < scores["AP50"] < 0.51
    assert scores["annotated_frames"] == 2


@pytest.mark.parametrize(
    "wrong_item,interrupted,score", [(True, False, 0), (False, False, 1), (False, True, 0)]
)
def test_transfer_requires_correct_item_and_uninterrupted_custody(wrong_item, interrupted, score):
    gt = [
        {"camera": "A", "frame": 0, "t": 0.0, "id": "p", "cls": "person", "bbox": [0, 0, 50, 50]},
        {"camera": "A", "frame": 0, "t": 0.0, "id": "x", "cls": "laptop", "bbox": [0, 50, 20, 60]},
        {"camera": "B", "frame": 0, "t": 3.0, "id": "p", "cls": "person", "bbox": [0, 0, 50, 50]},
        {"camera": "B", "frame": 0, "t": 3.0, "id": "x", "cls": "laptop", "bbox": [0, 50, 20, 60]},
        {"camera": "B", "frame": 0, "t": 3.0, "id": "y", "cls": "laptop", "bbox": [60, 50, 80, 60]},
    ]
    ids = ["P1", "O1", "P1"] + (["O2", "O1"] if wrong_item else ["O1", "O2"])
    rows = [g | {"local": str(i), "global_id": k} for i, (g, k) in enumerate(zip(gt, ids))]
    events = [
        {"camera": c, "type": kind, "start": t, "end": t, "person": "p", "object": "x"}
        for c, kind, t in (("A", "PICKED_UP", 0.0), ("B", "PLACED", 3.0))
    ]
    predictions = [
        e | {"person": "P1", "object": "O1", "frame": 0, "t": e["start"], "clip": {"camera": e["camera"]}}
        for e in events
    ]
    if interrupted:
        predictions.append(predictions[0] | {"type": "PLACED", "t": 1.0})
    truth = {
        "tracks": gt,
        "events": events,
        "chains": [
            {"source": "A", "destination": "B", "pickup": 0.0, "placement": 3.0, "person": "p", "object": "x"}
        ],
    }
    m = evaluate(
        {"coverage": ["chains"]},
        truth,
        [{"camera": "A", "frame": 0, "t": 0.0}, {"camera": "B", "frame": 0, "t": 3.0}],
        rows,
        predictions,
        [],
        [],
        1.0,
    )
    assert m["chains"]["correct"] == score


def test_evaluation_data_filters_rows_outside_keys():
    from tracker_benchmark.evaluation import evaluation_data

    gt = [
        {"camera": "A", "frame": 0, "id": "p1", "cls": "person", "bbox": [0, 0, 10, 10]},
        {"camera": "A", "frame": 1, "id": "p2", "cls": "person", "bbox": [0, 0, 10, 10]},
    ]
    pred = [
        {"camera": "A", "frame": 0, "global_id": "P1", "cls": "person", "bbox": [0, 0, 10, 10]},
        {"camera": "A", "frame": 2, "global_id": "P2", "cls": "person", "bbox": [0, 0, 10, 10]},
    ]
    data, _, _ = evaluation_data(gt, pred, [("A", 0)], "global_id")
    assert data["num_gt_dets"] == 1
    assert data["num_tracker_dets"] == 1
    assert data["num_gt_ids"] == 1
    assert data["num_tracker_ids"] == 1


def test_negative_and_ambiguous_intervals_check_pickup_and_placement():
    gt = [
        {"camera": "A", "frame": 0, "t": 0.5, "id": "p", "cls": "person", "bbox": [0, 0, 50, 50]},
        {"camera": "A", "frame": 0, "t": 0.5, "id": "x", "cls": "laptop", "bbox": [0, 50, 20, 60]},
        {"camera": "B", "frame": 0, "t": 3.0, "id": "p", "cls": "person", "bbox": [0, 0, 50, 50]},
        {"camera": "B", "frame": 0, "t": 3.0, "id": "x", "cls": "laptop", "bbox": [0, 50, 20, 60]},
    ]
    rows = [
        g | {"local": str(i), "global_id": "P1" if g["cls"] == "person" else "O1"}
        for i, g in enumerate(gt)
    ]
    preds = [
        {"camera": "A", "type": "PICKED_UP", "person": "P1", "object": "O1", "frame": 0, "t": 0.5, "clip": {}},
        {"camera": "B", "type": "PLACED", "person": "P1", "object": "O1", "frame": 0, "t": 3.0, "clip": {}},
    ]
    truth = {
        "tracks": gt,
        "events": [],
        "chains": [],
        "negative_intervals": [{"camera": "A", "start": 0.0, "end": 1.0}],
        "ambiguous_intervals": [{"camera": "A", "start": 0.0, "end": 1.0}],
    }
    m = evaluate(
        {"coverage": ["chains"]},
        truth,
        [{"camera": "A", "frame": 0, "t": 0.5}, {"camera": "B", "frame": 0, "t": 3.0}],
        rows,
        preds,
        [],
        [],
        1.0,
    )
    assert m["chains"]["false_confirmed_on_negatives"] == 1
    assert m["chains"]["ambiguous_abstentions"] == 0


def test_retrieval_falls_back_to_detection_score_without_quality():
    gt = [
        {"camera": "A", "frame": 0, "t": 0.0, "id": "p1", "cls": "person", "bbox": [0, 0, 20, 40]},
        {"camera": "B", "frame": 0, "t": 0.0, "id": "p1", "cls": "person", "bbox": [0, 0, 20, 40]},
    ]
    frames = [
        {"camera": "A", "frame": 0, "t": 0.0, "detections": [{"score": 0.9, "embedding": [1.0, 0.0]}]},
        {"camera": "B", "frame": 0, "t": 0.0, "detections": [{"score": 0.9, "embedding": [1.0, 0.0]}]},
    ]
    rows = [g | {"local": g["camera"], "global_id": "P1", "detection": 0} for g in gt]
    m = evaluate({"coverage": ["retrieval"]}, {"tracks": gt}, frames, rows, [], [], [], 1.0)
    assert m["retrieval"]["person"]["eligible"] == 2
    assert m["retrieval"]["person"]["rank1"] == 1.0

