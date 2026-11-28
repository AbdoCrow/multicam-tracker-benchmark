from pathlib import Path

import numpy as np
import pytest

from tracker_benchmark.association import GlobalMatcher
from tracker_benchmark.common import lines, load, save
from tracker_benchmark.custody import Memory
from tracker_benchmark.evaluation import evaluate
from tracker_benchmark.fixture import generate
from tracker_benchmark.media import validate
from tracker_benchmark.perception import Encoders
from tracker_benchmark.runner import run
from tracker_benchmark.trackers import ClassAwareTracker

ROOT = Path(__file__).resolve().parents[1]
CFG = load(ROOT / "configs/benchmark.yaml")
S = CFG["settings"]


def person(cam, t, local, vector, box=None):
    box = box or [0, 0, 40, 100]
    row = {
        "local": local,
        "frame": round(t * 10),
        "camera": cam,
        "t": t,
        "bbox": box,
        "cls": "person",
        "score": 1.0,
        "detection": 0,
    }
    det = {"bbox": box, "cls": "person", "score": 1.0, "quality": 1.0, "embedding": vector}
    return row, det


def observe(matcher, cam, t, people):
    rows, dets = [], []
    for i, (r, d) in enumerate(people):
        rows.append(r | {"detection": i})
        dets.append(d)
    return matcher.update({"camera": cam, "frame": round(t * 10), "t": t, "detections": dets}, rows)


def matcher(edges):
    return GlobalMatcher({"cameras": [{"id": "A"}, {"id": "B"}, {"id": "C"}], "edges": edges}, S, True)


def test_blind_overlap_and_impossible_travel():
    graph = matcher(
        [
            {"from": "A", "to": "B", "kind": "overlap"},
            {"from": "B", "to": "C", "kind": "blind", "min": 1.0, "max": 3.0},
        ]
    )
    a = observe(graph, "A", 0, [person("A", 0, "a", [1, 0])])["a"]
    assert observe(graph, "B", 0, [person("B", 0, "b", [1, 0])])["b"] == a
    assert observe(graph, "C", 0.1, [person("C", 0.1, "c", [1, 0])])["c"] != a
    assert observe(graph, "C", 2, [person("C", 2, "valid", [1, 0])])["valid"] == a


def test_competing_candidates_abstain_and_keep_local_ids():
    graph = matcher([{"from": "A", "to": "B", "kind": "blind", "min": 1.0, "max": 4.0}])
    a = observe(graph, "A", 0, [person("A", 0, "one", [1, 0]), person("A", 0, "two", [1, 0])])
    b = observe(graph, "B", 2, [person("B", 2, "next", [1, 0])])
    assert b["next"] not in a.values()
    record = graph.records[-1]
    assert record["decision"] == "possible" and len(record["candidates"]) == 2


def test_entry_with_initially_unusable_crop():
    g = matcher([{"from": "A", "to": "B", "kind": "blind", "min": 1, "max": 3}])
    a = observe(g, "A", 0, [person("A", 0, "a", [1, 0])])["a"]
    r, d = person("B", 1.5, "b", [1, 0])
    assert observe(g, "B", 1.5, [(r, d | {"quality": 0})])["b"] != a
    assert observe(g, "B", 1.6, [person("B", 1.6, "b", [1, 0])])["b"] == a


@pytest.mark.parametrize("ambiguous", [False, True])
def test_multiframe_reid_needs_time_and_a_distinct_candidate(ambiguous):
    graph = GlobalMatcher(
        {"cameras": [{"id": "A"}, {"id": "B"}], "edges": [{"from": "A", "to": "B", "kind": "overlap"}]},
        S | {"reid_confirmation": "multiframe"},
        True,
    )
    decisions = []
    for t in (0.0, 0.1, 0.2, 0.4):
        source = [person("A", t, "a", [1.0, 0.0])]
        if ambiguous:
            source.append(person("A", t, "other", [1.0, 0.0]))
        gid = observe(graph, "A", t, source)["a"]
        decisions.append(
            observe(graph, "B", t, [person("B", t, "b", [0.78, np.sqrt(1 - 0.78**2)])])["b"] == gid
        )
    assert decisions == [False, False, False, not ambiguous]
    if not ambiguous:
        assert len(graph.records[-1]["scores"]) == 3


def test_retry_with_no_cross_camera_candidate_preserves_provisional_id():
    g = matcher([])
    row, det = person("A", 0, "a", [1.0, 0.0])
    first = observe(g, "A", 0, [(row, det | {"quality": 0.0})])["a"]
    assert observe(g, "A", 0.5, [person("A", 0.5, "a", [1.0, 0.0])])["a"] == first


def test_blind_retry_needs_strong_appearance_when_source_is_stale():
    graph = GlobalMatcher(
        {
            "cameras": [{"id": "A"}, {"id": "B"}],
            "edges": [{"from": "A", "to": "B", "kind": "blind", "min": 1, "max": 4}],
        },
        S | {"reid_confirmation": "multiframe"},
        True,
    )
    source = observe(graph, "A", 0, [person("A", 0, "a", [1.0, 0.0])])["a"]
    for t in (1.0, 1.5, 2.0, 2.5):
        assert observe(graph, "B", t, [person("B", t, "b", [0.78, np.sqrt(1 - 0.78**2)])])["b"] != source


def test_synchronized_ground_plane_gate():
    g = matcher([{"from": "A", "to": "B", "kind": "overlap"}])
    for c in g.cameras.values():
        c["homography"] = np.eye(3).tolist()
    a = observe(g, "A", 0, [person("A", 0, "a", [1, 0])])["a"]
    assert observe(g, "B", 0, [person("B", 0, "b", [1, 0], [80, 0, 120, 100])])["b"] != a


@pytest.mark.parametrize("candidate", ["botsort", "deepocsort", "bytetrack"])
def test_real_trackers_age_on_empty_frames(candidate):
    tracker = ClassAwareTracker(candidate, ["laptop"], {"A": 5}, S, "session")
    det = {"cls": "laptop", "bbox": [10, 10, 30, 30], "score": 0.99}

    def step(i, visible):
        return tracker.update(
            {
                "camera": "A",
                "frame": i,
                "t": i / 5,
                "height": 64,
                "width": 64,
                "detections": [det] if visible else [],
            }
        )

    first = step(0, True)[0]["local"]
    for i in range(1, 10):
        step(i, False)
    later = []
    for i in range(10, 16):
        later.extend(step(i, True))
    assert later and all(r["local"] != first for r in later)


@pytest.mark.parametrize("candidate", ["botsort", "deepocsort", "bytetrack"])
def test_bag_threshold_only_changes_bag_tracks(candidate):
    classes = ["backpack", "laptop"]
    frame = {
        "camera": "A",
        "frame": 0,
        "t": 0,
        "width": 128,
        "height": 128,
        "detections": [{"bbox": [8, 10, 35, 67], "cls": cls, "score": 0.45} for cls in classes],
    }
    default = ClassAwareTracker(candidate, classes, {"A": 5}, S, "scene")
    trial = ClassAwareTracker(candidate, classes, {"A": 5}, S | {"bag_track_confidence": 0.25}, "scene")
    assert not default.update(frame)
    assert [r["cls"] for r in trial.update(frame)] == ["backpack"]


def test_global_assignment_spans_cameras_and_perfect_scores():
    gt = [
        {"camera": cam, "frame": 0, "t": i, "cls": "person", "id": "p", "bbox": [0, 0, 20, 30]}
        for i, cam in enumerate(["A", "B"])
    ]
    rows = [g | {"local": g["camera"] + "/1", "global_id": "one"} for g in gt]
    frames = [{"camera": g["camera"], "frame": 0} for g in gt]
    m = {"coverage": ["global", "mot"]}

    def score(rs):
        return evaluate(m, {"tracks": gt}, frames, rs, [], [], [], 1.5)

    perfect = score(rows)
    assert perfect["local"]["person"]["HOTA"] == 1
    assert perfect["global"]["IDF1"] == 1
    split = score([rows[0], rows[1] | {"global_id": "other"}])
    assert split["local"]["person"]["IDF1"] == 1
    assert split["global"]["IDF1"] == 0.5
    assert split["chains"]["value"] is None


def test_camera_pair_supporting_both_routes_is_reported_consistently():
    gt = [
        {"camera": cam, "frame": i, "t": float(i), "id": "actor", "cls": "person", "bbox": [0, 0, 20, 40]}
        for i, cam in enumerate(["A", "B"])
    ]
    rows = [g | {"global_id": "P1", "local": g["camera"]} for g in gt]
    edges = [
        {"from": "A", "to": "B", "kind": "overlap"},
        {"from": "A", "to": "B", "kind": "blind", "min": 0.5, "max": 2.0},
    ]
    for order in (edges, list(reversed(edges))):
        metrics = evaluate(
            {"coverage": ["global"], "edges": order},
            {"tracks": gt},
            gt,
            rows,
            [],
            [rows[1] | {"decision": "merge"}],
            [],
            1.5,
        )
        assert metrics["handoffs"]["by_topology"]["mixed"]["tp"] == 1


def test_meva_events_one_to_one_inside_annotated_intervals():
    truth = {
        "events": [{"type": "PICKED_UP", "camera": "A", "start": 2, "end": 3, "interval": True}],
        "event_windows": [{"camera": "A", "start": 0, "end": 4}],
    }
    actual = [{"type": "PICKED_UP", "camera": "A", "t": t} for t in (1.99, 2.1, 2.4, 10)]
    result = evaluate({"coverage": ["events"]}, truth, [], [], actual, [], [], 1.5)["events"]["PICKED_UP"]
    assert (result["tp"], result["predicted"], result["eligible"]) == (1, 3, 1)


def test_full_suite_replay_and_ablations(tmp_path):
    m = generate(tmp_path / "fixture")
    cfg = CFG | {
        "output": str(tmp_path / "out"),
        "models": str(ROOT / "configs/models.yaml"),
        "datasets": [str(m)],
    }
    config = tmp_path / "run.json"
    save(config, cfg)
    result = run(config, render_video=True)
    assert len(result) == 15
    for r in result:
        s = r["metrics"]
        assert s["chains"]["correct"] == int(r["variant"] != "no_custody")
        if r["variant"] == "full":
            assert s["anchors"]["correct"] == 1
            assert s["handoffs"]["by_topology"]["blind"]["tp"] == 1
            assert s["global"]["IDF1"] > 0.9
            assert s["fixed_gallery"]["masked"]["records"] == s["fixed_gallery"]["unmasked"]["records"]
            assert (tmp_path / "out" / r["artifacts"] / "evidence.mp4").stat().st_size > 1000
            clips = load(tmp_path / "out" / r["artifacts"] / "evidence-index.json")
            assert clips and all((tmp_path / "out" / r["artifacts"] / e["file"]).is_file() for e in clips)
        if r["variant"] == "no_anchors":
            assert s["anchors"]["correct"] == 0
    assert load(tmp_path / "out/results.json")["selection"]["default"] is None
    assert (tmp_path / "out/synthetic/handoff/comparison.mp4").stat().st_size > 1000
    assert run(config, stage="report") == result
    r = next(r for r in result if r["variant"] == "full")
    folder = tmp_path / "out" / r["artifacts"]
    ev = load(folder / "events.json")
    for e in ev:
        if e["type"] == "PLACED":
            e["person"] = "wrong"
    scores = evaluate(
        {"coverage": ["chains"]},
        load(m.parent / "truth.json"),
        list(lines(m.parent / "observations.jsonl")),
        list(lines(folder / "tracks.jsonl")),
        ev,
        [],
        [],
        1.5,
    )
    assert scores["chains"]["correct"] == 0


def test_invalid_coverage_is_reported(tmp_path):
    path = generate(tmp_path / "data")
    truth = load(path.parent / "truth.json")
    truth.pop("chains")
    save(path.parent / "truth.json", truth)
    with pytest.raises(ValueError, match="chains"):
        validate(path)


def test_stationary_occlusion_reach_and_inferred_concealment():
    m = {"cameras": [{"id": "A"}], "edges": []}
    memory = Memory(m, S, "full", Encoders({"device": "cpu", "half": False}))

    def step(i, visible, actor_x):
        r, d = person("A", i / 10, "A/p", [1.0, 0.0], [actor_x, 0, actor_x + 40, 100])
        d["hands"] = [[actor_x + 10, 45]]
        dets, rows = [d], [r]
        if visible:
            dets.append({"cls": "bottle", "score": 1.0, "bbox": [5, 35, 22, 55]})
            rows.append(r | {"cls": "bottle", "local": "A/b", "detection": 1, "bbox": dets[1]["bbox"]})
        memory.update({"camera": "A", "t": i / 10, "frame": i, "detections": dets}, rows)

    for i in range(8):
        step(i, True, 0)
    step(8, False, 0)
    step(9, True, 0)
    assert not memory.events
    for i in range(10, 15):
        step(i, False, 0 if i == 10 else 100)
    assert [e["type"] for e in memory.events] == ["LIKELY_CONCEALED"]
    assert memory.events[0]["inferred"] and memory.items["O1"].last == 0.9
