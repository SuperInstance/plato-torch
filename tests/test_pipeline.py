"""RoomPipeline: | composition, tile handoff, transforms, round-trip,
per-stage sentiment aggregation."""
import json

import pytest

from plato_torch import PRESET_MAP, RoomPipeline

TILE = {"state": "harbor-entrance", "action": "slow-ahead",
        "outcome": "won", "reward": 1.0}


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def make_pipeline():
    return (PRESET_MAP["evolve"]("search")
            | PRESET_MAP["distill"]("compress")
            | PRESET_MAP["continual"]("deploy"))


def test_or_chaining_builds_pipeline():
    pipe = make_pipeline()
    assert isinstance(pipe, RoomPipeline)
    assert len(pipe) == 3
    assert [s.room_id for s in pipe] == ["search", "compress", "deploy"]
    # Appending to a pipeline and prepending a room both work.
    assert len(pipe | PRESET_MAP["wiki"]("docs")) == 4
    assert len(PRESET_MAP["wiki"]("docs") | pipe) == 4


def test_feed_train_predict_end_to_end():
    pipe = make_pipeline()
    for _ in range(3):
        result = pipe.feed(dict(TILE), strict=True)
    assert len(result["stages"]) == 3
    # Tile handoff: downstream stages recorded the tile too.
    for stage in pipe.stages:
        assert stage.export_tiles(), stage.room_id
    trained = pipe.train_step()
    assert len(trained["stages"]) == 3
    assert all(isinstance(r, dict) for r in trained["stages"])
    prediction = pipe.predict("harbor-entrance")
    assert isinstance(prediction, dict)


def test_strict_feed_validates_entry_payload():
    pipe = make_pipeline()
    with pytest.raises(ValueError):
        pipe.feed({"nope": True}, strict=True)


def test_transform_between_stages():
    seen = []

    def to_supervised(_result, _current):
        payload = {"input": "red buoy", "label": "port-hand"}
        seen.append(payload)
        return payload

    pipe = RoomPipeline(
        [PRESET_MAP["supervised"]("first"),
         PRESET_MAP["supervised"]("second")],
        transforms=[to_supervised])
    pipe.feed({"input": "green buoy", "label": "starboard-hand"},
              strict=True)
    assert seen  # transform ran on the boundary
    pipe.train_step()
    assert pipe.stages[1].predict("red buoy")["label"] == "port-hand"


def test_export_round_trip():
    pipe = make_pipeline()
    pipe.feed(dict(TILE))
    blob = pipe.export_model()
    payload = json.loads(blob)
    assert payload["kind"] == "RoomPipeline"
    assert [s["preset"] for s in payload["stages"]] == [
        "evolve", "distill", "continual"]
    assert all("model" in s for s in payload["stages"])

    restored = RoomPipeline.from_export(blob)
    assert [s.room_id for s in restored] == ["search", "compress",
                                              "deploy"]
    assert [s.schema()["preset"] for s in restored] == [
        "evolve", "distill", "continual"]
    # Re-export keeps the same structure.
    again = json.loads(restored.export_model())
    assert [s["preset"] for s in again["stages"]] == [
        "evolve", "distill", "continual"]


def test_sentiment_aggregation():
    pipe = make_pipeline()
    for _ in range(4):
        pipe.feed(dict(TILE))
    report = pipe.sentiment()
    assert len(report["stages"]) == 3
    for stage in report["stages"]:
        assert set(stage["sentiment"]) >= {
            "energy", "flow", "frustration", "discovery", "tension",
            "confidence", "overall"}
    assert 0.0 <= report["mean"]["overall"] <= 1.0
    histories = pipe.sentiment_history(limit=2)
    assert all(len(h["history"]) <= 2 for h in histories)


def test_pipeline_rejects_bad_stages():
    with pytest.raises(ValueError):
        RoomPipeline([])
    with pytest.raises(TypeError):
        RoomPipeline([object()])
    with pytest.raises(ValueError):
        RoomPipeline([PRESET_MAP["wiki"]("a"),
                      PRESET_MAP["wiki"]("b")], transforms=[])
