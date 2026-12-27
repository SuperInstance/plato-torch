"""6D sentiment telemetry: bounds, history, on_event, frustration
biasing toward safe actions, context_for_jepa format."""
import random

import pytest

from plato_torch import PRESET_MAP
from plato_torch.room_sentiment import (
    BiasedRandomness,
    IncrementalTrainer,
    LiveTileStream,
    RoomSentiment,
)

DIMS_01 = ("energy", "frustration", "discovery", "tension",
           "confidence", "overall")


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_sentiment_bounds():
    sentiment = RoomSentiment()
    rng = random.Random(7)
    for i in range(200):
        sentiment.observe(rng.uniform(-1, 1), f"state-{i % 9}",
                          "agent", "act", is_novel=(i % 5 == 0))
        vector = sentiment.read()
        for dim in DIMS_01:
            assert 0.0 <= vector[dim] <= 1.0, (dim, vector[dim])
        assert -1.0 <= vector["flow"] <= 1.0


def test_sentiment_history_snapshots():
    sentiment = RoomSentiment()
    for i in range(10):
        sentiment.observe(1.0 if i % 2 else -1.0, f"s{i}", "a", "act")
    history = sentiment.sentiment_history()
    assert len(history) == 10
    assert [h["step"] for h in history] == list(range(1, 11))
    assert all("timestamp" in h and "label" in h for h in history)
    assert len(sentiment.sentiment_history(limit=3)) == 3
    assert sentiment.sentiment_history(limit=3)[-1]["step"] == 10


def test_on_event_callback():
    events = []
    sentiment = RoomSentiment(on_event=events.append)
    sentiment.observe(1.0, "s1", "agent-1", "act", is_novel=True)
    assert len(events) == 1
    event = events[0]
    assert event["event"] == "sentiment"
    assert event["agent_id"] == "agent-1"
    assert event["is_novel"] is True
    assert "frustration" in event

    # A broken callback must not break the room.
    def boom(_event):
        raise RuntimeError("dashboard down")

    sentiment.on_event = boom
    sentiment.observe(-1.0, "s2", "agent-1", "act")  # no raise


def test_room_on_event_and_history():
    room = PRESET_MAP["supervised"]("telemetry")
    events = []
    room.on_event = events.append
    room.feed({"input": "x", "label": "y"})
    room.feed({"input": "x", "label": "y"})
    assert len(events) == 2
    assert len(room.sentiment_history()) == 2
    assert len(room.sentiment_history(limit=1)) == 1


def test_frustration_biases_toward_safe_action():
    sentiment = RoomSentiment()
    for i in range(12):
        sentiment.observe(-1.0, f"wall-{i}", "agent", "charge")
    assert sentiment.read()["frustration"] > 0.5
    assert sentiment.read_compound() == "frustrated"

    biased = BiasedRandomness(sentiment)
    random.seed(42)
    picks = [biased.biased_choice(["risky", "safe"], [0.1, 1.0])
             for _ in range(200)]
    # Frustrated room boosts the known-good (highest-weight) option.
    assert picks.count("safe") / len(picks) > 0.85


def test_context_for_jepa_format():
    sentiment = RoomSentiment()
    sentiment.observe(1.0, "s1", "a", "act", is_novel=True)
    ctx = sentiment.context_for_jepa("room-1")
    assert ctx["room_id"] == "room-1"
    assert set(ctx["sentiment"]) >= set(DIMS_01) | {"flow"}
    assert ctx["sentiment_label"]
    assert ctx["prediction_targets"]

    stream = LiveTileStream("room-1", sentiment,
                            IncrementalTrainer("room-1"))
    stream.push("state", "action", "won", 1.0, "agent")
    stream_ctx = stream.context_for_jepa()
    assert stream_ctx["room_id"] == "room-1"
    assert "sentiment" in stream_ctx
    assert "prediction_targets" in stream_ctx


def test_torch_room_telemetry():
    from plato_torch.torch_room import TorchRoom

    room = TorchRoom("telemetry-room")
    events = []
    room.on_event = events.append
    room.feed({"state": "s1", "action": "a1", "outcome": "won"})
    room.feed({"state": "s2", "action": "a2", "outcome": "lost"})
    assert len(room.sentiment_history()) == 2
    assert len(events) == 2
    assert room.schema()["preset"] == "general"
    with pytest.raises(ValueError):
        room.feed({"bogus": 1}, strict=True)
