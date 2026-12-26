"""RoomSentiment — the room's live vibe and the randomness it steers."""

from plato_torch.room_sentiment import (
    BiasedRandomness,
    IncrementalTrainer,
    LiveTileStream,
    RoomSentiment,
)

_LABELS = {
    "frustrated",
    "breakthrough",
    "flowing",
    "intense",
    "dormant",
    "exploring",
    "steady",
}


def test_read_reports_every_dimension():
    sentiment = RoomSentiment(window_size=10)
    for _ in range(3):
        sentiment.observe(reward=1.0, state_hash="abc", agent_id="a1", action="act")
    reading = sentiment.read()
    assert set(reading) == {
        "energy",
        "flow",
        "frustration",
        "discovery",
        "tension",
        "confidence",
        "overall",
    }
    for key in ("energy", "frustration", "discovery", "tension", "confidence", "overall"):
        assert 0.0 <= reading[key] <= 1.0, key


def test_negative_streak_raises_frustration():
    sentiment = RoomSentiment(window_size=10)
    for _ in range(3):
        sentiment.observe(reward=-1.0, state_hash="abc", agent_id="a1", action="act")
    assert sentiment.read()["frustration"] == 0.3


def test_novel_signal_raises_discovery():
    sentiment = RoomSentiment(window_size=10)
    sentiment.observe(reward=0.0, state_hash="abc", agent_id="a1", action="act", is_novel=True)
    assert sentiment.read()["discovery"] == 1.0


def test_read_compound_returns_a_known_label():
    sentiment = RoomSentiment(window_size=10)
    sentiment.observe(reward=0.0, state_hash="abc", agent_id="a1", action="act")
    assert sentiment.read_compound() in _LABELS


def test_biased_choice_returns_one_of_the_options():
    biased = BiasedRandomness(RoomSentiment(window_size=10))
    options = ["a", "b", "c"]
    assert biased.biased_choice(options) in options
    assert biased.biased_choice(options, weights=[0.0, 1.0, 0.0]) in options


def test_biased_float_stays_within_bounds():
    biased = BiasedRandomness(RoomSentiment(window_size=10))
    for _ in range(10):
        assert 0.0 <= biased.biased_float(0.0, 1.0) <= 1.0
    assert -1.0 <= biased.biased_float(-1.0, -0.5) <= -0.5


def test_should_trigger_script_returns_a_bool():
    biased = BiasedRandomness(RoomSentiment(window_size=10))
    assert isinstance(biased.should_trigger_script(), bool)


def test_incremental_trainer_steps_on_its_interval():
    trainer = IncrementalTrainer("room", step_interval=2)
    trainer.maybe_step("hash", 1.0, "act")
    assert trainer._step_count == 1
    trainer.maybe_step("hash", -1.0, "act")
    assert trainer._step_count == 2
    assert len(trainer._gradient_buffer) == 2


def test_live_tile_stream_flags_the_first_sighting_as_novel():
    sentiment = RoomSentiment(window_size=10)
    trainer = IncrementalTrainer("room", step_interval=1000)
    stream = LiveTileStream("room", sentiment, trainer)
    first = stream.push("state-a", "act", "won", 1.0, "agent-1")
    assert first["state_hash"]
    assert first["novel"] is True
    assert first["sentiment_label"] in _LABELS
    assert stream.push("state-a", "act", "won", 1.0, "agent-1")["novel"] is False
