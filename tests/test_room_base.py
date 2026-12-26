"""RoomBase — the shared contract every training room inherits."""

import json

from plato_torch.presets.room_base import RoomBase as PresetRoomBase
from plato_torch.presets.supervised import SupervisedRoom
from plato_torch.room_base import RoomBase as PackageRoomBase


class _EchoRoom(PackageRoomBase):
    """Minimal concrete room used to exercise the base class."""

    def feed(self, data=None, **kwargs):
        return {"fed": data}

    def train_step(self, batch=None):
        return {"status": "trained", "tiles": len(batch or [])}

    def predict(self, input=None):
        return {"echo": input}

    def export_model(self, format: str = "json"):
        return json.dumps({"room_id": self.room_id}).encode()


def _room(cls, tmp_path, room_id="room-1"):
    return cls(room_id, ensign_dir=str(tmp_path / "ensigns"), buffer_dir=str(tmp_path / "tiles"))


def test_observe_writes_one_tile_with_an_inferred_reward(tmp_path):
    room = _room(_EchoRoom, tmp_path)
    tile = room.observe(state="s", action="a", outcome="won", agent_id="agent-1")
    assert tile["reward"] == 1.0
    assert tile["state_hash"]
    assert tile["timestamp"].endswith("Z")
    written = list((tmp_path / "tiles" / "room-1").glob("tile_*.json"))
    assert len(written) == 1
    assert json.loads(written[0].read_text())["agent_id"] == "agent-1"


def test_explicit_reward_wins_over_inference(tmp_path):
    room = _room(_EchoRoom, tmp_path)
    tile = room.observe(state="s", action="a", outcome="won", reward=0.25)
    assert tile["reward"] == 0.25


def test_package_room_base_sentiment_property_resolves_the_module(tmp_path):
    """Regression: the lazy import used a top-level module that does not exist."""
    room = _room(_EchoRoom, tmp_path)
    sentiment = room.sentiment
    assert sentiment is not None
    assert set(sentiment.read()) >= {"energy", "flow", "frustration"}


def test_preset_room_base_sentiment_property_resolves_the_module(tmp_path):
    """Regression: the preset copy of the base class had the same broken import."""
    room = _room(SupervisedRoom, tmp_path)
    sentiment = room.sentiment
    assert sentiment is not None


def test_preset_room_base_is_an_abstract_base():
    assert issubclass(SupervisedRoom, PresetRoomBase)
    assert issubclass(PresetRoomBase, PackageRoomBase) is False
