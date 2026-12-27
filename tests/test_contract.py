"""Uniform contract test: every one of the 25 presets, same API.

instantiate -> schema() -> example_payload() -> feed(strict=True)
-> train_step() -> predict() -> export_model(), plus strict-mode
rejection of a bogus payload.
"""
import json

import pytest

from plato_torch import PRESET_MAP, PRESET_SCHEMAS
from plato_torch.pipeline import _call_predict, _call_train_step
from plato_torch.room_presets import PRESET_REGISTRY


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    # Rooms create ensign/tile dirs relative to cwd.
    monkeypatch.chdir(tmp_path)


def test_registry_covers_all_25():
    assert len(PRESET_MAP) == 25
    assert set(PRESET_SCHEMAS) == set(PRESET_MAP) | {"general"}
    assert set(PRESET_REGISTRY) == set(PRESET_MAP)


@pytest.mark.parametrize("name", sorted(PRESET_MAP))
def test_preset_contract(name):
    room = PRESET_MAP[name](f"contract-{name}")

    schema = room.schema()
    json.dumps(schema)  # must be JSON-serializable for agents
    assert schema["preset"] == name
    assert schema["description"]
    assert "required" in schema["feed"]
    assert "optional" in schema["feed"]

    payload = room.example_payload()
    json.dumps(payload)
    room.feed(payload, strict=True)       # example must satisfy schema
    room.feed(room.example_payload())     # and plain feed still works

    batch = room.export_tiles() or [payload]
    train_result = _call_train_step(room, batch)
    assert isinstance(train_result, dict)

    prediction = _call_predict(room, schema["predict"]["example"])
    assert prediction is not None

    model = room.export_model()
    assert model is not None
    if isinstance(model, (bytes, str)):
        json.loads(model)
    else:
        json.dumps(model)

    # Telemetry: feeds recorded sentiment snapshots for every preset.
    assert len(room.sentiment_history()) >= 2


@pytest.mark.parametrize("name", sorted(PRESET_MAP))
def test_strict_mode_rejects_bogus_payload(name):
    room = PRESET_MAP[name](f"strict-{name}")
    with pytest.raises(ValueError) as excinfo:
        room.feed({"definitely": "wrong"}, strict=True)
    message = str(excinfo.value)
    assert name in message
    assert "Example:" in message  # error shows the expected contract


def test_strict_mode_type_check():
    room = PRESET_MAP["supervised"]("strict-types")
    with pytest.raises(ValueError):
        room.feed({"input": "x"}, strict=True)  # missing label
    room.feed({"input": "x", "label": "y"}, strict=True)


def test_example_payload_is_a_copy():
    room = PRESET_MAP["deadband"]("copy-check")
    payload = room.example_payload()
    payload["points"].append([9.9, 9.9])
    assert room.example_payload()["points"] != payload["points"]
