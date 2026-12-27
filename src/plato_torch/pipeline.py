"""RoomPipeline — first-class composition of PLATO rooms.

PLATO's torch — pure Python, zero PyTorch dependency.

The README always promised rooms compose (``evolve -> distill -> ensign``);
this makes it native, zero-glue:

    pipeline = EvolveRoom("search") | DistillRoom("compress") \\
        | ContinualRoom("deploy")
    pipeline.feed({"state": ..., "action": ..., "outcome": ...})
    pipeline.train_step()
    pipeline.predict("some-state")
    blob = pipeline.export_model()          # JSON bytes, full sequence
    restored = RoomPipeline.from_export(blob)

Semantics
---------
feed(data)
    Stage 0 receives ``data``. Each later stage receives a *handoff*
    payload from its predecessor: the predecessor's most recent exported
    tile when it records tiles (tile rooms do), otherwise the original
    payload unchanged — so every stage learns from the same experience.
    A per-boundary ``transform`` callable overrides the handoff:
    ``transform(feed_result, current_payload) -> next_payload``.
    ``strict=True`` validates the entry payload against stage 0's schema.

train_step(batch=None)
    Trains every stage in order. With no batch, each stage trains on
    its own exported tiles; stages whose train_step takes no batch
    argument are called without one. Returns per-stage results.

predict(input)
    Chains predictions: each stage's output becomes the next stage's
    input (through the boundary transform when one is set). Signature
    differences across presets (query id vs instruction vs partial
    state vs seed) are adapted by parameter name.

export_model() / from_export()
    Serializes the stage sequence plus each stage's exported model to
    JSON bytes. from_export rebuilds the stage sequence (preset +
    room_id) from that blob. Honest limit: per-stage model snapshots
    are carried in the blob for inspection/transport, but room-internal
    state is not rehydrated into the rebuilt stages — structure
    round-trips, weights travel as data.

sentiment()
    Per-stage 6D sentiment plus the mean vector, the most frustrated
    stage, and which stages are in flow — so an orchestrator can see
    where in the pipeline the feeling is.
"""
from __future__ import annotations

import inspect
import json
from typing import Any, Callable

from .contract import RoomContractMixin

Transform = Callable[[Any, Any], Any]

_SENTIMENT_DIMS = ("energy", "flow", "frustration", "discovery",
                   "tension", "confidence", "overall")


def _call_train_step(room: Any, batch: Any) -> Any:
    """Call room.train_step with a batch iff its signature accepts one."""
    params = inspect.signature(room.train_step).parameters
    accepts = any(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD,
                             p.VAR_POSITIONAL)
                  for p in params.values())
    if accepts:
        return room.train_step(batch)
    return room.train_step()


def _call_predict(room: Any, value: Any) -> Any:
    """Call room.predict adapting to preset signature differences."""
    params = list(inspect.signature(room.predict).parameters.values())
    positional = [p for p in params
                  if p.kind in (p.POSITIONAL_ONLY,
                                p.POSITIONAL_OR_KEYWORD)]
    if not positional:
        return room.predict()
    first = positional[0].name
    if first == "max_tokens":  # generate: value is a seed string
        return room.predict(seed=value if isinstance(value, str) else None)
    if first == "partial" and not isinstance(value, dict):
        return room.predict(None)  # self_supervised wants a feature dict
    return room.predict(value)


def _decode_model(raw: Any) -> Any:
    """Normalize a stage's export_model() output to JSON-able data."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (ValueError, TypeError):
            return raw
    return raw


class RoomPipeline:
    """An ordered sequence of rooms with tile handoff between stages."""

    def __init__(self, stages: list[RoomContractMixin],
                 transforms: list[Transform | None] | None = None,
                 name: str = "pipeline",
                 on_event: Callable[[dict[str, Any]], None] | None = None):
        if not stages:
            raise ValueError("RoomPipeline needs at least one stage")
        for stage in stages:
            if not isinstance(stage, RoomContractMixin):
                raise TypeError(
                    f"pipeline stages must be rooms, got "
                    f"{type(stage).__name__}")
        self._stages = list(stages)
        if transforms is None:
            transforms = [None] * (len(stages) - 1)
        if len(transforms) != len(stages) - 1:
            raise ValueError(
                f"expected {len(stages) - 1} boundary transforms, "
                f"got {len(transforms)}")
        self._transforms = list(transforms)
        self.name = name
        self.on_event = on_event

    # ── Structure ───────────────────────────────────────────────────────

    @property
    def stages(self) -> list[RoomContractMixin]:
        return list(self._stages)

    @property
    def transforms(self) -> list[Transform | None]:
        return list(self._transforms)

    def __len__(self) -> int:
        return len(self._stages)

    def __iter__(self):
        return iter(self._stages)

    def __repr__(self) -> str:
        names = " | ".join(
            f"{s._schema_key()}:{getattr(s, 'room_id', '?')}"
            for s in self._stages)
        return f"RoomPipeline({names})"

    def __or__(self, other: Any) -> RoomPipeline:
        if isinstance(other, RoomPipeline):
            return RoomPipeline(
                [*self._stages, *other.stages],
                transforms=[*self._transforms, None, *other.transforms],
                name=self.name)
        if isinstance(other, RoomContractMixin):
            return RoomPipeline([*self._stages, other],
                                transforms=[*self._transforms, None],
                                name=self.name)
        return NotImplemented

    def with_transform(self, boundary: int,
                       transform: Transform) -> RoomPipeline:
        """Return a copy with a transform on the boundary after stage
        ``boundary`` (0-based). Use when stage schemas differ."""
        if not 0 <= boundary < len(self._transforms):
            raise IndexError(f"no boundary {boundary} in {self!r}")
        transforms = list(self._transforms)
        transforms[boundary] = transform
        return RoomPipeline(self._stages, transforms=transforms,
                            name=self.name, on_event=self.on_event)

    def schema(self) -> dict[str, Any]:
        """Per-stage contracts plus the pipeline entry contract."""
        return {
            "pipeline": self.name,
            "stages": [stage.schema() for stage in self._stages],
            "entry": self._stages[0].schema()["feed"],
        }

    # ── Data flow ───────────────────────────────────────────────────────

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event)

    def feed(self, data: Any = None, strict: bool = False,
             **kwargs: Any) -> dict[str, Any]:
        """Feed experience through every stage with tile handoff."""
        current = data
        results: list[Any] = []
        for i, stage in enumerate(self._stages):
            if i == 0 and strict:
                stage.validate_payload(current)
            result = stage.feed(current)
            results.append(result)
            self._emit({"event": "feed", "pipeline": self.name,
                        "stage": i, "preset": stage._schema_key(),
                        "room_id": getattr(stage, "room_id", None)})
            if i < len(self._stages) - 1:
                transform = self._transforms[i]
                if transform is not None:
                    current = transform(result, current)
                else:
                    tiles = stage.export_tiles()
                    if tiles:
                        current = tiles[-1]
                    # else: pass the original payload through unchanged
        return {"pipeline": self.name, "stages": results}

    def train_step(self, batch: Any = None) -> dict[str, Any]:
        """Train every stage in order; per-stage results keyed by index."""
        results: list[Any] = []
        for i, stage in enumerate(self._stages):
            stage_batch = batch
            if stage_batch is None:
                tiles = stage.export_tiles()
                stage_batch = tiles if tiles else None
            result = _call_train_step(stage, stage_batch)
            results.append(result)
            self._emit({"event": "train_step", "pipeline": self.name,
                        "stage": i, "preset": stage._schema_key(),
                        "room_id": getattr(stage, "room_id", None)})
        return {"pipeline": self.name, "stages": results}

    def predict(self, input: Any = None) -> Any:
        """Chain predictions stage to stage; returns the final output."""
        current = input
        for i, stage in enumerate(self._stages):
            current = _call_predict(stage, current)
            if i < len(self._stages) - 1:
                transform = self._transforms[i]
                if transform is not None:
                    current = transform(current, input)
        return current

    # ── Sentiment aggregation ───────────────────────────────────────────

    def sentiment(self) -> dict[str, Any]:
        """Per-stage 6D sentiment, mean vector, frustration/flow flags."""
        per_stage = []
        for i, stage in enumerate(self._stages):
            vector = stage.sentiment.read()
            per_stage.append({
                "stage": i,
                "preset": stage._schema_key(),
                "room_id": getattr(stage, "room_id", None),
                "sentiment": vector,
                "label": stage.sentiment.read_compound(),
            })
        mean = {
            dim: sum(s["sentiment"][dim] for s in per_stage)
            / len(per_stage)
            for dim in _SENTIMENT_DIMS
        }
        most_frustrated = max(
            per_stage, key=lambda s: s["sentiment"]["frustration"])
        return {
            "pipeline": self.name,
            "stages": per_stage,
            "mean": mean,
            "most_frustrated_stage": most_frustrated["stage"]
            if most_frustrated["sentiment"]["frustration"] > 0 else None,
            "in_flow_stages": [s["stage"] for s in per_stage
                               if s["sentiment"]["flow"] > 0.3],
        }

    def sentiment_history(self, limit: int | None = None
                          ) -> list[dict[str, Any]]:
        """Per-stage sentiment histories, aligned by stage index."""
        return [{"stage": i, "preset": stage._schema_key(),
                 "room_id": getattr(stage, "room_id", None),
                 "history": stage.sentiment_history(limit=limit)}
                for i, stage in enumerate(self._stages)]

    # ── Serialization ───────────────────────────────────────────────────

    def export_model(self, format: str = "json") -> bytes:
        """Serialize the full sequence + per-stage model snapshots."""
        payload = {
            "kind": "RoomPipeline",
            "name": self.name,
            "stages": [
                {
                    "preset": stage._schema_key(),
                    "class": type(stage).__name__,
                    "room_id": getattr(stage, "room_id", None),
                    "model": _decode_model(stage.export_model()),
                }
                for stage in self._stages
            ],
            "transforms": [
                getattr(t, "__name__", None) if t is not None else None
                for t in self._transforms
            ],
        }
        return json.dumps(payload, indent=2, default=str).encode("utf-8")

    @classmethod
    def from_export(cls, blob: bytes | str | dict[str, Any],
                    name: str | None = None) -> RoomPipeline:
        """Rebuild the stage sequence from export_model() output.

        Structure (preset + room_id per stage) round-trips; per-stage
        model snapshots stay in the blob as data and are not rehydrated
        into room internals. Transforms are named in the blob but, being
        callables, cannot be restored — reattach with with_transform().
        """
        if isinstance(blob, bytes):
            blob = blob.decode("utf-8")
        payload = json.loads(blob) if isinstance(blob, str) else blob
        if payload.get("kind") != "RoomPipeline":
            raise ValueError("not a RoomPipeline export")
        from .presets import PRESET_MAP

        stages = []
        for entry in payload["stages"]:
            preset = entry["preset"]
            if preset not in PRESET_MAP:
                raise ValueError(f"unknown preset in export: {preset!r}")
            stages.append(PRESET_MAP[preset](entry["room_id"]))
        return cls(stages, name=name or payload.get("name", "pipeline"))
