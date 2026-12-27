"""RoomContractMixin — the uniform agent-native contract for every room.

PLATO's torch — pure Python, zero PyTorch dependency.

Every preset (including the standalone deadband / fractal / refraction
rooms, which predate RoomBase) mixes this in to get:

- ``schema()`` / ``example_payload()`` — runtime contract introspection,
  backed by :mod:`plato_torch.schemas`, JSON-serializable for agents.
- ``validate_payload(data)`` — strict-mode checking behind
  ``feed(data, strict=True)``; raises ``ValueError`` naming the
  missing/invalid keys and the expected schema.
- ``__or__`` — pipeline composition: ``room_a | room_b`` builds a
  :class:`plato_torch.pipeline.RoomPipeline`.
- ``sentiment`` / ``sentiment_history(limit)`` / ``on_event`` — 6D room
  sentiment telemetry with an optional live event callback.
- ``export_tiles()`` — the tile handoff surface pipelines use between
  stages.

The mixin assumes nothing about ``__init__``: state is created lazily via
``getattr`` defaults, so it works for RoomBase subclasses, TorchRoom
(which manages its own sentiment/live-stream), and standalone rooms alike.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
from typing import Any, Callable

from .schemas import PRESET_SCHEMAS

_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "str": lambda v: isinstance(v, str),
    # bool is a subclass of int; a boolean is not a number for contracts.
    "number": lambda v: isinstance(v, (int, float))
    and not isinstance(v, bool),
    "bool": lambda v: isinstance(v, bool),
    "dict": lambda v: isinstance(v, dict),
    "list": lambda v: isinstance(v, list),
    "list[str]": lambda v: isinstance(v, list)
    and all(isinstance(x, str) for x in v),
    "any": lambda v: True,
}


class RoomContractMixin:
    """Uniform schema / pipeline / telemetry contract for all rooms."""

    #: Registry key into PRESET_SCHEMAS; each preset overrides this.
    preset_name: str = "general"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Wrap each room's feed() so every preset emits sentiment
        telemetry, including rooms that never call observe(). Tile
        rooms already record via observe(); the wrapper only records
        when the feed produced no snapshot of its own, so nothing is
        double-counted."""
        super().__init_subclass__(**kwargs)
        feed = cls.__dict__.get("feed")
        if feed is None or getattr(feed, "_plato_telemetry", False):
            return

        @functools.wraps(feed)
        def feed_with_telemetry(self: Any, *args: Any,
                                **kw: Any) -> Any:
            before = len(self.sentiment_history())
            result = feed(self, *args, **kw)
            if len(self.sentiment_history()) == before:
                payload = args[0] if args else kw.get("data")
                self._note_feed_sentiment(payload)
            return result

        feed_with_telemetry._plato_telemetry = True  # type: ignore[attr-defined]
        cls.feed = feed_with_telemetry  # type: ignore[method-assign]

    def _note_feed_sentiment(self, payload: Any) -> None:
        """Record one sentiment observation for a feed payload."""
        reward = 0.0
        if isinstance(payload, dict):
            raw = payload.get("reward")
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                reward = float(raw)
            else:
                outcome = str(payload.get("outcome", "")).lower()
                if any(w in outcome for w in
                       ("won", "success", "good", "pass", "correct")):
                    reward = 1.0
                elif any(w in outcome for w in
                         ("lost", "fail", "bad", "error", "wrong")):
                    reward = -1.0
        digest = hashlib.md5(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()[:8]
        self._observe_sentiment(reward, digest, "feed", "feed")

    # ── Schema introspection ────────────────────────────────────────────

    def _schema_key(self) -> str:
        # TorchRoom stores the chosen preset (or None) as an instance
        # attribute named preset_name; presets use the class attribute.
        name = self.__dict__.get("preset_name") or type(self).preset_name
        return name if name in PRESET_SCHEMAS else "general"

    def schema(self) -> dict[str, Any]:
        """Return this room's full input/output contract as a clean,
        JSON-serializable dict (preset, description, feed contract with
        required/optional keys and types, predict/train/export shapes)."""
        key = self._schema_key()
        out = copy.deepcopy(PRESET_SCHEMAS[key])
        out["preset"] = key
        out["room_id"] = getattr(self, "room_id", None)
        out["class"] = type(self).__name__
        return out

    def example_payload(self) -> dict[str, Any]:
        """A copy-pasteable feed() payload that satisfies schema() —
        ``room.feed(room.example_payload(), strict=True)`` always works."""
        return copy.deepcopy(PRESET_SCHEMAS[self._schema_key()]["feed"]
                             ["example"])

    def validate_payload(self, data: Any) -> bool:
        """Validate a feed payload against schema(); raise ValueError
        with the missing/invalid keys and the expected contract."""
        spec = PRESET_SCHEMAS[self._schema_key()]["feed"]
        problems: list[str] = []
        if not isinstance(data, dict):
            problems.append(
                f"payload must be a dict, got {type(data).__name__}")
            raise ValueError(  # noqa: TRY004 — contract says ValueError
                self._validation_message(problems, spec))
        required: dict[str, str] = spec.get("required", {})
        optional: dict[str, str] = spec.get("optional", {})
        for key, type_name in required.items():
            if key not in data:
                problems.append(f"missing required key {key!r} "
                                f"({type_name})")
            elif not _TYPE_CHECKS[type_name](data[key]):
                problems.append(
                    f"key {key!r} must be {type_name}, got "
                    f"{type(data[key]).__name__}")
        for key, type_name in optional.items():
            if key in data and not _TYPE_CHECKS[type_name](data[key]):
                problems.append(
                    f"key {key!r} must be {type_name}, got "
                    f"{type(data[key]).__name__}")
        any_of: list[list[str]] = spec.get("any_of", [])
        if any_of and not any(all(k in data for k in group)
                               for group in any_of):
            problems.append(
                "payload must contain one of: "
                + " | ".join("{" + ", ".join(group) + "}"
                             for group in any_of))
        min_keys = spec.get("min_keys", 0)
        if len(data) < min_keys:
            problems.append(f"payload needs at least {min_keys} key(s)")
        value_type = spec.get("value_type")
        if value_type:
            check = _TYPE_CHECKS[value_type]
            bad = [k for k, v in data.items() if not check(v)]
            if bad:
                problems.append(f"values must be {value_type}; "
                                f"invalid keys: {bad}")
        if problems:
            raise ValueError(
                self._validation_message(problems, spec))
        return True

    def _validation_message(self, problems: list[str],
                            spec: dict[str, Any]) -> str:
        return (
            f"invalid payload for preset {self._schema_key()!r}: "
            + "; ".join(problems)
            + f". Expected feed schema: required={spec.get('required', {})} "
              f"optional={spec.get('optional', {})}"
            + (f" any_of={spec['any_of']}" if spec.get("any_of") else "")
            + f". Example: {json.dumps(spec.get('example'))}"
        )

    # ── Pipeline composition ────────────────────────────────────────────

    def __or__(self, other: Any) -> Any:
        """``room_a | room_b`` -> RoomPipeline([room_a, room_b])."""
        from .pipeline import RoomPipeline

        if isinstance(other, RoomPipeline):
            return RoomPipeline([self, *other.stages],
                                transforms=[None, *other.transforms])
        if isinstance(other, RoomContractMixin):
            return RoomPipeline([self, other])
        return NotImplemented

    # ── Sentiment telemetry ─────────────────────────────────────────────

    @property
    def sentiment(self) -> Any:
        """The room's 6D RoomSentiment tracker (lazy-created)."""
        tracker = getattr(self, "_sentiment", None)
        if tracker is None:
            try:
                from .room_sentiment import BiasedRandomness, RoomSentiment
            except ImportError:  # source layout: top-level module
                from room_sentiment import (  # type: ignore[no-redef]
                    BiasedRandomness,
                    RoomSentiment,
                )
            tracker = RoomSentiment(on_event=getattr(self, "_on_event", None))
            self._sentiment = tracker
            self._biased_random = BiasedRandomness(tracker)
        return tracker

    @property
    def on_event(self) -> Callable[[dict[str, Any]], None] | None:
        """Optional callback fired with a sentiment event dict on every
        observation — wire it to a dashboard or context_for_jepa()."""
        return getattr(self, "_on_event", None)

    @on_event.setter
    def on_event(self, callback: Callable[[dict[str, Any]], None] | None
                 ) -> None:
        self._on_event = callback
        tracker = getattr(self, "_sentiment", None)
        if tracker is not None:
            tracker.on_event = callback

    def sentiment_history(self, limit: int | None = None
                          ) -> list[dict[str, Any]]:
        """Timestamped/step-indexed 6D sentiment snapshots, oldest first.
        ``limit`` keeps only the most recent N snapshots."""
        # TorchRoom's live stream shares its sentiment tracker; prefer it
        # so history reflects observe() traffic either way.
        live = getattr(self, "live_stream", None)
        tracker = live.sentiment if live is not None else self.sentiment
        return tracker.sentiment_history(limit=limit)

    def _observe_sentiment(self, reward: float, state_hash: str,
                           agent_id: str, action: str) -> None:
        """Feed one interaction into sentiment, tracking state novelty."""
        seen = getattr(self, "_sentiment_seen_states", None)
        if seen is None:
            seen = self._sentiment_seen_states = set()
        is_novel = state_hash not in seen
        seen.add(state_hash)
        self.sentiment.observe(reward, state_hash, agent_id, action,
                               is_novel=is_novel)

    # ── Tile handoff ────────────────────────────────────────────────────

    def export_tiles(self) -> list[dict[str, Any]]:
        """Tiles this room has recorded — the pipeline handoff surface.
        Rooms without a tile buffer return an empty list."""
        loader = getattr(self, "_load_tiles", None)
        if callable(loader):
            try:
                return loader()
            except Exception:  # noqa: BLE001 — handoff must not crash
                return []
        return []
