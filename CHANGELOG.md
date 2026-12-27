# Changelog

## 0.6.0 — 2026-12-26

PLATO's torch: pure Python, zero PyTorch dependency (optional
`plato-torch[torch]` backend bridge aside).

### Added
- **RoomPipeline** (`plato_torch.pipeline`): first-class composition
  via `room_a | room_b | room_c`, with tile handoff between stages,
  optional per-boundary transforms, `feed`/`train_step`/`predict`/
  `export_model`, JSON serialization round-trip (`from_export`), and
  per-stage 6D sentiment aggregation for orchestrators.
- **Runtime schema introspection**: `schema()` and `example_payload()`
  on every room, backed by the registry in `plato_torch.schemas`
  covering all 25 presets (including deadband, fractal, refraction,
  wiki). `feed(data, strict=True)` validates payloads and raises
  descriptive `ValueError`s; default behavior unchanged.
- **Sentiment telemetry**: `room.sentiment_history(limit)` timestamped
  6D snapshots and an `on_event` live callback on every room;
  `RoomSentiment.context_for_jepa()`. Every preset's feed now records
  telemetry, not just tile rooms.
- **CLI**: `python -m plato_torch list|schema <preset>|demo <preset>`
  (also the `plato-torch` console script).
- **Benchmark**: `benchmarks/sentiment_vs_epsilon.py` — sentiment-biased
  vs fixed-epsilon exploration on a non-stationary bandit. Sentiment
  loses the steady state, wins regime-change recovery decisively
  (28/30 vs 9/30 recovered; +44 cumulative reward over 1200 steps,
  30 paired seeds). Numbers in the README.
- **Optional torch backend** (`plato_torch.backends`,
  `plato-torch[torch]` extra): pluggable backend protocol; statistical
  backend is the zero-dependency default, torch bridge is lazy and
  fails actionably when the extra is absent.
- Type annotations across core modules and presets; `preset_name` on
  every preset class; README naming clarification (line 1) and full
  documentation for deadband/fractal/refraction/wiki in README and
  `docs/training-rooms.md`.
- Tests: 25-preset uniform contract test, pipeline chaining/round-trip,
  sentiment bounds/history/on_event/frustration-bias, zero-external-
  imports guard, CLI. Suite: 38 → 111 tests.

### Fixed
- `federate`: `train_step(batch)` crashed on any tile batch
  (`_consensus` was a defaultdict-of-defaultdict used as flat floats).
- `self_supervised`: `train_step` indentation bug — only the last
  buffered sample was trained on.
- `room_presets.get_preset()` imported a nonexistent top-level
  `presets` module, so `TorchRoom(preset=...)` always failed; registry
  listed 21 of 25 presets (wiki/deadband/fractal/refraction missing).
- `refraction` mutated the caller's payload dict in `feed()`.
- Presets that never passed `preset=` to RoomBase reported
  `preset="general"` on tiles; they now report their real preset.
- `generate.feed()` now also accepts the schema payload
  `{"states": [...]}` and a list of states (varargs unchanged).

## 0.5.1

- Ruff-clean CI gate; published-package fixes.
