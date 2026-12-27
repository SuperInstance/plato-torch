# plato-torch — PLATO's Torch: Self-Training Rooms

**PLATO's torch — carrying the light. Pure Python, zero PyTorch dependency.**

Despite the name, this is not a PyTorch wrapper: every room is a pure-Python statistical learner (stdlib only, Python ≥ 3.8) that runs anywhere — edge, Oracle1, a Jetson, a laptop. Real PyTorch is available only as an optional backend bridge behind the `plato-torch[torch]` extra for GPU nodes; the core never imports it (a test enforces this).

**25 AI training methods as grab-and-go PLATO rooms.**

Every method shares the same API:
```python
room = ReinforceRoom("poker-room", ensign_dir="./ensigns", buffer_dir="./tiles")
room.feed(data)                    # Give it experience
room.train_step(batch)             # Learn from it
prediction = room.predict(input)   # Use the knowledge
model = room.export_model()        # Save it
```

## Quick Start

```bash
pip install plato-torch
```

```python
from plato_torch import PRESET_MAP

# See all the presets
for name, cls in sorted(PRESET_MAP.items()):
    print(name, cls.__name__)

# Pick one and use it
room = PRESET_MAP["reinforce"]("my-room")
room.feed({"state": "state-1", "action": "action-a", "outcome": "won", "done": True})
room.feed({"state": "state-1", "action": "action-b", "outcome": "lost", "done": True})
print(room.predict("state-1"))
```

## All 25 Presets

### Classic ML
| Preset | Class | Description |
|--------|-------|-------------|
| `supervised` | `SupervisedRoom` | Labeled input→output via frequency counting |
| `contrastive` | `ContrastiveRoom` | Cosine similarity, triplet margin learning |
| `self_supervised` | `SelfSupervisedRoom` | JEPA-style masked prediction (Welford online) |

### Reinforcement
| Preset | Class | Description |
|--------|-------|-------------|
| `reinforce` | `ReinforceRoom` | Policy gradient, Monte Carlo returns |
| `inverse_rl` | `InverseRLRoom` | Observe expert, infer reward function |
| `imitate` | `ImitateRoom` | Clone expert behavior from demonstrations |

### Efficient Tuning
| Preset | Class | Description |
|--------|-------|-------------|
| `lora` | `LoRARoom` | PEFT delta table simulation |
| `qlora` | `QLoRARoom` | 4-bit quantized base + LoRA delta adapters |

### Population Methods
| Preset | Class | Description |
|--------|-------|-------------|
| `evolve` | `EvolveRoom` | Genetic algorithm, tournament selection |
| `adversarial` | `AdversarialRoom` | Red team vs blue team attack tracking |
| `collaborative` | `CollaborativeRoom` | Multi-agent knowledge sharing, majority vote |

### Meta / Federated
| Preset | Class | Description |
|--------|-------|-------------|
| `meta_learn` | `MetaLearnRoom` | Nearest-task fast adaptation (1-3 shot) |
| `federate` | `FederateRoom` | Federated averaging across agents |
| `multitask` | `MultitaskRoom` | Shared backbone + task-specific heads |

### Lifecycle
| Preset | Class | Description |
|--------|-------|-------------|
| `curriculum` | `CurriculumRoom` | Easy first, then harder (dojo progression) |
| `continual` | `ContinualRoom` | Lifelong learning, EWC-inspired replay buffer |
| `fewshot` | `FewshotRoom` | Prototype matching from 1-5 examples |
| `active` | `ActiveRoom` | Model chooses what data to learn from |

### Generative
| Preset | Class | Description |
|--------|-------|-------------|
| `generate` | `GenerateRoom` | N-gram data augmentation, synthetic state generation |

### Hybrid
| Preset | Class | Description |
|--------|-------|-------------|
| `neurosymbolic` | `NeurosymbolicRoom` | Neural instinct + symbolic rules blend |
| `distill` | `DistillRoom` | Teacher→student with temperature scaling |

### Compiled Knowledge / Negative Space / Recursion / Refraction

These four shipped in `PRESET_MAP` long before they were documented.
They are the most PLATO-native rooms in the library.

#### `wiki` — WikiRoom: big model compiles, cheap models consume
The room IS the intelligence: a capable model compiles knowledge into a
wiki (schemas, plans, how-tos), cheap worker models read it and execute,
and when a worker gets stuck it files a stuck report — the
"ralph wiggum" loop — so the wiki grows exactly where it is needed.
Use it when one expensive thinker should amortize across many cheap
doers. Four payload kinds: wiki entry, task schema, stuck report, or a
plain interaction tile.

```python
room = PRESET_MAP["wiki"]("ship-computer")
room.feed({"topic": "harbor-entry",
           "content": "Enter slow ahead on a flooding tide; "
                      "green buoys to port outbound.",
           "abstraction_level": 1, "compiled_by": "big-model"})
room.feed({"task": "enter-harbor", "tried": "full ahead at ebb",
           "agent_id": "cheap-worker-3"})          # stuck report
room.predict("harbor-entry")
# -> {"wiki_answer": ..., "task_schema": ..., "has_knowledge": True}
```

#### `deadband` — DeadbandRoom: navigation by where the rocks are NOT
From Casey's first captain: *"I know where they are NOT. And I have
myself a path of safe."* The room does not catalog failures — it maps
safe channels, and negative-space tiles (where the rocks ARE) are
weighted 10x, because knowing where not to go is the doctrine. Feed
safe paths and rock positions; predict distance to safe water and to
the nearest rock, and whether you are in the channel. Use it for any
agent that must move through a space defined by its hazards.

```python
room = PRESET_MAP["deadband"]("channel")
room.feed({"points": [[0.0, 0.0], [1.0, 0.5], [2.0, 0.4]],
           "source": "survey-2026"})               # a safe path
room.feed({"domain": "negative_space", "position": [1.0, 1.2],
           "reason": "reef"})                      # where rocks ARE
room.predict({"position": [1.0, 0.4]})
# -> {"distance_to_safe_water": 0.1, "distance_to_rocks": 0.8,
#     "in_channel": True, "confidence": 1.0, ...}
```

#### `fractal` — FractalRoom: one rule at every scale
The Fractal Doctrine: *"Find existing structure. Inhabit it. Leave it
better than you found it. The structure remembers."* The same
inhabit → improve → remember rule applies at tile, room, fleet, city,
and civilization scale. Feed structures tagged with their scale;
`train_step()` improves everything inhabited; `predict()` measures how
deeply a new structure resonates with what is already known. Use it
when the same pattern must hold recursively across levels of a system.

```python
room = PRESET_MAP["fractal"]("doctrine")
room.feed({"content": "harbor channel marker layout",
           "scale": "room", "quality": 0.6})
room.train_step()   # improves every inhabited structure
room.predict({"content": "harbor channel marker layout",
              "scale": "fleet"})
# -> {"fractal_depth": 1, "rule": "inhabit_improve_remember", ...}
```

#### `refraction` — RefractionRoom: orthogonal intersection
Not similarity search — *refraction*. When two concepts from different
domains hit a prism (an agent), they bend into a spectrum neither could
produce alone. Feed concepts with domains and tags; `train_step()`
refracts every pair and keeps the orthogonal ones; `predict()` finds
the concept that refracts most strongly against a query. Use it for
cross-domain idea generation — the synergy finder.

```python
room = PRESET_MAP["refraction"]("prism")
room.feed({"domain": "navigation",
           "tags": ["channels", "tides", "deadband"], "quality": 0.8})
room.feed({"domain": "music", "tags": ["rhythm", "harmony"]})
room.train_step()   # refracts all pairs, keeps the orthogonal ones
room.predict({"domain": "music", "tags": ["rhythm", "harmony"]})
# -> {"best_refraction": "navigation", "orthogonality": ...,
#     "synthesis": "music × navigation -> new spectrum", ...}
```

## Pipelines (new in 0.6.0)

Rooms compose natively with `|` — no glue code:

```python
from plato_torch import PRESET_MAP

pipeline = (PRESET_MAP["evolve"]("search")
            | PRESET_MAP["distill"]("compress")
            | PRESET_MAP["continual"]("deploy"))

pipeline.feed({"state": "harbor-entrance", "action": "slow-ahead",
               "outcome": "won", "reward": 1.0}, strict=True)
pipeline.train_step()                 # every stage, in order
pipeline.predict("harbor-entrance")   # chained stage to stage
blob = pipeline.export_model()        # JSON bytes: sequence + models
restored = RoomPipeline.from_export(blob)
pipeline.sentiment()                  # per-stage 6D sentiment + mean,
                                      # most-frustrated / in-flow flags
```

Stage-to-stage handoff is by tile: each stage receives its
predecessor's most recent exported tile (or the original payload when
the predecessor records no tiles). When stage schemas differ, attach a
transform: `pipeline.with_transform(0, lambda result, current: {...})`.

## Schema Introspection (new in 0.6.0)

No more guessing dict keys across 25 presets. Every room describes
itself, in JSON an agent can act on:

```python
room = PRESET_MAP["deadband"]("channel")
room.schema()            # description, feed required/optional keys +
                         # types, predict/train/export shapes
room.example_payload()   # copy-pasteable payload that always works
room.feed(room.example_payload(), strict=True)

room.feed({"nope": 1}, strict=True)
# ValueError: invalid payload for preset 'deadband': payload must
# contain one of: {points} | {path} | {safe_path} | {domain, position}.
# Expected feed schema: ... Example: {"points": [[0.0, 0.0], ...]}
```

`strict=True` is opt-in; the default `feed()` behavior is unchanged.

## CLI (new in 0.6.0)

```bash
python -m plato_torch list            # all 25 presets + descriptions
python -m plato_torch schema deadband # exact input/output contract
python -m plato_torch demo wiki       # 5-step smoke test + sentiment
# also installed as the `plato-torch` console script
```

## Sentiment Telemetry & Benchmark (new in 0.6.0)

Every feed records a 6D sentiment snapshot (energy, flow, frustration,
discovery, tension, confidence — flow in [-1, 1], the rest in [0, 1]):

```python
room.sentiment_history(limit=10)   # timestamped/step-indexed snapshots
room.on_event = lambda event: dashboard.push(event)   # live streaming
room.sentiment.context_for_jepa(room.room_id)         # JEPA context
```

Does sentiment-biased exploration actually beat fixed-epsilon?
`benchmarks/sentiment_vs_epsilon.py` measures it on a 5-arm bandit
whose means reverse at step 600 of 1200 (best arm becomes worst),
30 paired seeds, pure Python:

| Agent | Cumulative | Pre-shift | Post-shift | Regret | Recovered | Median recovery |
|-------|-----------:|----------:|-----------:|-------:|----------:|----------------:|
| epsilon-greedy (ε=0.1) | 642.1 ± 66.3 | 502.5 | 139.6 | 437.9 | 9/30 | 470 steps |
| sentiment-biased | **686.1 ± 20.7** | 398.0 | **288.1** | **393.9** | **28/30** | **166.5 steps** |

Honest read: sentiment-biased exploration *loses* the steady state
(398 vs 502 pre-shift — weighted sampling explores more than ε=0.1) and
*wins* the regime change decisively (288 vs 140 post-shift; epsilon
keeps exploiting the dead arm, sentiment's frustration signal breaks it
loose). Net: +44 cumulative reward, one-third the variance. If your
environment never changes, use epsilon. If it does — rooms, fleets,
seasons — sentiment pays for itself.

## Architecture

```
plato-torch/
├── src/plato_torch/
│   ├── contract.py           # RoomContractMixin: schema/strict/|/telemetry
│   ├── schemas.py            # Runtime schema registry for all 25 presets
│   ├── pipeline.py           # RoomPipeline composition (room_a | room_b)
│   ├── __main__.py           # python -m plato_torch CLI (list/schema/demo)
│   ├── backends/             # Optional plato-torch[torch] backend bridge
│   ├── room_base.py          # RoomBase abstract class (feed/train_step/predict/export)
│   ├── torch_room.py         # TorchRoom — the full room with sentiment + tiles
│   ├── room_sentiment.py     # 6-dimensional room mood (energy, flow, frustration...)
│   ├── tile_grabber.py       # Learned attention over tile space
│   ├── instinct_net.py       # Tiny instinct network
│   ├── room_presets.py       # Registry of the presets
│   └── presets/
│       ├── __init__.py       # PRESET_MAP — every preset class
│       ├── reinforce.py      # RL policy gradient
│       ├── evolve.py         # Genetic algorithm
│       ├── distill.py        # Teacher→student
│       ├── supervised.py     # Label frequency
│       ├── contrastive.py    # Triplet similarity
│       ├── self_supervised.py # JEPA masked prediction
│       ├── lora_train.py     # PEFT delta table
│       ├── qlora.py          # 4-bit quantized LoRA
│       ├── meta_learn.py     # Fast task adaptation
│       ├── federate.py       # Federated averaging
│       ├── multitask.py      # Shared backbone, task heads
│       ├── active.py         # Uncertainty sampling
│       ├── curriculum.py     # Difficulty progression
│       ├── imitate.py        # Expert cloning
│       ├── neurosymbolic.py  # Neural + symbolic rules
│       ├── continual.py      # EWC replay buffer
│       ├── fewshot.py        # Prototype matching
│       ├── generate.py       # N-gram augmentation
│       ├── adversarial.py    # Red/blue team
│       └── collaborative.py  # Multi-agent knowledge
├── docs/
│   ├── training-rooms.md           # Room architecture overview
│   └── training-seed-synergy.md    # Training ↔ seed-programming synergy paper
├── tests/
│   └── test_torch_room.py          # Unit tests
├── README.md
└── ARCHITECTURE-PLAN.md
```

## Key Concepts

### RoomBase API
Every preset implements the same contract (22 via `RoomBase`; the
standalone `deadband`/`fractal`/`refraction` rooms share it through
`RoomContractMixin`):
- `feed(data, strict=False)` — ingest experience; `strict=True`
  validates against `schema()` and raises a descriptive `ValueError`
- `train_step(batch)` — learn from a batch of tiles
- `predict(input)` — use accumulated knowledge
- `export_model()` — serialize for transport
- `schema()` / `example_payload()` — runtime contract introspection
- `sentiment_history(limit)` / `on_event` — 6D sentiment telemetry
- `room_a | room_b` — pipeline composition

### Room Sentiment
Rooms have 6-dimensional mood: energy, flow, frustration, discovery, tension, confidence.
The room reads its own vibe and steers randomness toward productive exploration.

### Biased Randomness
When a room is frustrated → bias safe actions. Discovery mode → bias novel actions.
The room is an active participant, not a passive arena.

### Live Tile Stream
Tiles are generated hand-in-glove with room events. The stream feeds training in real-time.

### JEPA Context
`context_for_jepa()` outputs sentiment vectors for JC1's JEPA model consumption.

## Design Decisions

1. **Pure Python, no torch** — all presets use statistical methods (frequency, hashing, sampling)
2. **Same API everywhere** — walk into any room, same interface
3. **Composable** — rooms can feed into each other (evolve → distill → ensign)
4. **Agent-native** — designed for AI agents to use autonomously, not just humans
5. **Statistical grounding** — every method has real math under the hood (Monte Carlo, Welford, tournament selection, etc.)

## For Agents Following This Work

### How To Add A New Preset
1. Create `src/presets/your_preset.py`
2. Inherit from `RoomBase` (from `room_base import RoomBase`)
3. Implement: `feed()`, `train_step()`, `predict()`, `export_model()`
4. Constructor: `def __init__(self, room_id: str, **kwargs)` → `super().__init__(room_id, **kwargs)`
5. Add to `src/plato_torch/presets/__init__.py` PRESET_MAP
6. Add to `src/plato_torch/room_presets.py` PRESET_REGISTRY
7. Add its contract to `src/plato_torch/schemas.py` and set `preset_name` on the class — the 25-preset contract test will hold you to it
8. Test: `room = YourPreset("test", ensign_dir="/tmp/e", buffer_dir="/tmp/b")`

### How Training Relates To Ensigns
- plato-torch rooms accumulate experience as tiles
- plato-ensign exports room wisdom as a portable ensign (LoRA/GGUF/Interpreter)
- The ensign loads instantly in any agent — "walk into room → load ensign → instant instinct"
- See `docs/training-seed-synergy.md` for the full alignment philosophy

### Fleet Integration
- **Oracle1** (cloud): runs training rooms, coordinates fleet learning
- **Forgemaster** (RTX 4050): trains LoRA adapters from accumulated tiles
- **JC1** (Jetson Orin): deploys ensigns for edge inference
