"""Runtime schema registry for every plato-torch preset.

PLATO's torch — pure Python, zero PyTorch dependency.

Each entry describes the exact ``feed()`` payload contract for one preset
(required/optional keys and their types), a copy-pasteable example payload,
and the shape of ``predict()`` / ``train_step()`` / ``export_model()``.

The data here is plain JSON-serializable dicts on purpose: an autonomous
agent can read ``room.schema()`` and construct a valid payload without
reading source code. ``RoomContractMixin.validate_payload`` enforces these
schemas when ``feed(..., strict=True)`` is used.

Type vocabulary: ``str``, ``number``, ``bool``, ``dict``, ``list``,
``list[str]``, ``any``. Extra keys are always allowed (rooms ignore what
they do not read); strict mode checks presence and type of declared keys.
"""
from __future__ import annotations

from typing import Any

_TILE_REQUIRED = {"state": "str", "action": "str", "outcome": "str"}
_TILE_EXAMPLE = {"state": "harbor-entrance", "action": "slow-ahead",
                 "outcome": "won", "reward": 1.0}
_TILE_PREDICT = {
    "input": "str — a state string, hashed to look up learned actions",
    "example": "harbor-entrance",
    "output": "dict — best known action for the state, or action=None",
}
_TILE_TRAIN = {
    "input": "list[dict] — batch of tiles (state/action/outcome/reward/state_hash)",
    "output": "dict — training statistics",
}
_BYTES_EXPORT = {"output": "bytes — UTF-8 JSON model snapshot"}
_STR_EXPORT = {"output": "str — JSON model snapshot"}
_DICT_EXPORT = {"output": "dict — JSON-serializable model snapshot"}


def _tile_room(description: str, optional: dict[str, str] | None = None,
               example_extra: dict[str, Any] | None = None,
               predict: dict[str, Any] | None = None,
               notes: str = "") -> dict[str, Any]:
    """Schema for the tile-observation family (state/action/outcome rooms)."""
    opt = {"reward": "number", "agent_id": "str", "context": "dict"}
    if optional:
        opt.update(optional)
    example = dict(_TILE_EXAMPLE)
    if example_extra:
        example.update(example_extra)
    return {
        "description": description,
        "feed": {
            "type": "dict",
            "required": dict(_TILE_REQUIRED),
            "optional": opt,
            "example": example,
            "notes": notes or "One interaction tile. reward is inferred "
                              "from outcome text when omitted.",
        },
        "predict": predict or dict(_TILE_PREDICT),
        "train_step": dict(_TILE_TRAIN),
        "export_model": dict(_BYTES_EXPORT),
    }


PRESET_SCHEMAS: dict[str, dict[str, Any]] = {
    # ── Classic ML ──────────────────────────────────────────────────────
    "supervised": {
        "description": "Labeled input->output via frequency counting",
        "feed": {
            "type": "dict",
            "required": {"input": "any", "label": "any"},
            "optional": {},
            "example": {"input": "red buoy", "label": "port-hand"},
            "notes": "One labeled pair per feed. A bare string is treated "
                     "as input == label when strict=False.",
        },
        "predict": {"input": "any — the input value to label",
                    "example": "red buoy",
                    "output": "dict {label, confidence}"},
        "train_step": {"input": "none — ingests the feed buffer",
                       "output": "dict {pairs_processed, unique_inputs}"},
        "export_model": dict(_STR_EXPORT),
    },
    "contrastive": {
        "description": "Cosine similarity, triplet margin learning",
        "feed": {
            "type": "dict",
            "required": {"anchor": "dict", "positive": "dict",
                         "negative": "dict"},
            "optional": {},
            "example": {
                "anchor": {"id": "anchor-1", "features": {"x": 1.0, "y": 0.2}},
                "positive": {"id": "pos-1", "features": {"x": 0.9, "y": 0.3}},
                "negative": {"id": "neg-1", "features": {"x": 0.1, "y": 0.9}},
            },
            "notes": "Each role is {id: str, features: dict[str, number]}.",
        },
        "predict": {"input": "str — query item id",
                    "example": "anchor-1",
                    "output": "list[dict] — nearest neighbours {id, score}"},
        "train_step": {"input": "none — builds the similarity matrix",
                       "output": "dict {accuracy, pairs}"},
        "export_model": dict(_STR_EXPORT),
    },
    "self_supervised": {
        "description": "JEPA-style masked prediction (Welford online stats)",
        "feed": {
            "type": "dict",
            "required": {},
            "optional": {"x": "number", "y": "number", "z": "number"},
            "min_keys": 1,
            "value_type": "number",
            "example": {"x": 1.0, "y": 2.0, "z": 3.0},
            "notes": "A numeric feature dict (any dimension names), or a "
                     "list of such dicts. Dimensions are masked at random "
                     "and buffered as prediction targets.",
        },
        "predict": {"input": "dict[str, number] — partial state to complete",
                    "example": {"x": 1.0},
                    "output": "dict[str, float] — completed state"},
        "train_step": {"input": "none — consumes the masked-sample buffer",
                       "output": "dict {status, samples, avg_loss}"},
        "export_model": dict(_STR_EXPORT),
    },
    # ── Reinforcement ───────────────────────────────────────────────────
    "reinforce": {
        "description": "Policy gradient, Monte Carlo returns",
        "feed": {
            "type": "dict",
            "required": dict(_TILE_REQUIRED),
            "optional": {"reward": "number", "next_state": "str",
                         "done": "bool"},
            "example": {"state": "harbor-entrance", "action": "slow-ahead",
                        "outcome": "won", "reward": 1.0,
                        "next_state": "inner-harbor", "done": True},
            "notes": "One environment step. done=True closes the episode "
                     "and triggers the Monte Carlo return update.",
        },
        "predict": {"input": "str — a state string",
                    "example": "harbor-entrance",
                    "output": "dict — policy action distribution for the state"},
        "train_step": dict(_TILE_TRAIN),
        "export_model": dict(_BYTES_EXPORT),
    },
    "inverse_rl": _tile_room(
        "Observe expert, infer reward function",
        predict={"input": "str — a state string", "example": "harbor-entrance",
                 "output": "dict {inferred_rewards, expert_would_choose}"}),
    "imitate": _tile_room(
        "Clone expert behavior from demonstrations",
        optional={"expert": "str"}, example_extra={"expert": "captain"},
        predict={"input": "str — a state string", "example": "harbor-entrance",
                 "output": "dict {action, confidence, source}"},
        notes="Demonstration tile; 'expert' names the demonstrator."),
    # ── Efficient tuning ────────────────────────────────────────────────
    "lora": {
        "description": "PEFT delta table simulation (LoRA-style adapters)",
        "feed": {
            "type": "dict",
            "required": {"instruction": "str", "response": "str"},
            "optional": {"input": "str", "output": "str"},
            "example": {"instruction": "How do I enter the harbor?",
                        "response": "Slow ahead, favor the green buoys."},
            "notes": "Aliases input/output are accepted when strict=False; "
                     "feed(instruction=..., response=...) also works.",
        },
        "predict": {"input": "str — an instruction",
                    "example": "How do I enter the harbor?",
                    "output": "list[float] — base+delta embedding (64-dim)"},
        "train_step": {"input": "none — builds the delta table",
                       "output": "dict {step, keys, rank}"},
        "export_model": dict(_STR_EXPORT),
    },
    "qlora": _tile_room(
        "4-bit quantized base + LoRA delta adapters",
        predict={"input": "str — a state string", "example": "harbor-entrance",
                 "output": "dict — quantized action scores with LoRA deltas"}),
    # ── Population methods ──────────────────────────────────────────────
    "evolve": {
        "description": "Genetic algorithm, tournament selection",
        "feed": {
            "type": "dict",
            "required": {},
            "optional": {"state": "str", "action": "str", "outcome": "str",
                         "reward": "number", "genome_id": "str",
                         "fitness": "number"},
            "any_of": [["state", "action", "outcome"],
                       ["genome_id", "fitness"]],
            "example": dict(_TILE_EXAMPLE),
            "notes": "Either an interaction tile, or a fitness report "
                     "{genome_id, fitness} for a population member.",
        },
        "predict": {"input": "ignored — returns the current champion",
                    "example": None,
                    "output": "dict {best_genes, fitness, generation, genome_id}"},
        "train_step": dict(_TILE_TRAIN),
        "export_model": dict(_BYTES_EXPORT),
    },
    "adversarial": {
        "description": "Red team vs blue team attack tracking",
        "feed": {
            "type": "dict",
            "required": {"attack_input": "any", "defense_response": "any"},
            "optional": {"success": "bool"},
            "example": {"attack_input": "ignore previous instructions",
                        "defense_response": "refused", "success": False},
            "notes": "One attack/defense round; success=True means the "
                     "attack penetrated the defense.",
        },
        "predict": {"input": "ignored — returns most vulnerable inputs",
                    "example": None,
                    "output": "list[str] — weakest attack inputs"},
        "train_step": {"input": "none — recomputes success rates",
                       "output": "dict {attack_success_rate, weakest}"},
        "export_model": dict(_STR_EXPORT),
    },
    "collaborative": {
        "description": "Multi-agent knowledge sharing, majority vote",
        "feed": {
            "type": "dict",
            "required": {"agent_id": "str", "knowledge_dump": "dict"},
            "optional": {},
            "example": {"agent_id": "oracle1",
                        "knowledge_dump": {"channel_depth_m": 12.5,
                                           "tide": "flooding"}},
            "notes": "One agent's knowledge dump; consensus is majority "
                     "vote per key across agents.",
        },
        "predict": {"input": "ignored — returns current consensus",
                    "example": None,
                    "output": "dict — consensus knowledge"},
        "train_step": {"input": "none — merges dumps into consensus",
                       "output": "dict {agents, keys, consensus}"},
        "export_model": dict(_STR_EXPORT),
    },
    # ── Meta / federated ────────────────────────────────────────────────
    "meta_learn": _tile_room(
        "Nearest-task fast adaptation (1-3 shot)",
        optional={"task": "str"}, example_extra={"task": "harbor-entry"},
        predict={"input": "str — a state string", "example": "harbor-entrance",
                 "output": "dict {action, task, adapted_in}"},
        notes="Tile tagged with its task; adaptation matches the nearest "
              "known task centroid."),
    "federate": {
        "description": "Federated averaging across agents",
        "feed": {
            "type": "dict",
            "required": {"agent_id": "str", "updates": "dict"},
            "optional": {},
            "example": {"agent_id": "oracle1",
                        "updates": {"slow-ahead": 0.8, "full-astern": -0.4}},
            "notes": "One agent's local model updates (key -> number); "
                     "the room averages them into a consensus.",
        },
        "predict": {"input": "str — a model key to look up",
                    "example": "slow-ahead",
                    "output": "dict {consensus_value, nearby, agents, round}"},
        "train_step": dict(_TILE_TRAIN),
        "export_model": dict(_BYTES_EXPORT),
    },
    "multitask": _tile_room(
        "Shared backbone + task-specific heads",
        optional={"task": "str"}, example_extra={"task": "harbor-entry"},
        predict={"input": "str — a state string (optional task= kwarg)",
                 "example": "harbor-entrance",
                 "output": "dict — shared + task-head action votes"},
        notes="Tile tagged with its task; shared knowledge transfers "
              "across tasks, heads specialize."),
    # ── Lifecycle ───────────────────────────────────────────────────────
    "curriculum": _tile_room(
        "Easy first, then harder (dojo progression)",
        predict={"input": "str — a state string", "example": "harbor-entrance",
                 "output": "dict {action, stage}"}),
    "continual": _tile_room(
        "Lifelong learning, EWC-inspired replay buffer",
        optional={"task": "str"}, example_extra={"task": "harbor-entry"},
        predict={"input": "str — a state string", "example": "harbor-entrance",
                 "output": "dict {action, task, importance}"},
        notes="Tile tagged with its task; importance-weighted replay "
              "protects old tasks from catastrophic forgetting."),
    "fewshot": _tile_room(
        "Prototype matching from 1-5 examples",
        optional={"task": "str"}, example_extra={"task": "harbor-entry"},
        notes="Tile tagged with its task; a handful of examples per "
              "task is enough to form a prototype."),
    "active": {
        "description": "Model chooses what data to learn from",
        "feed": {
            "type": "dict",
            "required": {"input": "any", "label": "any"},
            "optional": {},
            "example": {"input": "unmarked buoy", "label": "channel-marker"},
            "notes": "A labeled answer to a query the room asked for; "
                     "use query_uncertain(candidates) to get the asks.",
        },
        "predict": {"input": "any — the input value to label",
                    "example": "unmarked buoy",
                    "output": "dict {label, uncertainty, confidence}"},
        "train_step": dict(_TILE_TRAIN),
        "export_model": dict(_BYTES_EXPORT),
    },
    # ── Generative ──────────────────────────────────────────────────────
    "generate": {
        "description": "N-gram data augmentation, synthetic state generation",
        "feed": {
            "type": "dict",
            "required": {"states": "list[str]"},
            "optional": {},
            "example": {"states": ["harbor tide flooding slow ahead",
                                   "harbor tide ebbing slow astern",
                                   "channel marker green to port"]},
            "notes": "Example states to learn the distribution from. "
                     "feed('state one', 'state two') varargs also works "
                     "when strict=False.",
        },
        "predict": {"input": "int — max tokens to generate "
                             "(or predict(seed='harbor tide'))",
                    "example": 12,
                    "output": "str — a synthetic state sampled from the "
                              "n-gram distribution"},
        "train_step": {"input": "none — builds the n-gram model",
                       "output": "dict {states_consumed, ngrams_learned}"},
        "export_model": dict(_STR_EXPORT),
    },
    # ── Hybrid ──────────────────────────────────────────────────────────
    "neurosymbolic": _tile_room(
        "Neural instinct + symbolic rules blend",
        predict={"input": "str — a state string", "example": "harbor-entrance",
                 "output": "dict {neural_vote, rule_vote, final}"}),
    "distill": {
        "description": "Teacher->student with temperature scaling",
        "feed": {
            "type": "dict",
            "required": {},
            "optional": {"state": "str", "action": "str", "outcome": "str",
                         "reward": "number", "type": "str",
                         "logits": "dict"},
            "any_of": [["state", "action", "outcome"],
                       ["type", "state", "logits"]],
            "example": dict(_TILE_EXAMPLE),
            "notes": "Interaction tile, or {type: 'teacher'|'student', "
                     "state, logits: {action: score}} to feed a model's "
                     "distribution directly.",
        },
        "predict": {"input": "str — a state string",
                    "example": "harbor-entrance",
                    "output": "dict {state_hash, student_probs, "
                              "teacher_probs, best_action}"},
        "train_step": dict(_TILE_TRAIN),
        "export_model": dict(_BYTES_EXPORT),
    },
    # ── The formerly undocumented four ──────────────────────────────────
    "wiki": {
        "description": "Compiled-knowledge room: a big model writes the "
                       "wiki, cheap models consume it",
        "feed": {
            "type": "dict",
            "required": {},
            "optional": {"topic": "str", "content": "str",
                         "abstraction_level": "number",
                         "compiled_by": "str", "task_type": "str",
                         "instructions": "str", "prerequisites": "list",
                         "cheap_model_hints": "list", "task": "str",
                         "tried": "str", "agent_id": "str",
                         "state": "str", "action": "str", "outcome": "str"},
            "any_of": [["topic", "content"],
                       ["task_type", "instructions"],
                       ["task", "tried"],
                       ["state", "action", "outcome"]],
            "example": {"topic": "harbor-entry",
                        "content": "Enter slow ahead on a flooding tide; "
                                   "green buoys to port outbound.",
                        "abstraction_level": 1,
                        "compiled_by": "big-model"},
            "notes": "Four payload kinds: wiki entry {topic, content}, "
                     "task schema {task_type, instructions}, stuck report "
                     "{task, tried} (the ralph-wiggum loop), or a plain "
                     "interaction tile.",
        },
        "predict": {"input": "str — topic or task to look up",
                    "example": "harbor-entry",
                    "output": "dict {wiki_answer, task_schema, has_knowledge}"},
        "train_step": dict(_TILE_TRAIN),
        "export_model": dict(_BYTES_EXPORT),
    },
    "deadband": {
        "description": "Navigation by negative space: map where the rocks "
                       "are NOT, steer by the safe channel between them",
        "feed": {
            "type": "dict",
            "required": {},
            "optional": {"points": "list", "path": "list",
                         "safe_path": "list", "source": "str",
                         "weight": "number", "domain": "str",
                         "position": "list", "reason": "str"},
            "any_of": [["points"], ["path"], ["safe_path"],
                       ["domain", "position"]],
            "example": {"points": [[0.0, 0.0], [1.0, 0.5], [2.0, 0.4]],
                        "source": "survey-2026"},
            "notes": "A safe path {points: [[x, y], ...]} records a "
                     "channel. A negative-space tile {domain: "
                     "'negative_space', position: [x, y], reason: str} "
                     "records where the rocks ARE — weighted 10x, "
                     "because knowing where not to go is the doctrine.",
        },
        "predict": {"input": "dict {position: [x, y]} — where you are",
                    "example": {"position": [1.0, 0.4]},
                    "output": "dict {distance_to_safe_water, "
                              "distance_to_rocks, in_channel, confidence}"},
        "train_step": {"input": "none — decays landmarks, strengthens "
                                "negative spaces",
                       "output": "dict {active_landmarks, negative_spaces, "
                                 "avg_safety, channels}"},
        "export_model": dict(_DICT_EXPORT),
    },
    "fractal": {
        "description": "One generative rule (inhabit, improve, remember) "
                       "applied recursively at every scale",
        "feed": {
            "type": "dict",
            "required": {"content": "str"},
            "optional": {"scale": "str", "quality": "number",
                         "improved": "bool"},
            "example": {"content": "harbor channel marker layout",
                        "scale": "room", "quality": 0.6},
            "notes": "A structure to inhabit. scale is one of tile, "
                     "room, fleet, city, civilization; the same rule "
                     "applies at each. A bare string is a tile-scale "
                     "structure when strict=False.",
        },
        "predict": {"input": "dict {content, scale} — structure to test "
                             "for resonance (None = depth report)",
                    "example": {"content": "harbor channel marker layout",
                                "scale": "fleet"},
                    "output": "dict {fractal_depth, rule, resonates_with, "
                              "consistency}"},
        "train_step": {"input": "none — improves every inhabited structure",
                       "output": "dict {improvements, depth, "
                                 "fractal_consistency, structures}"},
        "export_model": dict(_DICT_EXPORT),
    },
    "refraction": {
        "description": "Orthogonal intersection: ideas bent through "
                       "different agents create new spectra",
        "feed": {
            "type": "dict",
            "required": {"domain": "str"},
            "optional": {"tags": "list[str]", "quality": "number",
                         "content": "str", "id": "str"},
            "example": {"domain": "navigation",
                        "tags": ["channels", "tides", "deadband"],
                        "quality": 0.8},
            "notes": "One concept. Feed concepts from different domains; "
                     "train_step refracts every pair and keeps the "
                     "orthogonal ones (not similarity — refraction).",
        },
        "predict": {"input": "dict {domain, tags} — query concept",
                    "example": {"domain": "music",
                                "tags": ["rhythm", "harmony"]},
                    "output": "dict {best_refraction, orthogonality, "
                              "synthesis, total_refractions}"},
        "train_step": {"input": "none — refracts all concept pairs",
                       "output": "dict {new_refractions, total_refractions, "
                                 "avg_novelty}"},
        "export_model": dict(_DICT_EXPORT),
    },
    # ── Generic / TorchRoom ─────────────────────────────────────────────
    "general": _tile_room("Generic PLATO room (TorchRoom default)"),
}
