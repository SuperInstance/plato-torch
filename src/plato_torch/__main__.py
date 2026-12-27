"""plato-torch CLI — inspect rooms from the shell.

PLATO's torch — pure Python, zero PyTorch dependency.

    python -m plato_torch list            # all 25 presets + descriptions
    python -m plato_torch schema <preset> # exact input/output contract
    python -m plato_torch demo <preset>   # 5-step smoke test + sentiment

Also installed as the ``plato-torch`` console script.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any

from .pipeline import _call_predict, _call_train_step
from .presets import PRESET_MAP
from .schemas import PRESET_SCHEMAS


def _cmd_list(_args: argparse.Namespace) -> int:
    print(f"{len(PRESET_MAP)} presets (pure Python, zero dependencies):\n")
    for name in sorted(PRESET_MAP):
        desc = PRESET_SCHEMAS[name]["description"]
        print(f"  {name:18s} {PRESET_MAP[name].__name__:22s} {desc}")
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    room = _make_room(args.preset)
    print(json.dumps(room.schema(), indent=2))
    return 0


def _make_room(preset: str) -> Any:
    if preset not in PRESET_MAP:
        raise SystemExit(
            f"unknown preset {preset!r}; choose from: "
            + ", ".join(sorted(PRESET_MAP)))
    return PRESET_MAP[preset](f"cli-{preset}")


def _cmd_demo(args: argparse.Namespace) -> int:
    # Rooms create ensign/tile dirs relative to cwd; demo in a temp dir
    # so the caller's working tree stays clean.
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="plato-torch-demo-") as tmp:
        os.chdir(tmp)
        try:
            room = _make_room(args.preset)
            print(f"demo: {args.preset} ({type(room).__name__}) — "
                  f"{PRESET_SCHEMAS[args.preset]['description']}")
            payload = room.example_payload()
            print(f"example payload: {json.dumps(payload)}")
            for step in range(1, 6):
                result = room.feed(room.example_payload(), strict=True)
                print(f"  feed {step}/5 -> {result}")
            batch = room.export_tiles() or [payload]
            print(f"  train_step -> {_call_train_step(room, batch)}")
            predict_example = room.schema()["predict"]["example"]
            print(f"  predict({predict_example!r}) -> "
                  f"{_call_predict(room, predict_example)}")
            sentiment = room.sentiment.read()
            print("  sentiment: " + ", ".join(
                f"{k}={v:.2f}" for k, v in sentiment.items())
                + f" [{room.sentiment.read_compound()}]")
            print(f"  sentiment_history: "
                  f"{len(room.sentiment_history())} snapshots")
        finally:
            os.chdir(cwd)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="plato-torch",
        description="PLATO's torch — self-training rooms, pure Python, "
                    "zero PyTorch dependency.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list all 25 presets with descriptions")
    schema_p = sub.add_parser("schema", help="print a preset's contract")
    schema_p.add_argument("preset")
    demo_p = sub.add_parser("demo", help="5-step smoke test with "
                                         "sentiment readout")
    demo_p.add_argument("preset")
    args = parser.parse_args(argv)
    handler = {"list": _cmd_list, "schema": _cmd_schema,
               "demo": _cmd_demo}[args.command]
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
