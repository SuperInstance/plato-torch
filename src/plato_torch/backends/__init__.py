"""Pluggable training backends for plato-torch rooms.

PLATO's torch — pure Python, zero PyTorch dependency by default.

Rooms are pure-Python statistical tables unless a backend says otherwise:

- ``statistical`` (default): the built-in zero-dependency behavior.
- ``torch``: delegate to a real PyTorch/LoRA adapter trainer, available
  only when the optional extra is installed (``pip install
  plato-torch[torch]``) on a GPU node. Importing this package never
  imports torch; the backend checks at use time and fails with an
  actionable message when the extra is missing.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class RoomBackend(Protocol):
    """What a room needs from a training backend."""

    name: str

    def available(self) -> bool:
        """True when this backend can actually train right now."""
        ...

    def train_step(self, room: Any, batch: Any) -> dict[str, Any]:
        """One training step for ``room`` on ``batch``."""
        ...

    def export_model(self, room: Any) -> Any:
        """Serialize the room's trained artifact."""
        ...


class StatisticalBackend:
    """Default backend: rooms train themselves, pure Python, anywhere."""

    name = "statistical"

    def available(self) -> bool:
        return True

    def train_step(self, room: Any, batch: Any) -> dict[str, Any]:
        from ..pipeline import _call_train_step

        return _call_train_step(room, batch)

    def export_model(self, room: Any) -> Any:
        return room.export_model()


def get_backend(name: str = "statistical") -> RoomBackend:
    """Return a backend by name ('statistical' or 'torch')."""
    if name == "statistical":
        return StatisticalBackend()
    if name == "torch":
        from .torch_backend import TorchBackend

        return TorchBackend()
    raise ValueError(f"unknown backend {name!r}; "
                     "choose 'statistical' or 'torch'")


__all__ = ["RoomBackend", "StatisticalBackend", "get_backend"]
