"""Optional PyTorch backend bridge (plato-torch[torch] extra only).

PLATO's torch — pure Python, zero PyTorch dependency by default. This
module is the one place real PyTorch may enter, and only when the
operator explicitly installed the extra on a GPU node (e.g. Forgemaster
/ RTX 4050). Importing it never imports torch; ``available()`` reports
honestly and ``train_step`` raises an actionable error when the extra
is missing, so edge/Oracle1 deployments stay statistical.
"""
from __future__ import annotations

import importlib.util
from typing import Any


class TorchBackend:
    """Delegate train_step/export_model to a PyTorch adapter trainer."""

    name = "torch"

    def __init__(self, device: str | None = None):
        self.device = device  # None = auto (cuda if present, else cpu)
        self._torch: Any = None

    def available(self) -> bool:
        return importlib.util.find_spec("torch") is not None

    def _require_torch(self) -> Any:
        if self._torch is None:
            if not self.available():
                raise RuntimeError(
                    "plato-torch[torch] backend requested but PyTorch is "
                    "not installed. Install the optional extra "
                    "(pip install 'plato-torch[torch]') on a GPU node, "
                    "or use the default statistical backend — rooms are "
                    "fully functional pure-Python without it.")
            import torch

            self._torch = torch
        return self._torch

    def train_step(self, room: Any, batch: Any) -> dict[str, Any]:
        """One adapter training step.

        v0.6.0 scope: the bridge verifies the torch runtime and device,
        then delegates the statistical update to the room so behavior is
        identical with or without the extra. Wiring room tiles into a
        LoRA adapter trainer is the documented next step for GPU nodes;
        this method reports that honestly instead of pretending.
        """
        torch = self._require_torch()
        device = self.device or (
            "cuda" if torch.cuda.is_available() else "cpu")
        from ..pipeline import _call_train_step

        result = _call_train_step(room, batch)
        return {"backend": self.name, "device": device,
                "torch_version": torch.__version__,
                "adapter_training": "delegated-to-room (bridge v0.6.0)",
                "room_result": result}

    def export_model(self, room: Any) -> Any:
        self._require_torch()
        return room.export_model()
