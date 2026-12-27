"""plato-torch — PLATO's torch: self-training rooms for PLATO.

Pure Python, zero PyTorch dependency (optional plato-torch[torch]
backend aside). 25 training methods, one uniform room contract.
"""
__version__ = "0.6.0"

from .contract import RoomContractMixin
from .pipeline import RoomPipeline
from .presets import PRESET_MAP
from .room_base import RoomBase
from .schemas import PRESET_SCHEMAS

__all__ = [
    "PRESET_MAP",
    "PRESET_SCHEMAS",
    "RoomBase",
    "RoomContractMixin",
    "RoomPipeline",
    "__version__",
]
