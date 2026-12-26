"""PLATO-Torch training room presets."""

from .active import ActiveRoom
from .adversarial import AdversarialRoom
from .collaborative import CollaborativeRoom
from .continual import ContinualRoom
from .contrastive import ContrastiveRoom
from .curriculum import CurriculumRoom
from .deadband import DeadbandRoom
from .distill import DistillRoom
from .evolve import EvolveRoom
from .federate import FederateRoom
from .fewshot import FewshotRoom
from .fractal import FractalRoom
from .generate import GenerateRoom
from .imitate import ImitateRoom
from .inverse_rl import InverseRLRoom
from .lora_train import LoRARoom
from .meta_learn import MetaLearnRoom
from .multitask import MultitaskRoom
from .neurosymbolic import NeurosymbolicRoom
from .qlora import QLoRARoom
from .refraction import RefractionRoom
from .reinforce import ReinforceRoom
from .self_supervised import SelfSupervisedRoom
from .supervised import SupervisedRoom
from .wiki import WikiRoom

PRESET_MAP = {
    "reinforce": ReinforceRoom,
    "evolve": EvolveRoom,
    "distill": DistillRoom,
    "active": ActiveRoom,
    "curriculum": CurriculumRoom,
    "imitate": ImitateRoom,
    "neurosymbolic": NeurosymbolicRoom,
    "continual": ContinualRoom,
    "fewshot": FewshotRoom,
    "supervised": SupervisedRoom,
    "contrastive": ContrastiveRoom,
    "self_supervised": SelfSupervisedRoom,
    "lora": LoRARoom,
    "meta_learn": MetaLearnRoom,
    "federate": FederateRoom,
    "inverse_rl": InverseRLRoom,
    "multitask": MultitaskRoom,
    "qlora": QLoRARoom,
    "generate": GenerateRoom,
    "adversarial": AdversarialRoom,
    "collaborative": CollaborativeRoom,
    "wiki": WikiRoom,
    "deadband": DeadbandRoom,
    "fractal": FractalRoom,
    "refraction": RefractionRoom,
}
