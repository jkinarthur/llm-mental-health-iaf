"""IAF-OPT: Intervention Alignment Failure Optimisation Framework."""

from .pipeline import IAFOptPipeline
from .encoder import StateEncoder
from .retrieval import ResourceRetriever
from .scoring import ScoringModule
from .optimizer import ConstrainedOptimizer
from .safety import SafetyGate
from .evaluation import Evaluator

__version__ = "1.0.0"
__all__ = [
    "IAFOptPipeline",
    "StateEncoder",
    "ResourceRetriever",
    "ScoringModule",
    "ConstrainedOptimizer",
    "SafetyGate",
    "Evaluator",
]
