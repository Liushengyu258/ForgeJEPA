"""Import all built-in module categories so decorators populate the Registries."""

from src.modules import auxiliaries, encoders, memory, predictors, regularizers, stochastic
from src.modules.registry import (
    AUXILIARIES,
    ENCODERS,
    MEMORIES,
    PREDICTORS,
    REGULARIZERS,
    STOCHASTIC_MODULES,
)

__all__ = [
    "ENCODERS",
    "PREDICTORS",
    "REGULARIZERS",
    "MEMORIES",
    "STOCHASTIC_MODULES",
    "AUXILIARIES",
    "encoders",
    "predictors",
    "regularizers",
    "memory",
    "stochastic",
    "auxiliaries",
]
