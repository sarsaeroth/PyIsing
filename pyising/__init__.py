"""PyIsing: Ising spin-glass formulations of NP problems (after Lucas, arXiv:1302.5843)."""

from .simulation import MissingHamiltonianError, NotExecutedError, Simulation
from .spinglass import (
    GRAPH_PROBLEMS,
    SET_PROBLEMS,
    InvalidGraphError,
    InvalidParameterError,
    InvalidProblemError,
    InvalidSetError,
    SpinGlass,
)

__version__ = "0.1.0"

__all__ = [
    "SpinGlass",
    "Simulation",
    "GRAPH_PROBLEMS",
    "SET_PROBLEMS",
    "InvalidGraphError",
    "InvalidSetError",
    "InvalidProblemError",
    "InvalidParameterError",
    "MissingHamiltonianError",
    "NotExecutedError",
]
