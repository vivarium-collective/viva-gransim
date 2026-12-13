"""viva-gransim — a process-bigraph reproduction of the Kirschner-lab GranSim
TB-granuloma microcompartment lattice ABM.

The upstream GranSim C++ engine is not publicly buildable, so this package
provides ``GranSimReproductionProcess``, a clean-room re-implementation of its
published design in portable Python/NumPy. See ``processes`` for the full
provenance and divergence notes."""

from .processes import GranSimReproductionProcess
from .core import build_core
from . import composites  # noqa: F401  (registers composite generators)
from .composites import granuloma_abm

__all__ = ["GranSimReproductionProcess", "build_core", "granuloma_abm"]
