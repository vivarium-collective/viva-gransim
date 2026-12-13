"""Core builder — registers viva-gransim's Process so it resolves regardless of
how the editable install was made (standard pip auto-discovery OR uv-build/pixi,
which miss `packages_distributions()`). See docs/conventions/discovery.md."""

from process_bigraph import allocate_core

from .processes import GranSimReproductionProcess


def build_core(core=None):
    if core is None:
        core = allocate_core()
    core.register_link("GranSimReproductionProcess", GranSimReproductionProcess)
    return core
