"""Tests for the granuloma composite generator and its registration."""

from process_bigraph import Composite, gather_emitter_results
from process_bigraph.composite_generator import discover_generators
from viva_gransim import build_core
from viva_gransim.composites.granuloma import granuloma_abm


def test_generator_is_registered():
    gens = discover_generators()
    assert any("granuloma_abm" in name for name in gens), \
        f"granuloma_abm not discovered; got {list(gens)[:10]}"


def test_generator_builds_and_runs():
    core = build_core()
    doc = granuloma_abm(core=core, grid_size=20, seed=0, nfkb_activation=0.5, interval=60.0)
    assert doc["gransim"]["address"] == "local:GranSimReproductionProcess"
    sim = Composite({"state": doc}, core=core)
    sim.run(60.0 * 20)
    res = gather_emitter_results(sim)[("emitter",)]
    assert len(res) > 1
    assert "bacterial_load" in res[-1]
    assert "m1_fraction" in res[-1]


def test_offline_no_network():
    """The reproduction is pure Python/NumPy — nothing hits the network."""
    import socket
    orig = socket.socket

    def deny(*a, **k):
        raise AssertionError("network access attempted")

    socket.socket = deny
    try:
        core = build_core()
        doc = granuloma_abm(core=core, grid_size=16, seed=1, interval=60.0)
        Composite({"state": doc}, core=core).run(60.0 * 10)
    finally:
        socket.socket = orig
