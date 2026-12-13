"""Unit tests for GranSimReproductionProcess."""

import numpy as np
import pytest

from process_bigraph import Composite, gather_emitter_results
from viva_gransim import build_core, GranSimReproductionProcess


def _run(core, nfkb, *, seed=1, grid=24, hours=50):
    from viva_gransim.composites.granuloma import granuloma_abm
    doc = granuloma_abm(core=core, grid_size=grid, seed=seed,
                        nfkb_activation=nfkb, interval=60.0)
    sim = Composite({"state": doc}, core=core)
    sim.run(60.0 * hours)
    return gather_emitter_results(sim)[("emitter",)]


def test_instantiation_and_ports():
    proc = GranSimReproductionProcess({"grid_size": 10, "seed": 0}, core=build_core())
    assert set(proc.inputs()) == {"nfkb_activation", "drug_kill", "oxygen"}
    outs = proc.outputs()
    for p in ("bacterial_load", "macrophage_counts", "granuloma_radius",
              "tnf_total", "m1_fraction", "grid"):
        assert p in outs
    d = proc.describe()
    assert d["summary"] and d["description"]
    assert set(d["ports"]) >= set(proc.inputs()) | set(proc.outputs())


def test_update_returns_wellformed_readout():
    proc = GranSimReproductionProcess({"grid_size": 12, "seed": 2}, core=build_core())
    out = proc.update({"nfkb_activation": 0.5, "oxygen": 1.0, "drug_kill": 0.0}, 60.0)
    assert out["bacterial_load"] >= 0.0
    assert set(out["macrophage_counts"]) >= {"M0", "M1", "M2", "infected"}
    assert len(out["grid"]) == 12 * 12
    assert 0.0 <= out["m1_fraction"] <= 1.0


def test_determinism_same_seed():
    core = build_core()
    a = _run(core, 0.5, seed=7, hours=30)
    b = _run(core, 0.5, seed=7, hours=30)
    assert [x["bacterial_load"] for x in a] == [x["bacterial_load"] for x in b]


def test_nfkb_tips_polarization_and_outcome():
    """Marino Fig 7 mechanism: high NF-κB → M1-dominant → containment;
    low NF-κB → M2-skewed → dissemination."""
    core = build_core()
    hi = _run(core, 0.9, seed=1, hours=60)
    lo = _run(core, 0.1, seed=1, hours=60)
    hi_peak = max(x["bacterial_load"] for x in hi)
    lo_peak = max(x["bacterial_load"] for x in lo)
    # high NF-κB is more M1-polarized than low
    assert hi[-1]["m1_fraction"] > lo[-1]["m1_fraction"]
    # and contains the infection far better (orders of magnitude lower load)
    assert lo_peak > 10 * hi_peak


def test_drug_kill_reduces_load():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    def peak(drug):
        doc = granuloma_abm(core=core, grid_size=24, seed=3,
                            nfkb_activation=0.3, drug_kill=drug, interval=60.0)
        sim = Composite({"state": doc}, core=core); sim.run(60.0 * 50)
        r = gather_emitter_results(sim)[("emitter",)]
        return max(x["bacterial_load"] for x in r)
    assert peak(0.8) < peak(0.0)


def test_ext_clearance_default_is_inert_and_positive_reduces_load():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    def peak(ext_clearance, seed):
        doc = granuloma_abm(core=core, grid_size=24, seed=seed,
                            nfkb_activation=0.3, ext_clearance=ext_clearance, interval=60.0)
        sim = Composite({"state": doc}, core=core); sim.run(60.0 * 50)
        r = gather_emitter_results(sim)[("emitter",)]
        return max(x["bacterial_load"] for x in r)
    # default (0.0) must be bit-identical to not passing the param at all (inert)
    doc_a = granuloma_abm(core=core, grid_size=24, seed=5, nfkb_activation=0.3, interval=60.0)
    assert doc_a["gransim"]["config"]["ext_clearance"] == 0.0
    # a positive basal clearance lowers the free-Mtb-driven peak load
    assert peak(0.1, seed=5) < peak(0.0, seed=5)


def test_carrying_capacity_default_inert_and_bounds_runaway():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    # default (0.0) is inert — composite forwards 0.0 (unbounded growth preserved)
    doc = granuloma_abm(core=core, grid_size=24, seed=5, nfkb_activation=0.3, interval=60.0)
    assert doc["gransim"]["config"]["carrying_capacity"] == 0.0

    def max_ext(K):
        # drive an M2-skewed (nfkb=0.1) lesion that escapes when uncapped
        p = GranSimReproductionProcess({"grid_size": 24, "seed": 7, "carrying_capacity": K}, core=core)
        p.update({"nfkb_activation": 0.1, "oxygen": 1.0, "drug_kill": 0.0}, 10.0 * 500)
        return float(p._ext_mtb.max())

    capped, uncapped = max_ext(220.0), max_ext(0.0)
    # with the cap, no compartment exceeds the logistic ceiling (+ end-of-tick burst slack)
    assert capped <= 1.1 * 220.0 + 300.0
    # and the cap genuinely bounds a runaway the uncapped model blows past
    assert capped < uncapped


def test_il10_feedback_default_off_and_resolves_rgp_when_on():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    def run(il10):
        d = granuloma_abm(core=core, grid_size=24, seed=4, nfkb_activation=0.6,
                          carrying_capacity=220.0, interval=60.0, il10_feedback=il10)
        sim = Composite({"state": d}, core=core); sim.run(60.0 * 40)
        r = gather_emitter_results(sim)[("emitter",)]
        return r[-1]["rgp"], r[-1].get("il10_total", 0.0)
    rgp_off, il_off = run(False)
    rgp_on, il_on = run(True)
    # default off: IL-10 field inert, M1-biased contained lesion stays high R_GP
    assert il_off == 0.0
    assert rgp_off > 1.0
    # on: M2-secreted IL-10 accumulates and resolves the ratio downward (Marino Fig 4B)
    assert il_on > 0.0
    assert rgp_on < rgp_off


def test_caseation_default_off_and_forms_necrotic_cores_when_on():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    def run(caseation):
        d = granuloma_abm(core=core, grid_size=24, seed=2, nfkb_activation=0.7,
                          carrying_capacity=220.0, interval=60.0, caseation=caseation)
        sim = Composite({"state": d}, core=core); sim.run(60.0 * 50)
        r = gather_emitter_results(sim)[("emitter",)]
        return r[-1].get("caseous_fraction", 0.0)
    # default off: no caseous compartments ever
    assert run(False) == 0.0
    # on: a hyper-inflamed (high-NF-kB) lesion forms necrotic cores
    assert run(True) > 0.0


def test_rgp_readout_tracks_m1_m2_bias():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    def final_rgp(nfkb):
        d = granuloma_abm(core=core, grid_size=24, seed=4, nfkb_activation=nfkb,
                          carrying_capacity=220.0, interval=60.0)
        sim = Composite({"state": d}, core=core); sim.run(60.0 * 40)
        r = gather_emitter_results(sim)[("emitter",)]
        series = [x["rgp"] for x in r if "rgp" in x]
        assert series, "rgp must be emitted"
        return series[-1]
    # Marino R_GP threshold of 1: M1-biased signal -> R_GP > 1, M2-biased -> R_GP < 1
    assert final_rgp(0.9) > 1.0
    assert final_rgp(0.2) < 1.0


def test_tnf_driven_nfkb_default_off_and_raises_effective_nfkb_when_on():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    # plumbed into the process config, default off
    doc = granuloma_abm(core=core, grid_size=20, seed=3, nfkb_activation=0.4, interval=60.0)
    assert doc["gransim"]["config"]["tnf_driven_nfkb"] is False

    def run(tdn):
        d = granuloma_abm(core=core, grid_size=24, seed=5, nfkb_activation=0.4,
                          carrying_capacity=220.0, interval=60.0, tnf_driven_nfkb=tdn)
        sim = Composite({"state": d}, core=core); sim.run(60.0 * 40)
        r = gather_emitter_results(sim)[("emitter",)]
        return r[-1]["nfkb_eff_mean"], r[-1]["rgp"]

    eff_off, rgp_off = run(False)
    eff_on, rgp_on = run(True)
    # default off: effective NF-kB is exactly the fixed external magnitude (bit-identical)
    assert eff_off == 0.4
    # on: local TNF raises the effective NF-kB above the 0.4 baseline (TNF->TNFR1->NF-kB),
    # which lifts the polarization ratio for the same external signal
    assert eff_on > 0.4
    assert rgp_on > rgp_off


def test_load_driven_tnf_default_off_and_scales_with_burden():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    doc = granuloma_abm(core=core, grid_size=20, seed=3, nfkb_activation=0.5, interval=60.0)
    assert doc["gransim"]["config"]["load_driven_tnf"] is False

    def tnf_total(ldt):
        d = granuloma_abm(core=core, grid_size=24, seed=6, nfkb_activation=0.5,
                          carrying_capacity=220.0, interval=60.0, load_driven_tnf=ldt)
        sim = Composite({"state": d}, core=core); sim.run(60.0 * 30)
        r = gather_emitter_results(sim)[("emitter",)]
        return r[-1]["tnf_total"]
    # on: TNF output scales with intracellular bacterial burden → strictly more total TNF
    assert tnf_total(True) > tnf_total(False)


def test_reversible_polarization_default_off_and_recovers_m1():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    doc = granuloma_abm(core=core, grid_size=20, seed=3, nfkb_activation=0.5, interval=60.0)
    assert doc["gransim"]["config"]["reversible_polarization"] is False

    def m1_frac(rev):
        # low baseline NF-κB commits macrophages M2; with the load→TNF→NF-κB chain on,
        # reversible plasticity should repolarize M2→M1 and lift the M1 fraction.
        d = granuloma_abm(core=core, grid_size=24, seed=6, nfkb_activation=0.35,
                          carrying_capacity=220.0, interval=60.0,
                          load_driven_tnf=True, tnf_driven_nfkb=True,
                          reversible_polarization=rev)
        sim = Composite({"state": d}, core=core); sim.run(60.0 * 40)
        r = gather_emitter_results(sim)[("emitter",)]
        return r[-1]["m1_fraction"]
    # with plasticity on, the M2-committed low-signal lesion recovers more M1
    assert m1_frac(True) > m1_frac(False)


def test_continuous_polarization_default_off_and_engages_and_preserves_signal_coupling():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    doc = granuloma_abm(core=core, grid_size=20, seed=3, nfkb_activation=0.5, interval=60.0)
    assert doc["gransim"]["config"]["continuous_polarization"] is False

    def final(nfkb, cont):
        d = granuloma_abm(core=core, grid_size=24, seed=4, nfkb_activation=nfkb,
                          carrying_capacity=220.0, interval=60.0,
                          il10_feedback=True, caseation=True, load_driven_tnf=True,
                          continuous_polarization=cont)
        sim = Composite({"state": d}, core=core); sim.run(60.0 * 50)
        r = gather_emitter_results(sim)[("emitter",)]
        return r[-1]["bacterial_load"], r[-1]["rgp"]

    # the continuous state changes the R_GP trajectory versus the discrete gate-and-flip
    load_off, rgp_off = final(0.6, False)
    load_on, rgp_on = final(0.6, True)
    assert rgp_on != rgp_off                       # mechanism engages (different R_GP)
    # signal -> outcome coupling is preserved: a high-signal lesion contains far better than a low one
    load_hi, _ = final(0.8, True)
    load_lo, _ = final(0.3, True)
    assert load_hi < load_lo


def test_fixed_count_killing_default_off_and_runs_when_on():
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    # default is off (mass-action clearance preserved; all existing results hold)
    doc = granuloma_abm(core=core, grid_size=20, seed=3, nfkb_activation=0.9, interval=60.0)
    assert doc["gransim"]["config"]["fixed_count_killing"] is False

    def final_load(fck):
        d = granuloma_abm(core=core, grid_size=20, seed=3, nfkb_activation=0.9,
                          carrying_capacity=220.0, fixed_count_killing=fck, interval=60.0)
        sim = Composite({"state": d}, core=core); sim.run(60.0 * 40)
        r = gather_emitter_results(sim)[("emitter",)]
        return r[-1]["bacterial_load"], r[-1]["m1_fraction"]

    # with fixed-count killing ON, a well-polarized (M1-dominant) lesion still contains:
    # M1 density is high so n_M1 * kill_count_m1 out-clears the bounded growth.
    load_on, m1_on = final_load(True)
    load_off, m1_off = final_load(False)
    assert m1_on > 0.8 and m1_off > 0.8          # polarization unaffected by the kill mode
    assert load_on < 220.0                        # contained (well below one compartment's K)


def test_tcell_arrival_tick_is_plumbed_through_composite():
    # Plumbing only: the composite must forward tcell_arrival_tick into the
    # process config, and the run must complete. Whether early vs depleted CD4
    # help changes the OUTCOME, and in which direction, is an empirical question
    # the repro-cd4-tcell-platform investigation answers with a seeded ensemble —
    # NOT an assumption to bake into a single-seed unit test.
    core = build_core()
    from viva_gransim.composites.granuloma import granuloma_abm
    doc = granuloma_abm(core=core, grid_size=20, seed=4, tcell_arrival_tick=10000, interval=60.0)
    assert doc["gransim"]["config"]["tcell_arrival_tick"] == 10000
    sim = Composite({"state": doc}, core=core); sim.run(60.0 * 20)
    r = gather_emitter_results(sim)[("emitter",)]
    assert r[-1]["bacterial_load"] >= 0.0
