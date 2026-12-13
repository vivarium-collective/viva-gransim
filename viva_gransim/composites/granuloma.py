"""Composite generators for the GranSim-reproduction granuloma ABM.

All composites default to the **reproduction** process (``GranSimReproductionProcess``),
tagged "(reproduction)" in their descriptions — they run anywhere. There is no
real-tool composite because the upstream GranSim engine is not publicly
buildable (see ``viva_gransim.processes`` module docstring)."""

from process_bigraph.composite_generator import composite_generator

_EMIT = {
    "bacterial_load": "float",
    "macrophage_counts": "map[float]",
    "tcell_count": "float",
    "granuloma_radius": "float",
    "tnf_total": "float",
    "il10_total": "float",
    "caseous_fraction": "float",
    "m1_fraction": "float",
    "rgp": "float",
}


def _granuloma_document(*, grid_size, seed, nfkb_activation, oxygen, drug_kill,
                        init_resting, kill_prob_m1, interval, tcell_arrival_tick,
                        ext_clearance, carrying_capacity, fixed_count_killing,
                        il10_feedback=False, caseation=False):
    """Build the standalone granuloma-ABM state document."""
    return {
        "gransim": {
            "_type": "process",
            "address": "local:GranSimReproductionProcess",
            "config": {
                "grid_size": int(grid_size),
                "seed": int(seed),
                "init_resting": int(init_resting),
                "kill_prob_m1": float(kill_prob_m1),
                "tcell_arrival_tick": int(tcell_arrival_tick),
                "ext_clearance": float(ext_clearance),
                "carrying_capacity": float(carrying_capacity),
                "fixed_count_killing": bool(fixed_count_killing),
                "il10_feedback": bool(il10_feedback),
                "caseation": bool(caseation),
            },
            "interval": float(interval),
            # Constant environment inputs held in sibling stores; a multiscale
            # composite would instead wire nfkb_activation to a signaling process.
            "inputs": {
                "nfkb_activation": ["nfkb_activation"],
                "oxygen": ["oxygen"],
                "drug_kill": ["drug_kill"],
            },
            "outputs": {
                "bacterial_load": ["bacterial_load"],
                "macrophage_counts": ["macrophage_counts"],
                "tcell_count": ["tcell_count"],
                "granuloma_radius": ["granuloma_radius"],
                "tnf_total": ["tnf_total"],
                "il10_total": ["il10_total"],
                "caseous_fraction": ["caseous_fraction"],
                "m1_fraction": ["m1_fraction"],
                "rgp": ["rgp"],
                "grid": ["grid"],
            },
        },
        "nfkb_activation": float(nfkb_activation),
        "oxygen": float(oxygen),
        "drug_kill": float(drug_kill),
        "emitter": {
            "_type": "step",
            "address": "local:RAMEmitter",
            "config": {"emit": _EMIT},
            "inputs": {k: [k] for k in _EMIT},
        },
    }


@composite_generator(
    name="granuloma_abm",
    description="TB granuloma microcompartment lattice ABM (GranSim reproduction) — "
                "macrophage/T-cell/Mtb agents with M1/M2 polarization; the nfkb_activation "
                "knob tips containment vs dissemination (Marino Fig 7 mechanism).",
    parameters={
        "grid_size": {"type": "integer", "default": 40, "description": "Lattice edge (compartments)"},
        "seed": {"type": "integer", "default": 0, "description": "RNG seed"},
        "nfkb_activation": {"type": "float", "default": 0.5,
                            "description": "NF-κB activation 0..1; higher → more M1 → better containment"},
        "oxygen": {"type": "float", "default": 1.0, "description": "Tissue oxygen 1 normoxic..0 anoxic"},
        "drug_kill": {"type": "float", "default": 0.0, "description": "Lumped antibiotic kill 0..1/tick"},
        "init_resting": {"type": "integer", "default": 50, "description": "Initial resting macrophages"},
        "kill_prob_m1": {"type": "float", "default": 0.9, "description": "M1 per-tick Mtb kill probability"},
        "interval": {"type": "float", "default": 60.0, "description": "Minutes advanced per composite tick"},
        "tcell_arrival_tick": {"type": "integer", "default": 30,
                               "description": "Tick at which adaptive (CD4/Tgam) immunity begins recruiting; "
                                              "set beyond the run to model CD4 depletion"},
        "ext_clearance": {"type": "float", "default": 0.0,
                          "description": "Basal per-tick clearance of free extracellular Mtb (0 = off)"},
        "carrying_capacity": {"type": "float", "default": 0.0,
                              "description": "Per-compartment extracellular-Mtb carrying capacity (GranSim; "
                                             "Sershen 2016 K≈220). 0 = off (unbounded growth); >0 = logistic "
                                             "growth + excess dispersal, bounding the stochastic-escape tail."},
        "fixed_count_killing": {"type": "boolean", "default": False,
                                "description": "GranSim fixed-count killing (Sershen 2016 Table 2: M1 kills ≤10, "
                                               "resting ≤2 bacteria/tick) instead of fractional. False = off "
                                               "(mass-action). True makes containment density-dependent on M1 count."},
        "il10_feedback": {"type": "boolean", "default": False,
                          "description": "IL-10/STAT3 anti-inflammatory resolution arm (Marino 2015 Fig 4B): M2 "
                                         "macrophages secrete IL-10 that raises the anti-inflammatory drive and "
                                         "suppresses TNF. False = off. True couples R_GP to the local TNF/IL-10 "
                                         "balance so contained lesions resolve (Fig 4A crossover)."},
        "caseation": {"type": "boolean", "default": False,
                      "description": "Caseation/necrosis — the immunopathology cost of sustained inflammation "
                                     "(GranSim; Marino 2015). Sustained high TNF + bursting turns a compartment "
                                     "caseous (no killing → Mtb reservoir), making hyper-inflammation detrimental "
                                     "(the over-inflammation cost behind Fig 4A's late crossover). False = off."},
    },
)
def granuloma_abm(core=None, *, grid_size=40, seed=0, nfkb_activation=0.5, oxygen=1.0,
                  drug_kill=0.0, init_resting=50, kill_prob_m1=0.9, interval=60.0,
                  tcell_arrival_tick=30, ext_clearance=0.0, carrying_capacity=0.0,
                  fixed_count_killing=False, il10_feedback=False, caseation=False):
    return _granuloma_document(
        grid_size=grid_size, seed=seed, nfkb_activation=nfkb_activation, oxygen=oxygen,
        drug_kill=drug_kill, init_resting=init_resting, kill_prob_m1=kill_prob_m1,
        interval=interval, tcell_arrival_tick=tcell_arrival_tick, ext_clearance=ext_clearance,
        carrying_capacity=carrying_capacity, fixed_count_killing=fixed_count_killing,
        il10_feedback=il10_feedback, caseation=caseation,
    )
