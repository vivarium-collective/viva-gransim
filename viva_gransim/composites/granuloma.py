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
    "nfkb_eff_mean": "float",
}


def _granuloma_document(*, grid_size, seed, nfkb_activation, oxygen, drug_kill,
                        init_resting, kill_prob_m1, interval, tcell_arrival_tick,
                        ext_clearance, carrying_capacity, fixed_count_killing,
                        il10_feedback=False, caseation=False,
                        tnf_driven_nfkb=False, tnf_nfkb_k=3.0,
                        load_driven_tnf=False, tnf_load_ref=10.0,
                        reversible_polarization=False, repol_prob=0.25,
                        continuous_polarization=False, polar_relax=0.3, polar_stim_k=5.0, polar_rest_band=0.1, polar_decay_frac=1.0):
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
                "tnf_driven_nfkb": bool(tnf_driven_nfkb),
                "tnf_nfkb_k": float(tnf_nfkb_k),
                "load_driven_tnf": bool(load_driven_tnf),
                "tnf_load_ref": float(tnf_load_ref),
                "reversible_polarization": bool(reversible_polarization),
                "repol_prob": float(repol_prob),
                "continuous_polarization": bool(continuous_polarization),
                "polar_relax": float(polar_relax),
                "polar_stim_k": float(polar_stim_k),
                "polar_rest_band": float(polar_rest_band),
                "polar_decay_frac": float(polar_decay_frac),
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
                "nfkb_eff_mean": ["nfkb_eff_mean"],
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
        "tnf_driven_nfkb": {"type": "boolean", "default": False,
                            "description": "TNF->TNFR1->NF-kB autocrine/paracrine drive (Marino 2015): local TNF "
                                           "raises the effective NF-kB activation per compartment, so nfkb_activation "
                                           "is a baseline/floor rather than a fixed magnitude. False = off. True lets a "
                                           "sustained-TNF lesion self-sustain a high R_GP (the Fig 4A late branch)."},
        "tnf_nfkb_k": {"type": "float", "default": 3.0,
                       "description": "Half-saturation local TNF for the TNF->NF-kB response (reuses the model's "
                                      "high-TNF scale = caseation_tnf_threshold; neutral, not fit to a curve)."},
        "load_driven_tnf": {"type": "boolean", "default": False,
                            "description": "TNF output scales with a macrophage's intracellular bacterial burden "
                                           "(tnf_prod *= 1 + intra/ref). False = off (fixed tnf_secrete). True makes a "
                                           "failing high-load lesion inflame more, supplying the load->TNF link."},
        "tnf_load_ref": {"type": "float", "default": 10.0,
                         "description": "Reference intracellular load for load-driven TNF (= chronic_threshold; neutral)."},
        "reversible_polarization": {"type": "boolean", "default": False,
                                    "description": "Bidirectional macrophage plasticity: an already-polarized mac can flip "
                                                   "M2<->M1 each tick on the current local drives (rate repol_prob). False = "
                                                   "off (one-way commitment). True lets a lesion whose NF-kB rises repolarize "
                                                   "M2->M1 and recover a high R_GP."},
        "repol_prob": {"type": "float", "default": 0.25,
                       "description": "Per-tick repolarization rate for reversible_polarization (same scale as activate_prob)."},
        "continuous_polarization": {"type": "boolean", "default": False,
                                    "description": "Continuous, history-dependent polarization state with stimulus-withdrawal "
                                                   "resolution (a reduced analog of Marino's ODE macrophage), superseding the "
                                                   "discrete gate-and-flip. Each mac's R_MP relaxes toward a TNF-gated target so a "
                                                   "cleared lesion resolves toward rest while a sustained-TNF lesion stays polarized. "
                                                   "False = off (discrete). The model-class step for the Fig 4A crossover."},
        "polar_relax": {"type": "float", "default": 0.3,
                        "description": "Per-tick relaxation rate of the continuous polarization toward its target (memory ~1/relax ticks)."},
        "polar_stim_k": {"type": "float", "default": 5.0,
                         "description": "Antigen (bacterial-load) half-saturation of the continuous-polarization stimulus gate (= init_intra_mtb; neutral)."},
        "polar_rest_band": {"type": "float", "default": 0.1,
                            "description": "|R_MP-1| within this band counts as unpolarized/resting and is excluded from R_GP (continuous mode)."},
        "polar_decay_frac": {"type": "float", "default": 1.0,
                             "description": "Hysteresis: downward (resolving) relaxation rate = polar_relax * this. <1 makes polarization sticky (calibration knob); 1.0 is symmetric/un-fit."},
    },
)
def granuloma_abm(core=None, *, grid_size=40, seed=0, nfkb_activation=0.5, oxygen=1.0,
                  drug_kill=0.0, init_resting=50, kill_prob_m1=0.9, interval=60.0,
                  tcell_arrival_tick=30, ext_clearance=0.0, carrying_capacity=0.0,
                  fixed_count_killing=False, il10_feedback=False, caseation=False,
                  tnf_driven_nfkb=False, tnf_nfkb_k=3.0,
                  load_driven_tnf=False, tnf_load_ref=10.0,
                  reversible_polarization=False, repol_prob=0.25,
                  continuous_polarization=False, polar_relax=0.3, polar_stim_k=5.0, polar_rest_band=0.1, polar_decay_frac=1.0):
    return _granuloma_document(
        grid_size=grid_size, seed=seed, nfkb_activation=nfkb_activation, oxygen=oxygen,
        drug_kill=drug_kill, init_resting=init_resting, kill_prob_m1=kill_prob_m1,
        interval=interval, tcell_arrival_tick=tcell_arrival_tick, ext_clearance=ext_clearance,
        carrying_capacity=carrying_capacity, fixed_count_killing=fixed_count_killing,
        il10_feedback=il10_feedback, caseation=caseation,
        tnf_driven_nfkb=tnf_driven_nfkb, tnf_nfkb_k=tnf_nfkb_k,
        load_driven_tnf=load_driven_tnf, tnf_load_ref=tnf_load_ref,
        reversible_polarization=reversible_polarization, repol_prob=repol_prob,
        continuous_polarization=continuous_polarization, polar_relax=polar_relax, polar_stim_k=polar_stim_k,
        polar_rest_band=polar_rest_band, polar_decay_frac=polar_decay_frac,
    )
