"""GranSim reproduction — a clean-room re-implementation of the Kirschner-lab
GranSim microcompartment lattice agent-based model of the tuberculosis granuloma.

This is **NOT** the upstream GranSim binary. The real GranSim C++ engine
(Kirschner lab, University of Michigan; http://malthus.micro.med.umich.edu/GranSim/)
is not distributed as buildable open source — only a partial PK/PD code-files
zip and a precompiled GranSim-CBM binary for Ubuntu 10.04/12.04 are published —
so it cannot be installed or run on a modern (Apple-Silicon macOS / current
Linux) host. This module re-implements GranSim's *published design* in portable
Python/NumPy, honestly labeled as a reproduction.

Reproduced from the published GranSim model family:
  - Segovia-Juárez, Ganguli & Kirschner (2004) J. Theor. Biol. 231:357 — the
    original microcompartment lattice ABM (grid of 20 µm compartments,
    resting/infected/chronically-infected/activated macrophages, T cells,
    intra-/extra-cellular Mtb, chemokine-driven recruitment and chemotaxis,
    bursting at an intracellular Mtb threshold).
  - Ray, Flynn & Kirschner (2009) J. Immunol. 182:3706 — TNF/receptor dynamics.
  - Marino et al. (2015) Infect. Immun. 83:324 — macrophage polarization
    (M1 classically-activated vs M2 alternatively-activated) driving granuloma
    outcome; the signal-activation interval of NF-κB tipping the M1/M2 balance.

Known divergences from upstream (see README "Reproduction notes"):
  - Reduced molecular field set: a single pro-inflammatory chemokine and TNF,
    explicit; the full GranSim tracks several chemokines (CCL2/CCL5/CXCL9…),
    IFN-γ and IL-10 separately.
  - Simplified explicit diffusion (5-point stencil) rather than GranSim's
    ADI/multigrid diffusion solver; one diffusion sub-step per ABM tick.
  - Reduced T-cell repertoire (pro-inflammatory Tgam + regulatory Treg);
    GranSim additionally resolves cytotoxic T cells.
  - No PK/PD antibiotic module (a single lumped ``drug_kill`` input port stands
    in for the GranSim-CBM / GranSim-PKPD antibiotic effect).
  - Dimensionless/model-unit molecular concentrations; not calibrated to the
    molecule-per-compartment counts of the upstream parameterization.
"""

from __future__ import annotations

import math

import numpy as np
from process_bigraph import Process


# ── Macrophage states (also used as grid occupancy codes for the viz field) ──
M_RESTING = 1      # M0, resting / naive
M_INFECTED = 2     # has internalized Mtb, below the bursting threshold
M_CHRONIC = 3      # chronically infected (high intracellular load, not yet burst)
M_ACTIVATED = 4    # M1, classically activated — high Mtb killing, secretes TNF
M_ALTERNATIVE = 5  # M2, alternatively activated — anti-inflammatory, low killing
T_PRO = 6          # Tgam — pro-inflammatory T cell (licenses M1 activation)
T_REG = 7          # Treg — regulatory T cell (biases toward M2 / dampens killing)


class GranSimReproductionProcess(Process):
    """Reproduction of the GranSim TB-granuloma microcompartment lattice ABM.

    A square lattice of ~20 µm microcompartments. Macrophages phagocytose
    extracellular *Mycobacterium tuberculosis* (Mtb), which then replicate
    intracellularly; a macrophage whose intracellular load crosses a bursting
    threshold dies and releases bacteria locally. Pro-inflammatory signals
    (a diffusing chemokine + TNF, licensed by Tgam cells and biased by the
    ``nfkb_activation`` input) polarize macrophages to the M1 state, which
    kills Mtb efficiently; a regulatory bias polarizes them to M2. The balance
    of M1 vs M2 activation determines whether the lesion contains, clears, or
    disseminates the infection — the granuloma outcome of Marino et al. (2015).

    The ``nfkb_activation`` input port is the multiscale coupling seam: a
    signaling-scale model (e.g. the Lipniacki NF-κB composite) can drive the
    duration/level of NF-κB activation, which here tips the M1/M2 polarization
    probability — reproducing Marino Fig 7's signal-activation-interval→outcome
    mechanism across scales.
    """

    config_schema = {
        "grid_size": {"_type": "integer", "_default": 40},
        "dt_min": {"_type": "float", "_default": 10.0},        # minutes per ABM tick
        "seed": {"_type": "integer", "_default": 0},
        # initial conditions
        "init_infected": {"_type": "integer", "_default": 3},
        "init_resting": {"_type": "integer", "_default": 50},
        "init_intra_mtb": {"_type": "float", "_default": 5.0},
        # bacterial dynamics (per-tick multiplicative growth, model units).
        # Defaults put the system in the regime where the M1/M2 balance (set by
        # nfkb_activation) decides containment vs dissemination — intracellular
        # growth outpaces resting-macrophage killing, so only M1 activation contains it.
        "mtb_growth_intra": {"_type": "float", "_default": 0.08},
        "mtb_growth_ext": {"_type": "float", "_default": 0.02},
        # basal extracellular Mtb clearance per tick (innate/drainage/neutrophil-
        # mediated removal of FREE bacteria, independent of macrophage uptake).
        # Default 0.0 preserves the original dynamics exactly; a positive value
        # dampens the heavy stochastic-escape tail that free Mtb growth produces.
        "ext_clearance": {"_type": "float", "_default": 0.0},
        # per-microcompartment carrying capacity for extracellular Mtb (GranSim:
        # Segovia-Juárez 2004; Sershen 2016 Table 2 K≈220, Eq 5). Default 0.0 = OFF
        # (unbounded exponential growth, the original behavior). When > 0, free Mtb
        # grows LOGISTICALLY toward K per compartment and any excess above K disperses
        # to the 8-neighborhood — bounding the stochastic-escape tail without removing
        # bacteria globally, so M1 killing still decides containment.
        "carrying_capacity": {"_type": "float", "_default": 0.0},
        "burst_threshold": {"_type": "float", "_default": 20.0},
        "chronic_threshold": {"_type": "float", "_default": 10.0},
        # macrophage actions (per-encounter probabilities)
        "phagocytose_prob": {"_type": "float", "_default": 0.5},
        "phagocytose_fraction": {"_type": "float", "_default": 0.5},  # resting-macrophage local clearance
        "kill_prob_m1": {"_type": "float", "_default": 0.9},
        "kill_prob_resting": {"_type": "float", "_default": 0.05},
        "kill_fraction": {"_type": "float", "_default": 0.5},   # fraction of intra Mtb cleared per kill
        # GranSim fixed-count killing (Sershen 2016 Table 2): a macrophage kills a fixed
        # NUMBER of bacteria per tick, not a fraction of the local pool — activated (M1)
        # ≤ kill_count_m1, resting/infected ≤ kill_count_resting. Default False preserves
        # the original fractional (mass-action) clearance and all existing results. When
        # True, containment becomes DENSITY-DEPENDENT on M1 count: a compartment clears only
        # as fast as (number of local M1)×kill_count_m1, so well-polarized lesions decisively
        # drive the bounded pool to extinction while M2-skewed ones cannot keep up.
        "fixed_count_killing": {"_type": "boolean", "_default": False},
        "kill_count_m1": {"_type": "float", "_default": 10.0},      # Sershen 2016 Table 2
        "kill_count_resting": {"_type": "float", "_default": 2.0},  # Sershen 2016 Table 2
        # polarization & recruitment
        "nfkb_bias_default": {"_type": "float", "_default": 0.5},
        "activate_prob": {"_type": "float", "_default": 0.25},
        "recruit_prob": {"_type": "float", "_default": 0.25},
        "max_macrophages": {"_type": "integer", "_default": 600},
        "tcell_arrival_tick": {"_type": "integer", "_default": 30},  # adaptive immunity delay
        # molecular fields
        "tnf_secrete": {"_type": "float", "_default": 1.0},
        "chemokine_secrete": {"_type": "float", "_default": 1.0},
        "diffusion": {"_type": "float", "_default": 0.15},
        "degrade": {"_type": "float", "_default": 0.05},
        # IL-10 / STAT3 anti-inflammatory resolution arm (Marino 2015, Fig 4B; default OFF).
        # M2 macrophages secrete IL-10, which (i) adds an independent anti-inflammatory
        # (STAT3) term to the polarization ratio's denominator and (ii) suppresses
        # pro-inflammatory TNF transcription (IL-10 → STAT3 ⊣ TNF, a documented negative
        # feedback). This couples R_GP to the LOCAL TNF/IL-10 balance: a contained lesion
        # that clears bacteria stops producing TNF while its persisting M2 macrophages
        # accumulate IL-10 → R_GP resolves downward; a disseminating lesion sustains TNF
        # and stays M1 → R_GP stays high. That asymmetry is the Fig 4A crossover. The
        # weights mirror the model's existing 0.1·TNF pro-inflammatory coupling (neutral,
        # symmetric — NOT tuned to a target curve). Default il10_feedback False keeps all
        # prior results bit-identical (the field stays zero and nothing reads it).
        "il10_feedback": {"_type": "boolean", "_default": False},
        "il10_secrete": {"_type": "float", "_default": 1.0},    # IL-10 produced per M2 mac per tick (mirrors tnf_secrete)
        "il10_anti": {"_type": "float", "_default": 0.1},       # IL-10 weight in the anti-inflammatory (STAT3) drive (mirrors 0.1·TNF)
        "il10_suppress": {"_type": "float", "_default": 0.1},   # STAT3 suppression of pro-inflammatory drive + TNF secretion
        # Caseation / necrosis — the immunopathology COST of sustained inflammation
        # (GranSim; Segovia-Juárez 2004; Marino 2015: "excessive inflammation ... may be
        # detrimental"). A compartment accumulates damage from (a) macrophage bursting
        # there and (b) sustained high local TNF (the excessive-inflammation signal);
        # once past caseation_threshold it becomes a caseous necrotic core where
        # macrophages can no longer kill, so extracellular Mtb grows unchecked → the
        # compartment turns into an Mtb reservoir. This makes sustained high M1/TNF
        # DETRIMENTAL (a hyper-inflamed lesion caseates and loses containment) — the
        # over-inflammation cost behind Marino's Fig 4A late crossover. Default OFF keeps
        # prior results bit-identical.
        "caseation": {"_type": "boolean", "_default": False},
        "caseation_tnf_threshold": {"_type": "float", "_default": 3.0},  # local TNF above which damage accrues
        "caseation_rate": {"_type": "float", "_default": 0.1},           # damage/tick per unit TNF over threshold
        "caseation_burst_damage": {"_type": "float", "_default": 1.0},   # damage per macrophage burst
        "caseation_threshold": {"_type": "float", "_default": 5.0},      # accumulated damage to turn caseous
        # TNF → TNFR1 → NF-κB autocrine/paracrine drive (default OFF).
        # In the base model nfkb_activation is a FIXED external per-granuloma magnitude:
        # it gates polarization but never responds to the lesion's own state, so a
        # disseminating (high-bacterial-load) lesion is LOW-nfkb/LOW-R_GP purely by
        # construction. The documented TNF→TNFR1→NF-κB feedback breaks that: locally
        # secreted TNF raises the EFFECTIVE NF-κB activation toward 1, so the external
        # nfkb_activation becomes a baseline/floor and local TNF modulates it per
        # compartment. nfkb_eff = nfkb + (1-nfkb)·TNF_local/(TNF_local + k) — a bounded,
        # monotone, saturating response that reduces to the fixed nfkb when TNF=0 (early)
        # or k→∞. A high-load lesion that sustains TNF (and, with caseation, cannot clear
        # it) then SUSTAINS a high R_GP late, while a contained lesion whose TNF falls
        # resolves back toward baseline — the sign asymmetry behind Marino's Fig 4A
        # crossover. k reuses the model's existing high-TNF scale (caseation_tnf_threshold
        # = 3.0), neutral — NOT fit to a target curve. Default False keeps prior results
        # bit-identical (nfkb_eff ≡ nfkb).
        "tnf_driven_nfkb": {"_type": "boolean", "_default": False},
        "tnf_nfkb_k": {"_type": "float", "_default": 3.0},   # half-saturation local TNF for TNF→NFκB (= high-TNF scale)
        # Load-driven TNF (default OFF). In the base model every TNF producer secretes a
        # FIXED tnf_secrete per tick regardless of how many bacteria it harbors, so a
        # failing (high-intracellular-load) lesion does NOT inflame more than a controlled
        # one — the load → TNF link Marino's Fig 4A/4B crossover depends on is absent. When
        # on, an infected/activated macrophage's TNF output scales with its intracellular
        # burden: tnf_prod *= (1 + intra/ref), ref = the model's chronic-burden scale
        # (chronic_threshold = 10), neutral — NOT fit to a curve. A heavily-infected lesion
        # then produces proportionally more TNF (documented: TNF output rises with bacillary
        # load / antigen). Default False keeps prior results bit-identical.
        "load_driven_tnf": {"_type": "boolean", "_default": False},
        "tnf_load_ref": {"_type": "float", "_default": 10.0},   # reference intracellular load for TNF scaling (= chronic_threshold)
        # Reversible (bidirectional) polarization (default OFF). In the base model
        # polarization is a ONE-WAY early commitment — once M_ACTIVATED (M1) or
        # M_ALTERNATIVE (M2), a macrophage never switches — so a lesion that commits M2
        # early is locked low-R_GP even if its signaling later turns pro-inflammatory. When
        # on, an already-polarized macrophage re-evaluates the SAME local m1/m2 drives each
        # tick and can flip (M2→M1 when the pro-inflammatory drive dominates, M1→M2 when the
        # anti-inflammatory drive does) at plasticity rate repol_prob — the documented
        # macrophage plasticity. This lets a disseminating lesion whose effective NF-κB rises
        # (via load-driven TNF → TNF→NF-κB) repolarize M2→M1 and recover a high R_GP. Default
        # False keeps prior results bit-identical (no extra RNG draws, naive cells only).
        "reversible_polarization": {"_type": "boolean", "_default": False},
        "repol_prob": {"_type": "float", "_default": 0.25},   # per-tick repolarization rate (same scale as activate_prob)
        # Continuous, history-dependent polarization with stimulus-withdrawal resolution
        # (default OFF). This is the model-class step the four-study R_GP arc localized as the
        # real requirement for Marino's Fig 4A crossover: the discrete gate-and-flip (even made
        # reversible) cannot move the two outcome classes in opposite directions at once, because
        # a binary M1/M2 label has no memory and cannot resolve smoothly. When on, each macrophage
        # carries a CONTINUOUS polarization state p (its R_MP) that relaxes each tick toward a
        # stimulus-gated target — a reduced analog of Marino's ODE macrophage whose STAT1/NF-κB/
        # STAT3 state evolves with signaling history:
        #   r_drive  = m1_drive / m2_drive                 (same drives the model already uses)
        #   antigen  = local extracellular Mtb + the cell's intracellular load
        #   s        = antigen / (antigen + polar_stim_k)   (antigen stimulus the cell faces, 0..1)
        #   r_target = 1 + (r_drive - 1)·s                 (polarization is maintained only while
        #                                                   antigen is present; returns toward rest
        #                                                   = 1 when the bacterial stimulus clears —
        #                                                   documented resolution of inflammation.
        #                                                   The stimulus is ANTIGEN, not TNF, since
        #                                                   M1 cells self-sustain TNF and a TNF gate
        #                                                   would never resolve.)
        #   p       += (r_target - p)·polar_relax          (history-dependent relaxation; memory)
        # The discrete M1/M2 label is then thresholded from p (≥1 → M1, <1 → M2) and R_GP is the
        # mean of p over polarized macrophages. This supersedes the stochastic gate-and-flip and
        # reversible_polarization (continuous is inherently reversible). Parameters are neutral
        # (polar_stim_k = a one-infected-macrophage antigen scale; polar_relax ≈ a few-tick memory)
        # — NOT fit to the crossover. Default False keeps prior results bit-identical (no continuous
        # state, no change to the stochastic polarization or its RNG draws).
        "continuous_polarization": {"_type": "boolean", "_default": False},
        "polar_relax": {"_type": "float", "_default": 0.3},     # per-tick relaxation rate toward the target (memory ~1/relax ticks)
        "polar_stim_k": {"_type": "float", "_default": 5.0},    # antigen (bacterial-load) half-saturation of the stimulus gate (= init_intra_mtb)
        "polar_rest_band": {"_type": "float", "_default": 0.1}, # |R_MP-1| within this band = unpolarized/resting (excluded from R_GP)
        "polar_decay_frac": {"_type": "float", "_default": 1.0}, # hysteresis: downward (resolving) relaxation = polar_relax * this (<1 = sticky; 1 = symmetric)
    }

    def __init__(self, config=None, core=None):
        super().__init__(config=config, core=core)
        c = self.config
        self._n = int(c["grid_size"])
        self._rng = np.random.default_rng(int(c["seed"]))
        self._tick = 0

        n = self._n
        self._ext_mtb = np.zeros((n, n), dtype=float)
        self._tnf = np.zeros((n, n), dtype=float)
        self._chemokine = np.zeros((n, n), dtype=float)
        self._il10 = np.zeros((n, n), dtype=float)   # IL-10 field (Marino Fig 4B anti-inflammatory arm)
        self._caseation = np.zeros((n, n), dtype=float)  # accumulated caseation damage per compartment
        self._caseous = np.zeros((n, n), dtype=bool)     # caseous (necrotic) compartments — no killing

        self._macs: list[dict] = []   # each: {r, c, state, intra}
        self._tcells: list[dict] = []  # each: {r, c, type}

        mid = n // 2
        self._center = (mid, mid)

        # seed resting macrophages at random positions
        for _ in range(int(c["init_resting"])):
            r, cc = self._rng.integers(0, n), self._rng.integers(0, n)
            self._macs.append({"r": int(r), "c": int(cc), "state": M_RESTING, "intra": 0.0})
        # seed the initial infection near the center
        for _ in range(int(c["init_infected"])):
            self._macs.append({"r": mid, "c": mid, "state": M_INFECTED,
                               "intra": float(c["init_intra_mtb"])})
            self._ext_mtb[mid, mid] += float(c["init_intra_mtb"])

    # ── ports ────────────────────────────────────────────────────────────────
    def inputs(self):
        return {
            # multiscale seam: NF-κB activation level (0..1) biasing M1 polarization
            "nfkb_activation": "float",
            # lumped antibiotic effect (0..1), extra per-tick intracellular kill (PK/PD stand-in)
            "drug_kill": "float",
            # tissue oxygen (1 normoxic .. 0 anoxic); hypoxia blunts M1 killing
            "oxygen": "float",
        }

    def outputs(self):
        # current-state sensor readouts → overwrite (replace), not additive deltas
        return {
            "bacterial_load": "overwrite[float]",
            "macrophage_counts": "overwrite[map[float]]",
            "tcell_count": "overwrite[float]",
            "granuloma_radius": "overwrite[float]",
            "tnf_total": "overwrite[float]",
            "il10_total": "overwrite[float]",
            "caseous_fraction": "overwrite[float]",
            "m1_fraction": "overwrite[float]",
            # granuloma polarization ratio R_GP (Marino 2015): mean over polarized
            # macrophages of R_MP = pro-inflammatory drive / anti-inflammatory drive.
            "rgp": "overwrite[float]",
            # mean effective NF-κB over polarized macrophages: = nfkb_activation unless
            # tnf_driven_nfkb is on, when local TNF raises it (TNF→TNFR1→NF-κB feedback).
            "nfkb_eff_mean": "overwrite[float]",
            # flattened N*N occupancy code map for spatial visualization
            "grid": "overwrite[list[float]]",
        }

    def describe(self):
        return {
            "summary": "GranSim reproduction: a microcompartment lattice ABM of the TB "
                       "granuloma — macrophages phagocytose/kill/burst on Mtb, M1/M2 "
                       "polarization (biased by NF-κB) drives containment vs dissemination.",
            "description": (
                "Clean-room reproduction of the Kirschner-lab GranSim design "
                "(Segovia-Juárez 2004; Ray 2009; Marino 2015). A square lattice of "
                "~20 µm compartments holds resting/infected/chronic/M1/M2 macrophages, "
                "Tgam/Treg T cells, intra- and extra-cellular Mtb, and diffusing TNF + "
                "chemokine fields. Each tick advances phagocytosis, intracellular Mtb "
                "growth and macrophage bursting, chemokine-driven recruitment and "
                "chemotaxis, TNF/chemokine reaction-diffusion, and M1/M2 polarization. "
                "The nfkb_activation input tips the M1/M2 balance, reproducing Marino "
                "Fig 7's signal-activation-interval→granuloma-outcome mechanism. Not the "
                "upstream binary; see module docstring for divergences."
            ),
            "ports": {
                "nfkb_activation": "signaling-scale NF-κB activation 0..1; higher → more M1 (dimensionless)",
                "drug_kill": "lumped antibiotic intracellular kill 0..1 per tick (dimensionless)",
                "oxygen": "tissue oxygen 1 normoxic..0 anoxic; low O2 blunts M1 killing (dimensionless)",
                "bacterial_load": "total Mtb, intracellular + extracellular (model units)",
                "macrophage_counts": "current counts by state {M0,M1,M2,infected,chronic,dead_this_tick}",
                "tcell_count": "current number of T cells",
                "granuloma_radius": "max radial distance of infected/activated cells from the focus (compartments)",
                "tnf_total": "summed TNF over the lattice (model units)",
                "il10_total": "summed IL-10 over the lattice (model units; 0 unless il10_feedback on)",
                "caseous_fraction": "fraction of compartments that have become caseous/necrotic (0 unless caseation on)",
                "m1_fraction": "M1 / (M1+M2) among polarized macrophages (dimensionless)",
                "rgp": "granuloma polarization ratio (Marino 2015): mean over polarized macrophages of "
                       "R_MP = pro-inflammatory drive / anti-inflammatory drive; >1 = M1-biased (dimensionless)",
                "nfkb_eff_mean": "mean effective NF-κB over polarized macrophages (0..1); = nfkb_activation "
                                 "unless tnf_driven_nfkb raises it from local TNF (dimensionless)",
                "grid": "flattened grid_size*grid_size occupancy-code field for visualization",
            },
        }

    # ── helpers ───────────────────────────────────────────────────────────────
    def _neighbors(self, r, c):
        n = self._n
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < n and 0 <= cc < n:
                    yield rr, cc

    def _diffuse(self, field, d, deg):
        # explicit 5-point Laplacian with zero-flux (Neumann) boundaries + decay
        lap = (
            -4.0 * field
            + np.roll(field, 1, 0) + np.roll(field, -1, 0)
            + np.roll(field, 1, 1) + np.roll(field, -1, 1)
        )
        # Neumann edges: cancel the wrap-around contribution
        lap[0, :] += field[0, :] - field[-1, :]
        lap[-1, :] += field[-1, :] - field[0, :]
        lap[:, 0] += field[:, 0] - field[:, -1]
        lap[:, -1] += field[:, -1] - field[:, 0]
        out = field + d * lap
        out *= (1.0 - deg)
        return np.clip(out, 0.0, None)

    def _gradient_step(self, r, c, field):
        """Return a neighbor (rr,cc) biased up the field gradient, else current."""
        best, best_v = (r, c), field[r, c]
        for rr, cc in self._neighbors(r, c):
            if field[rr, cc] > best_v:
                best, best_v = (rr, cc), field[rr, cc]
        # stochastic: 70% follow gradient, 30% random walk
        if self._rng.random() < 0.3:
            nbrs = list(self._neighbors(r, c))
            return nbrs[self._rng.integers(0, len(nbrs))]
        return best

    # ── update ────────────────────────────────────────────────────────────────
    def update(self, inputs, interval):
        c = self.config
        nfkb = float(inputs.get("nfkb_activation") or c["nfkb_bias_default"])
        drug = float(inputs.get("drug_kill") or 0.0)
        oxy = inputs.get("oxygen")
        oxy = 1.0 if oxy is None else float(oxy)
        nfkb = min(max(nfkb, 0.0), 1.0)
        oxy = min(max(oxy, 0.0), 1.0)

        self._last_nfkb = nfkb
        n_steps = max(1, int(round(interval / c["dt_min"])))
        for _ in range(n_steps):
            self._tick += 1
            self._step(nfkb, drug, oxy)

        return self._readout()

    def _nfkb_eff(self, nfkb, r, c):
        """Effective NF-κB activation at compartment (r, c).

        With ``tnf_driven_nfkb`` off this is the fixed external ``nfkb`` unchanged
        (so all prior results are bit-identical). With it on, local TNF raises the
        effective activation toward 1 via the documented TNF→TNFR1→NF-κB feedback:
        ``nfkb_eff = nfkb + (1-nfkb)·TNF_local/(TNF_local + k)`` — bounded in [nfkb, 1),
        monotone in TNF, and = nfkb when TNF = 0.
        """
        if not self.config["tnf_driven_nfkb"]:
            return nfkb
        tnf = self._tnf[r, c]
        k = self.config["tnf_nfkb_k"]
        return nfkb + (1.0 - nfkb) * tnf / (tnf + k + 1e-9)

    def _step(self, nfkb, drug, oxy):
        c = self.config
        n = self._n
        rng = self._rng

        # 1) molecular fields diffuse + decay
        self._tnf = self._diffuse(self._tnf, c["diffusion"], c["degrade"])
        self._chemokine = self._diffuse(self._chemokine, c["diffusion"], c["degrade"])
        il10_on = bool(c["il10_feedback"])
        if il10_on:
            self._il10 = self._diffuse(self._il10, c["diffusion"], c["degrade"])
        reversible_on = bool(c["reversible_polarization"])
        continuous_on = bool(c["continuous_polarization"])
        load_driven_tnf_on = bool(c["load_driven_tnf"])
        caseation_on = bool(c["caseation"])
        if caseation_on:
            # accrue immunopathology damage where local TNF is excessive, then caseate
            self._caseation += c["caseation_rate"] * np.clip(
                self._tnf - c["caseation_tnf_threshold"], 0.0, None)
            self._caseous |= self._caseation >= c["caseation_threshold"]

        # 2) extracellular Mtb grow, then basal clearance of free bacteria
        K = c["carrying_capacity"]
        if K > 0.0:
            # Logistic (density-dependent) growth toward the per-compartment carrying
            # capacity K (GranSim; Sershen 2016 Eq 5): growth brakes to zero as the
            # local pool approaches K. Then disperse any excess above K to neighbors,
            # conserving mass ("when a grid cell reaches capacity, the excess bacteria
            # are distributed to neighboring cells", Sershen 2016 p.10).
            ge = c["mtb_growth_ext"]
            self._ext_mtb = self._ext_mtb + ge * self._ext_mtb * (1.0 - self._ext_mtb / (1.1 * K))
            self._ext_mtb = np.clip(self._ext_mtb, 0.0, None)
            excess = np.clip(self._ext_mtb - K, 0.0, None)
            if excess.any():
                self._ext_mtb -= excess
                spread = (
                    np.roll(excess, 1, 0) + np.roll(excess, -1, 0)
                    + np.roll(excess, 1, 1) + np.roll(excess, -1, 1)
                    + np.roll(np.roll(excess, 1, 0), 1, 1) + np.roll(np.roll(excess, 1, 0), -1, 1)
                    + np.roll(np.roll(excess, -1, 0), 1, 1) + np.roll(np.roll(excess, -1, 0), -1, 1)
                ) / 8.0
                self._ext_mtb += spread
        else:
            self._ext_mtb *= (1.0 + c["mtb_growth_ext"])
        if c["ext_clearance"] > 0.0:
            self._ext_mtb *= (1.0 - min(1.0, c["ext_clearance"]))

        # 3) adaptive immunity: recruit T cells to the chemokine field after a delay
        if self._tick >= int(c["tcell_arrival_tick"]):
            if rng.random() < c["recruit_prob"] and self._chemokine.max() > 0.1:
                flat = self._chemokine / (self._chemokine.sum() + 1e-9)
                idx = rng.choice(n * n, p=flat.ravel())
                r, cc = divmod(int(idx), n)
                ttype = T_REG if rng.random() < 0.25 else T_PRO
                self._tcells.append({"r": r, "c": cc, "type": ttype})

        # recruit resting macrophages (monocytes) toward chemokine
        if rng.random() < c["recruit_prob"] and len(self._macs) < int(c["max_macrophages"]):
            if self._chemokine.max() > 0.05:
                flat = self._chemokine / (self._chemokine.sum() + 1e-9)
                idx = rng.choice(n * n, p=flat.ravel())
                r, cc = divmod(int(idx), n)
                self._macs.append({"r": r, "c": cc, "state": M_RESTING, "intra": 0.0})

        # 4) local pro-/anti-inflammatory signal maps (for polarization decisions)
        pro = np.zeros((n, n))
        reg = np.zeros((n, n))
        for t in self._tcells:
            if t["type"] == T_PRO:
                pro[t["r"], t["c"]] += 1.0
            else:
                reg[t["r"], t["c"]] += 1.0

        dead = 0
        new_macs = []
        for m in self._macs:
            r, cc, state, intra = m["r"], m["c"], m["state"], m["intra"]

            # chemotaxis for resting/activated cells toward chemokine gradient
            if state in (M_RESTING, M_ACTIVATED, M_ALTERNATIVE):
                r, cc = self._gradient_step(r, cc, self._chemokine)

            # phagocytosis of local extracellular Mtb by resting / M1 macrophages.
            # Mass-action clearance (a fraction of the local pool), not a fixed cap:
            # an activated macrophage must be able to out-clear multiplicative
            # extracellular growth, or no amount of M1 polarization can contain the
            # lesion. A resting phagocyte internalizes the bacteria (becomes infected);
            # an M1 phagocyte clears them to its efficient intracellular killing.
            if (state in (M_RESTING, M_ACTIVATED) and self._ext_mtb[r, cc] > 0.0
                    and not (caseation_on and self._caseous[r, cc])):
                if rng.random() < c["phagocytose_prob"]:
                    if c["fixed_count_killing"]:
                        # GranSim fixed-count: clear up to a fixed NUMBER of local
                        # extracellular bacteria (Sershen 2016 Table 2: M1 ≤10, resting ≤2),
                        # so a compartment is cleared only as fast as its M1 density allows.
                        cap = c["kill_count_m1"] if state == M_ACTIVATED else c["kill_count_resting"]
                        taken = min(self._ext_mtb[r, cc], cap)
                    else:
                        frac = c["kill_prob_m1"] if state == M_ACTIVATED else c["phagocytose_fraction"]
                        taken = self._ext_mtb[r, cc] * frac
                    self._ext_mtb[r, cc] -= taken
                    if state == M_ACTIVATED:
                        # activated macrophage degrades most of what it takes up
                        intra += taken * (1.0 - c["kill_prob_m1"])
                    else:
                        intra += taken
                        if intra > 0:
                            state = M_INFECTED

            # intracellular Mtb growth, modulated by activation + oxygen + drug
            if intra > 0:
                intra *= (1.0 + c["mtb_growth_intra"])
                kill_p = 0.0
                if state == M_ACTIVATED:
                    kill_p = c["kill_prob_m1"] * (0.4 + 0.6 * oxy)   # hypoxia blunts M1
                elif state in (M_INFECTED, M_CHRONIC):
                    kill_p = c["kill_prob_resting"]
                kill_p = min(1.0, kill_p + drug)
                if caseation_on and self._caseous[r, cc]:
                    kill_p = 0.0   # necrotic core: no intracellular killing
                if rng.random() < kill_p:
                    if c["fixed_count_killing"]:
                        # fixed-count intracellular killing: remove up to a set NUMBER of
                        # bacteria (decisive at low load, bounded at high load)
                        cap = c["kill_count_m1"] if state == M_ACTIVATED else c["kill_count_resting"]
                        intra = max(0.0, intra - cap)
                    else:
                        intra *= (1.0 - c["kill_fraction"])
                    if intra < 0.5:
                        intra = 0.0
                        state = M_RESTING if state != M_ACTIVATED else M_ACTIVATED

            # bursting: chronic → dead, releasing Mtb to the neighborhood
            if intra >= c["burst_threshold"]:
                dead += 1
                if caseation_on:
                    self._caseation[r, cc] += c["caseation_burst_damage"]  # bursts drive caseation
                release = intra
                self._ext_mtb[r, cc] += release * 0.5
                for rr, ncc in self._neighbors(r, cc):
                    self._ext_mtb[rr, ncc] += release * 0.5 / 8.0
                continue  # macrophage removed
            elif intra >= c["chronic_threshold"] and state == M_INFECTED:
                state = M_CHRONIC

            # polarization: infected/resting macrophages polarize under local signal.
            # Classical (M1) activation REQUIRES NF-κB signaling — the nfkb_activation
            # input gates M1 multiplicatively, so absent NF-κB no amount of local TNF
            # or Tgam produces M1 (the Marino 2015 mechanism). Local Tgam and the
            # secreted TNF field only AMPLIFY M1 once NF-κB licenses it; the regulatory
            # arm (low NF-κB + Treg) drives M2.
            p = m.get("p")
            if continuous_on:
                # continuous, history-dependent R_MP with stimulus-withdrawal resolution:
                # a reduced analog of Marino's ODE macrophage. The polarization relaxes toward
                # a stimulus-gated target, so a lesion that clears its bacteria (local TNF → 0)
                # returns toward rest (R_MP = 1) while a lesion that sustains TNF stays polarized.
                il = self._il10[r, cc] if il10_on else 0.0
                nf = self._nfkb_eff(nfkb, r, cc)
                m1_drive = nf * (1.0 + pro[r, cc] + 0.1 * self._tnf[r, cc]) / (1.0 + c["il10_suppress"] * il)
                m2_drive = (1.0 - nf) * (1.0 + reg[r, cc]) + c["il10_anti"] * il
                r_drive = min(m1_drive / (m2_drive + 1e-9), 50.0)
                # the stimulus that WITHDRAWS on clearance is the local antigen (bacterial
                # load the macrophage sees/harbors), NOT TNF — M1 cells self-sustain TNF, so a
                # TNF gate would never resolve. Antigen-driven polarization: a cell in a cleared
                # compartment returns toward rest; one still facing bacteria stays polarized.
                antigen = self._ext_mtb[r, cc] + intra
                s = antigen / (antigen + c["polar_stim_k"] + 1e-9)
                r_target = 1.0 + (r_drive - 1.0) * s
                # asymmetric (hysteretic) relaxation: polarization rises toward the target at
                # polar_relax but DECAYS back toward rest at polar_relax * polar_decay_frac. With
                # polar_decay_frac < 1 the state is "sticky" — a macrophage that has committed to M1
                # holds that commitment after its antigen clears, so a lesion keeps a high R_GP early
                # and resolves only slowly, instead of snapping back to rest the moment antigen dips.
                # polar_decay_frac = 1.0 is symmetric (no hysteresis, bit-identical to the un-fit model).
                if p is None:
                    p = r_target
                else:
                    rate = c["polar_relax"] if r_target >= p else c["polar_relax"] * c["polar_decay_frac"]
                    p = p + (r_target - p) * rate
                # discrete behavioural label is thresholded from the continuous state (Marino's 1),
                # with a small rest band so macrophages that have resolved toward rest (R_MP ≈ 1,
                # e.g. far from the lesion or in a cleared compartment) count as UNPOLARIZED and are
                # excluded from R_GP — Marino's R_GP is the mean over polarized macrophages. A
                # strongly M1-polarized mac activates even if it harbours bacteria (so it kills
                # intracellularly), as an M_INFECTED mac could polarize to M_ACTIVATED in the
                # discrete model; an infected mac that is not M1-polarized stays infected.
                band = c["polar_rest_band"]
                if p >= 1.0 + band:
                    state = M_ACTIVATED
                elif state in (M_INFECTED, M_CHRONIC):
                    pass  # harbouring bacteria but not M1-polarized → stays infected
                elif p <= 1.0 - band:
                    state = M_ALTERNATIVE
                else:
                    state = M_RESTING  # within the rest band → unpolarized (excluded from R_GP)
            else:
                naive = state in (M_RESTING, M_INFECTED, M_CHRONIC)
                if naive or (reversible_on and state in (M_ACTIVATED, M_ALTERNATIVE)):
                    il = self._il10[r, cc] if il10_on else 0.0
                    nf = self._nfkb_eff(nfkb, r, cc)
                    m1_drive = nf * (1.0 + pro[r, cc] + 0.1 * self._tnf[r, cc]) / (1.0 + c["il10_suppress"] * il)
                    m2_drive = (1.0 - nf) * (1.0 + reg[r, cc]) + c["il10_anti"] * il
                    total = m1_drive + m2_drive + 1e-9
                    if naive:
                        p_m1 = c["activate_prob"] * m1_drive / total
                        p_m2 = c["activate_prob"] * m2_drive / total
                        u = rng.random()
                        if u < p_m1:
                            state = M_ACTIVATED
                        elif u < p_m1 + p_m2:
                            state = M_ALTERNATIVE
                    elif state == M_ALTERNATIVE:
                        # M2 → M1 plasticity when the pro-inflammatory drive now dominates
                        if rng.random() < c["repol_prob"] * m1_drive / total:
                            state = M_ACTIVATED
                    else:  # state == M_ACTIVATED
                        # M1 → M2 plasticity when the anti-inflammatory drive now dominates
                        if rng.random() < c["repol_prob"] * m2_drive / total:
                            state = M_ALTERNATIVE

            # secretion: M1 + infected secrete TNF & chemokine; M2 secretes IL-10
            if state in (M_ACTIVATED, M_INFECTED, M_CHRONIC):
                tnf_prod = c["tnf_secrete"]
                if load_driven_tnf_on:
                    # TNF output scales with the macrophage's intracellular bacterial burden
                    tnf_prod *= (1.0 + intra / c["tnf_load_ref"])
                if il10_on:
                    # IL-10 → STAT3 directly inhibits TNF transcription (Marino 2015)
                    tnf_prod /= (1.0 + c["il10_suppress"] * self._il10[r, cc])
                self._tnf[r, cc] += tnf_prod
                self._chemokine[r, cc] += c["chemokine_secrete"]
            elif state == M_ALTERNATIVE:
                # M2 dampens: mild local decay of pro-inflammatory TNF
                self._tnf[r, cc] *= 0.9
                if il10_on:
                    self._il10[r, cc] += c["il10_secrete"]   # M2 → IL-10 anti-inflammatory arm

            new_macs.append({"r": r, "c": cc, "state": state, "intra": intra, "p": p})

        self._macs = new_macs
        self._last_dead = dead

        # T-cell chemotaxis toward chemokine
        for t in self._tcells:
            t["r"], t["c"] = self._gradient_step(t["r"], t["c"], self._chemokine)

    # ── readout ────────────────────────────────────────────────────────────────
    def _counts(self):
        counts = {"M0": 0.0, "M1": 0.0, "M2": 0.0, "infected": 0.0,
                  "chronic": 0.0, "dead_this_tick": float(getattr(self, "_last_dead", 0))}
        for m in self._macs:
            s = m["state"]
            if s == M_RESTING:
                counts["M0"] += 1
            elif s == M_ACTIVATED:
                counts["M1"] += 1
            elif s == M_ALTERNATIVE:
                counts["M2"] += 1
            elif s == M_INFECTED:
                counts["infected"] += 1
            elif s == M_CHRONIC:
                counts["chronic"] += 1
        return counts

    def _readout(self):
        n = self._n
        intra_total = float(sum(m["intra"] for m in self._macs))
        ext_total = float(self._ext_mtb.sum())
        counts = self._counts()
        m1, m2 = counts["M1"], counts["M2"]
        m1_frac = m1 / (m1 + m2) if (m1 + m2) > 0 else 0.0

        # granuloma polarization ratio R_GP (Marino 2015): the mean over POLARIZED
        # macrophages (M1 + M2, excluding unpolarized M0/resting/infected) of the
        # per-cell macrophage polarization ratio R_MP. Our faithful analog of Marino's
        # R_MP = (STAT1_R + NFκB_R)/(2·STAT3_R) is the ratio of the same pro- and
        # anti-inflammatory drives this model already uses to decide polarization:
        #   R_MP = nfkb·(1 + pro_local + 0.1·TNF_local) / ((1-nfkb)·(1 + reg_local)).
        # Pure measurement of existing state — adds no mechanism.
        nfkb = getattr(self, "_last_nfkb", self.config["nfkb_bias_default"])
        il10_on = bool(self.config["il10_feedback"])
        continuous_on = bool(self.config["continuous_polarization"])
        pro = np.zeros((n, n)); reg = np.zeros((n, n))
        for t in self._tcells:
            if t["type"] == T_PRO:
                pro[t["r"], t["c"]] += 1.0
            else:
                reg[t["r"], t["c"]] += 1.0
        rmp_vals = []
        nfkb_eff_vals = []
        for m in self._macs:
            if m["state"] in (M_ACTIVATED, M_ALTERNATIVE):
                r_, c_ = m["r"], m["c"]
                nfkb_eff_vals.append(self._nfkb_eff(nfkb, r_, c_))
                if continuous_on:
                    # R_GP is the mean of the macrophages' CONTINUOUS, history-dependent
                    # polarization states — the faithful Marino R_GP for the continuous model.
                    pv = m.get("p")
                    rmp_vals.append(min(pv if pv is not None else 1.0, 50.0))
                else:
                    il = self._il10[r_, c_] if il10_on else 0.0
                    # effective NF-κB: fixed nfkb, or TNF-raised when tnf_driven_nfkb is on,
                    # so R_GP reflects the local TNF→NF-κB feedback the model polarizes on.
                    nf = self._nfkb_eff(nfkb, r_, c_)
                    # same drives the model polarizes on — including the IL-10/STAT3 arm
                    # when il10_feedback is on, so R_GP tracks the local TNF/IL-10 balance.
                    m1_drive = nf * (1.0 + pro[r_, c_] + 0.1 * self._tnf[r_, c_]) / (1.0 + self.config["il10_suppress"] * il)
                    m2_drive = (1.0 - nf) * (1.0 + reg[r_, c_]) + self.config["il10_anti"] * il
                    # bounded like Marino's normalized R_MP; the cap only bites as the
                    # anti-inflammatory drive → 0 (nfkb → 1), far above the threshold of 1.
                    rmp_vals.append(min(m1_drive / (m2_drive + 1e-9), 50.0))
        rgp = float(np.mean(rmp_vals)) if rmp_vals else 0.0
        nfkb_eff_mean = float(np.mean(nfkb_eff_vals)) if nfkb_eff_vals else float(nfkb)

        # granuloma radius: max distance of infected/chronic/M1 cells from focus
        cr, cc0 = self._center
        radius = 0.0
        for m in self._macs:
            if m["state"] in (M_INFECTED, M_CHRONIC, M_ACTIVATED):
                d = math.hypot(m["r"] - cr, m["c"] - cc0)
                radius = max(radius, d)

        # occupancy code field (dead/empty=0, else highest-priority agent code)
        grid = np.zeros((n, n), dtype=float)
        for m in self._macs:
            grid[m["r"], m["c"]] = max(grid[m["r"], m["c"]], float(m["state"]))
        for t in self._tcells:
            if grid[t["r"], t["c"]] == 0:
                grid[t["r"], t["c"]] = float(t["type"])

        return {
            "bacterial_load": intra_total + ext_total,
            "macrophage_counts": counts,
            "tcell_count": float(len(self._tcells)),
            "granuloma_radius": float(radius),
            "tnf_total": float(self._tnf.sum()),
            "il10_total": float(self._il10.sum()),
            "caseous_fraction": float(self._caseous.mean()),
            "m1_fraction": float(m1_frac),
            "rgp": float(rgp),
            "nfkb_eff_mean": float(nfkb_eff_mean),
            "grid": grid.ravel().tolist(),
        }
