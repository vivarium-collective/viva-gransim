# viva-gransim

A [process-bigraph](https://github.com/vivarium-collective/process-bigraph)
**reproduction** of the Kirschner-lab **GranSim** microcompartment lattice
agent-based model of the *Mycobacterium tuberculosis* granuloma.

> **This is not the upstream GranSim binary.** The real GranSim C++ engine
> (Kirschner lab, University of Michigan —
> [GranSim](https://main.kirschnerlab.med.umich.edu/GranSim/)) is **not
> distributed as buildable open source**: the lab publishes only a partial
> PK/PD code-files zip and a precompiled `GranSim-CBM` binary for **Ubuntu
> 10.04 / 12.04**, which cannot be installed or run on a modern (Apple-Silicon
> macOS / current Linux) host. `viva-gransim` therefore re-implements GranSim's
> **published design** in portable Python/NumPy, honestly labeled as a
> reproduction (`GranSimReproductionProcess`).

## What it models

A square lattice of ~20 µm microcompartments populated by agents:

- **Macrophages** — resting (M0), infected, chronically infected, classically
  activated (**M1**), alternatively activated (**M2**). M1 kills intracellular
  Mtb efficiently; M2 is anti-inflammatory and permissive.
- **T cells** — pro-inflammatory Tgam (license M1 activation) and regulatory
  Treg (bias toward M2), arriving after an adaptive-immunity delay.
- **Mtb** — intra- and extra-cellular bacterial load per compartment.
- **Diffusing fields** — TNF and a pro-inflammatory chemokine (reaction-
  diffusion with decay), driving recruitment and chemotaxis.

Each tick advances phagocytosis, intracellular Mtb growth and **bursting** at a
threshold (releasing bacteria locally), chemokine-driven recruitment/chemotaxis,
field diffusion, and **M1/M2 polarization**. The balance of M1 vs M2 decides
whether the lesion **contains**, **clears**, or **disseminates** the infection —
the granuloma outcome of Marino et al. (2015).

### The multiscale seam (Marino 2015 Fig 7)

The `nfkb_activation` **input port** is the cross-scale coupling point. A
signaling-scale model (e.g. the Lipniacki NF-κB composite in
[`viva-tb-multiscale`](https://github.com/vivarium-collective)) can drive the
level/duration of NF-κB activation, which here **tips the M1/M2 polarization
probability**. High NF-κB → M1-dominant → containment; low NF-κB → M2-skewed →
dissemination — reproducing Marino Fig 7's *signal-activation-interval →
granuloma-outcome* mechanism across scales.

```
NF-κB high (0.9):  peak bacterial load ~16,  cleared,  M1 fraction ~0.99   → contained
NF-κB low  (0.1):  bacterial load → thousands, uncontained, M1 fraction ~0.6 → disseminated
```

## Install

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q
```

## Quick start

```python
from process_bigraph import Composite, gather_emitter_results
from viva_gransim import build_core
from viva_gransim.composites.granuloma import granuloma_abm

core = build_core()
doc = granuloma_abm(core=core, grid_size=40, seed=1, nfkb_activation=0.9, interval=60.0)
sim = Composite({"state": doc}, core=core)
sim.run(60.0 * 60)                     # ~60 h of model time (interval = 60 min/tick)
res = gather_emitter_results(sim)[("emitter",)]
print(res[-1]["bacterial_load"], res[-1]["m1_fraction"])
```

## Ports

| Port | Dir | Type | Meaning |
|---|---|---|---|
| `nfkb_activation` | in | `float` | NF-κB activation 0..1; higher → more M1 (multiscale seam) |
| `drug_kill` | in | `float` | Lumped antibiotic intracellular kill 0..1/tick (PK/PD stand-in) |
| `oxygen` | in | `float` | Tissue oxygen 1 normoxic..0 anoxic; hypoxia blunts M1 killing |
| `bacterial_load` | out | `overwrite[float]` | Total Mtb (intra + extra) |
| `macrophage_counts` | out | `overwrite[map[float]]` | Counts by state {M0,M1,M2,infected,chronic,dead_this_tick} |
| `tcell_count` | out | `overwrite[float]` | Current T-cell count |
| `granuloma_radius` | out | `overwrite[float]` | Max radial extent of infected/activated cells (compartments) |
| `tnf_total` | out | `overwrite[float]` | Summed TNF over the lattice |
| `m1_fraction` | out | `overwrite[float]` | M1 / (M1+M2) among polarized macrophages |
| `grid` | out | `overwrite[list[float]]` | Flattened N×N occupancy-code field for visualization |

## Reproduction notes — provenance & divergences

Reproduced from the published GranSim model family:

- **Segovia-Juárez, Ganguli & Kirschner (2004)** *J. Theor. Biol.* 231:357 —
  the original microcompartment lattice ABM.
- **Ray, Flynn & Kirschner (2009)** *J. Immunol.* 182:3706 — TNF dynamics.
- **Marino, El-Kebir & Kirschner (2015)** *Infect. Immun.* 83:324 — M1/M2
  macrophage polarization driving granuloma outcome (the mechanism this wrapper
  foregrounds).

**Known divergences from upstream** (do **not** treat this as numerically
equivalent to GranSim; it reproduces the *qualitative design*, not the
calibrated parameterization):

- Reduced molecular field set — one lumped chemokine + TNF, explicit; GranSim
  resolves several chemokines (CCL2/CCL5/CXCL9…), IFN-γ and IL-10 separately.
- Simplified explicit 5-point-stencil diffusion vs. GranSim's ADI/multigrid
  solver; one diffusion sub-step per tick.
- Reduced T-cell repertoire (Tgam + Treg); GranSim also resolves cytotoxic
  T cells.
- No PK/PD antibiotic module — a single lumped `drug_kill` input stands in for
  the GranSim-CBM / GranSim-PKPD antibiotic effect.
- Dimensionless/model-unit concentrations and per-tick multiplicative growth
  rates; **not** calibrated to GranSim's molecule-per-compartment counts or
  CFU, and the time axis is uncalibrated (model minutes).

**Validating against the real tool.** When a capable environment is available
(an Ubuntu 10.04/12.04 host or container able to run the `GranSim-CBM` binary,
or source obtained directly from the Kirschner lab), compare qualitative
outcomes — containment vs. dissemination as a function of the M1/M2 balance,
bursting-driven bacterial release, chemokine-gradient recruitment — rather than
exact trajectories.

## License

MIT (this reproduction). GranSim itself is the intellectual property of the
Kirschner lab; this package neither redistributes nor claims to be it.
