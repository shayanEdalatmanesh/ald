# Can a universal MLIP screen ALD precursors? MACE-MP-0 vs DFT on Al₂O₃ and Cu

A small, end-to-end screening funnel for atomic layer deposition (ALD) chemistry: random
adsorption sampling, relaxation with a universal machine-learned interatomic potential (MLIP),
then DFT validation of the best candidates.

**Question:** is MACE-MP-0 (+D3) accurate enough to rank ALD precursor adsorption on an oxide and a
metal surface, and to predict oxide-versus-metal selectivity, without running DFT on everything?

## Key findings

| | Hydroxylated α-Al₂O₃(0001) | Cu(111) |
|---|---|---|
| MAE vs DFT (single points) | **0.17 eV** | **1.34 eV** |
| Mean error (DFT − MLIP) | +0.13 eV | +1.34 eV |
| Spearman rank correlation | **0.98** | **0.57** |
| Configurations (DFT single points) | 37 | 40 |

1. **The oxide is screenable as is.** The MLIP reproduces the DFT ranking almost perfectly on
   hydroxylated alumina, with a small uniform overbinding (~0.13 eV).
2. **The MLIP overbinds on Cu(111) by ~1.3 eV** (1.05 eV for HfCl₄ to 1.66 eV for TMA), and the
   ~0.3 eV scatter left after removing the offset scrambles the ranking of configurations.
3. **It exaggerates selectivity and gets one sign wrong.** The MLIP overstates the preference for Cu
   by ~1–1.5 eV and predicts that AlCl₃ prefers Cu, whereas DFT finds it prefers alumina.
4. **A reference-state artefact reversed the first conclusion.** The initial hydroxylated slab was
   trapped in a symmetric saddle point (all O–H bonds vertical), 2.3 eV above a true minimum. Every
   adsorbate "gained" that energy, so alumina appeared to bind everything strongly. A slab-part energy
   check (`fix_slab_ref.py`) caught it; after the fix, the selectivity conclusion flipped.

![parity](figures/parity.png)
