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

1. The MLIP reproduces the DFT ranking almost perfectly on
   hydroxylated alumina, with a small uniform overbinding (~0.13 eV).
2. The MLIP overbinds on Cu(111) by ~1.3 eV (1.05 eV for HfCl₄ to 1.66 eV for TMA).
3. MACE-MP-0 overstates the preference for Cu
   by ~1–1.5 eV and predicts that AlCl₃ prefers Cu, whereas DFT finds it prefers alumina.
4. The initial hydroxylated slab was trapped in a symmetric saddle point (all O–H bonds vertical), 2.3 eV above a true minimum. Every
   adsorbate "gained" that energy, so alumina appeared to bind everything strongly. A slab-part energy
   check (`fix_slab_ref.py`) caught it; after the fix, the selectivity conclusion flipped.

![parity](figures/parity.png)

## Selectivity

Selectivity = E_ads(Al₂O₃) − E_ads(Cu); positive means the precursor binds more strongly on Cu.
"Best" is the lowest-energy configuration; DFT values are full PBE-D3 relaxations of the top MLIP
candidate.

| Precursor | MLIP Al₂O₃ | MLIP Cu | DFT Al₂O₃ | DFT Cu | MLIP selectivity | DFT selectivity |
|---|---|---|---|---|---|---|
| AlCl₃ | −2.15 | −3.13 | −2.43 | −1.92 | +0.98 | **−0.51** |
| HfCl₄ | −0.82 | −2.37 | −1.11 | −1.57 | +1.55 | +0.46 |
| TMA | −0.25 | −2.68 | −0.20 | −1.23 | +2.42 | +1.03 |
| TiCl₄ | −0.72 | −2.86 | −0.58 | −1.83 | +2.14 | +1.25 |
| ZrCl₄ | −0.93 | −2.82 | −1.11 | −1.77 | +1.89 | +0.65 |

AlCl₃ is the only precursor that prefers the oxide in DFT. It is a flat, strongly Lewis-acidic molecule
that forms an Al–O adduct with the surface, while the tetrahedral MCl₄ molecules only physisorb on the
fully OH-covered surface. The MLIP preserves the *order* of selectivity across precursors fairly
well (only the top two swap), but not its magnitude or, for AlCl₃, its sign.

![selectivity](figures/selectivity.png)

## Cost

- MLIP: 300 relaxations in 0.65 GPU-hours (one A100), about 8 s per relaxation
- DFT: 101 calculations (77 adsorbate single points, 10 adsorbate relaxations, references), ~4,000
  core-hours; a single point on a ~120-atom slab costs ~2.4 core-hours

## Methods

| Step | Details |
|---|---|
| Surfaces | Fully hydroxylated α-Al₂O₃(0001), 2×2, 116 atoms (O-terminated, 1 H per terminal O, charge neutral); Cu(111) 4×4×4, 64 atoms. Lower half fixed. |
| Precursors | TMA, AlCl₃, TiCl₄, ZrCl₄, HfCl₄ (gas-phase monomers) |
| Sampling | 30 random positions/orientations per pair, 2.3-2.8 Å above the surface (300 total) |
| MLIP | MACE-MP-0 medium + D3(BJ), float64, LBFGS to 0.05 eV/Å |
| Labels | Geometric: physisorbed / chemisorbed / dissociated / desorbed |
| Selection | Top 8 unique minima per pair (0.02 eV dedup) → DFT single points; best one → DFT relaxation |
| DFT | VASP 6.4.1, PBE + D3(BJ) (`IVDW = 12`), 520 eV, PBE_64 PAW, Γ-centred 2×2×1 (Al₂O₃) / 4×4×1 (Cu), ISPIN = 1, no +U, no dipole correction; run through atomate2 + custodian |

Adsorption energy: E_ads = E(slab + molecule) - E(slab) - E(molecule), with all three terms from the
same method and, for the single points, at the same (MLIP) geometries ("DFT//MLIP").

## The reference-slab issue

The hydroxylated slab was built with every O-H bond pointing straight up. By symmetry there is no
lateral force on those H atoms, so the optimiser converged to a saddle point. Adsorbates broke the
symmetry, the OH network relaxed into a hydrogen-bonded arrangement, and the energy gained (~2 eV)
was counted as adsorption energy. Signs: "physisorbed" molecules with E_ads of −3 to −5 eV, and
DFT agreeing with those values (the artefact was in the reference, not in the energy model).

`fix_slab_ref.py check` compares the slab part of each relaxed configuration with the reference
(alumina: −1.6 to −2.1 eV below; Cu: +0.05 to +0.2 eV, i.e. normal adsorbate-induced strain).
`fix_slab_ref.py fix` rattles and re-relaxes the clean slab six times, keeps the lowest minimum, and
archives the affected results. The six trials spread over ~0.3 eV, which sets the uncertainty of the
absolute alumina adsorption energies.

## Limitations

- **Adsorption, not growth.** Ligand exchange (e.g. M-Cl + surface OH → M-O-surface + HCl) and its
  barriers are not modelled. Growth selectivity on the oxide depends on that step.
- **Fully hydroxylated alumina** is an idealised limit; real ALD surfaces are partially
  dehydroxylated at process temperature. TMA binds only weakly here (~−0.2 eV) in both MLIP and DFT,
  probably because the OH layer and its methyl groups block an Al–O adduct, or because random sampling
  never found it.
- **Energies, not free energies.** No vibrational, entropic or temperature corrections.
- **Monomers only.** TMA and AlCl₃ are partly dimeric in the gas phase.
  
## Next steps

1. **Fine-tune MACE-MP-0** on the DFT single points and relaxation trajectories (several hundred
   frames), with multihead replay to avoid forgetting and D3 removed from the labels to avoid double
   counting. Test on a held-out precursor.
   
## Reproduce

```bash
pip install atomate2 jobflow custodian pymatgen ase mace-torch torch-dftd tabulate

python build.py                              # preview structures
sbatch slurm/mlip.sh --refs-only             # MLIP references (slabs + molecules)
python fix_slab_ref.py fix Al2O3_OH          # escape the symmetric OH saddle (see above)
sbatch slurm/mlip.sh                         # 300 adsorption relaxations
python prepare_dft.py                        # choose DFT tasks, print sbatch command
sbatch --array=0-<N-1>%20 slurm/dft_array.sh # VASP via atomate2 + custodian
python analyze.py                            # figures/ and results.md
```

All settings are in `config.py`. VASP needs `VASP_CMD` in an atomate2 config file and
`PMG_VASP_PSP_DIR` set in pymatgen. Finished tasks are skipped, so failed array tasks can simply be
resubmitted. A relaxation that hits the wall-time limit can be resumed from its last geometry by saving
it as `structures/mlip/restart__<task>.extxyz`.

```
├── config.py          all settings
├── build.py           slabs, molecules, random configurations
├── screen_mlip.py     MACE relaxations and labels
├── fix_slab_ref.py    reference-slab check and fix
├── prepare_dft.py     DFT task selection
├── run_dft.py         one VASP task via atomate2
├── analyze.py         statistics and figures
├── data/              MLIP results (JSON)
├── dft_runs/results/  DFT energies (JSON)
└── figures/
```
