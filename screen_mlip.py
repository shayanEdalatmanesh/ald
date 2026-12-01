"""
    python screen_mlip.py --refs-only                    # slabs + gas molecules
    python screen_mlip.py                                # all pairs
    python screen_mlip.py --surface Cu111 --precursor TMA  # one pair (for parallel jobs)
"""
import argparse
import json
import time

import numpy as np
from ase.io import read, write
from ase.neighborlist import NeighborList, natural_cutoffs
from ase.optimize import LBFGS
from scipy.sparse.csgraph import connected_components

import config as C
from build import build_molecule, build_surface, random_configs, restore_fixed

MLIP_DIR = C.STRUCT_DIR / "mlip"
REFS = C.DATA_DIR / "mlip_refs.json"
_CALC = None


def calc():
    global _CALC
    if _CALC is None:
        from mace.calculators import mace_mp
        p = C.MLIP
        _CALC = mace_mp(model=p["model"], dispersion=p["dispersion"], damping="bj",
                        dispersion_xc="pbe", default_dtype="float64", device=p["device"])
    return _CALC


def relax(atoms):
    atoms = restore_fixed(atoms)
    atoms.calc = calc()
    t0 = time.time()
    opt = LBFGS(atoms, maxstep=0.2, logfile=None)
    converged = bool(opt.run(fmax=C.MLIP["fmax"], steps=C.MLIP["steps"]))
    return atoms.get_potential_energy(), converged, opt.nsteps, time.time() - t0


def _components(atoms, idx):
    sub = atoms[idx]
    nl = NeighborList(natural_cutoffs(sub, mult=1.15), self_interaction=False, bothways=True)
    nl.update(sub)
    return connected_components(nl.get_connectivity_matrix(sparse=True), directed=False)[0]


def classify(ads, n_slab, n_frag0):
    """physisorbed / chemisorbed / dissociated / desorbed, from geometry only."""
    mol_idx = list(range(n_slab, len(ads)))
    if _components(ads, mol_idx) > n_frag0:
        return "dissociated"
    d = ads.get_all_distances(mic=True)[np.ix_(mol_idx, range(n_slab))]
    if d.min() > 3.5:
        return "desorbed"
    cut = np.array(natural_cutoffs(ads, mult=1.15))
    bonded = d < (cut[mol_idx][:, None] + cut[:n_slab][None, :])
    return "chemisorbed" if bonded.any() else "physisorbed"


def run_refs():
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    MLIP_DIR.mkdir(parents=True, exist_ok=True)
    refs = {"slab": {}, "mol": {}}
    for kind, names, builder in [("slab", C.SURFACES, build_surface), ("mol", C.PRECURSORS, build_molecule)]:
        for name in names:
            atoms = builder(name)
            e, conv, n, t = relax(atoms)
            write(MLIP_DIR / f"{kind}__{name}.extxyz", atoms)
            refs[kind][name] = {"energy": e, "converged": conv, "nsteps": n, "time_s": t}
            print(f"[ref] {kind:4s} {name:10s} E = {e:12.4f} eV  conv={conv} steps={n} {t:.0f}s")
    REFS.write_text(json.dumps(refs, indent=2))


def run_pair(surface, precursor, rng):
    refs = json.loads(REFS.read_text())
    slab = read(MLIP_DIR / f"slab__{surface}.extxyz")
    mol = read(MLIP_DIR / f"mol__{precursor}.extxyz")
    e_slab, e_mol = refs["slab"][surface]["energy"], refs["mol"][precursor]["energy"]
    n_frag0 = _components(mol, list(range(len(mol))))

    rows = []
    for i, ads in enumerate(random_configs(slab, mol, C.N_CONFIGS, rng)):
        e, conv, n, t = relax(ads)
        cid = f"{surface}__{precursor}__{i:03d}"
        write(MLIP_DIR / f"{cid}.extxyz", ads)
        row = {"id": cid, "surface": surface, "precursor": precursor, "idx": i,
               "E_tot": e, "E_ads": e - e_slab - e_mol, "label": classify(ads, len(slab), n_frag0),
               "converged": conv, "nsteps": n, "time_s": t}
        rows.append(row)
        print(f"{cid}  E_ads = {row['E_ads']:7.3f} eV  {row['label']:11s} conv={conv} {t:.0f}s")
    out = C.DATA_DIR / "mlip" / f"{surface}__{precursor}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs-only", action="store_true")
    ap.add_argument("--surface", nargs="*", default=list(C.SURFACES))
    ap.add_argument("--precursor", nargs="*", default=C.PRECURSORS)
    args = ap.parse_args()

    if args.refs_only or not REFS.exists():
        run_refs()
    if not args.refs_only:
        for s in args.surface:
            for p in args.precursor:
                seed = C.SEED + 1000 * list(C.SURFACES).index(s) + C.PRECURSORS.index(p)
                run_pair(s, p, np.random.default_rng(seed))
