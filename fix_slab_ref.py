import json
import shutil
import sys
import time

import numpy as np
from ase.io import read, write

import config as C
from screen_mlip import MLIP_DIR, REFS, calc, relax


def check():
    refs = json.loads(REFS.read_text())
    for s in C.SURFACES:
        e_ref = refs["slab"][s]["energy"]
        print(f"\n{s}: E(slab part of relaxed config) - E(reference slab), eV")
        for p in C.PRECURSORS:
            d = []
            for f in sorted(MLIP_DIR.glob(f"{s}__{p}__*.extxyz")):
                a = read(f)
                slab = a[: int(a.info["n_slab"])]
                slab.calc = calc()
                d.append(slab.get_potential_energy() - e_ref)
            if d:
                d = np.array(d)
                print(f"  {p:6s}  mean {d.mean():7.2f}  min {d.min():7.2f}  max {d.max():7.2f}  (n={len(d)})")
    print("\nStrongly negative values = the reference slab is not a minimum (artefact).")


def fix(surface, n_trials=6, sigma=0.15):
    refs = json.loads(REFS.read_text())
    old_e = refs["slab"][surface]["energy"]
    slab0 = read(MLIP_DIR / f"slab__{surface}.extxyz")
    free = ~slab0.arrays["fixed"].astype(bool)

    best = None
    for seed in range(n_trials):
        s = slab0.copy()
        s.positions[free] += np.random.default_rng(seed).normal(0, sigma, (free.sum(), 3))
        e, conv, n, t = relax(s)
        print(f"trial {seed}: E = {e:.4f} eV  ({e - old_e:+.3f} vs old)  conv={conv} steps={n}")
        if conv and (best is None or e < best[0]):
            best = (e, s, n, t)
    if best is None:
        sys.exit("no converged trial; increase MLIP steps")

    e, s, n, t = best
    stamp = time.strftime("%Y%m%d-%H%M")
    archive = C.ROOT / f"archive_{surface}_{stamp}"
    archive.mkdir()
    shutil.copy(MLIP_DIR / f"slab__{surface}.extxyz", archive)
    shutil.copy(REFS, archive)
    for f in list(MLIP_DIR.glob(f"{surface}__*.extxyz")) + list((C.DATA_DIR / "mlip").glob(f"{surface}__*.json")):
        shutil.move(str(f), archive)
    for f in list((C.DFT_DIR / "results").glob(f"*{surface}*.json")) + \
             [d for d in (C.DFT_DIR / "runs").glob(f"*{surface}*") if d.is_dir()]:
        shutil.move(str(f), archive)

    write(MLIP_DIR / f"slab__{surface}.extxyz", s)
    refs["slab"][surface] = {"energy": e, "converged": True, "nsteps": n, "time_s": t}
    REFS.write_text(json.dumps(refs, indent=2))
    print(f"\nnew reference: {e:.4f} eV ({e - old_e:+.3f} eV lower). Old results moved to {archive.name}/")
    print(f"next:  python screen_mlip.py --surface {surface}   (then prepare_dft.py + DFT for the new tasks)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        check()
    elif sys.argv[1:2] == ["fix"] and len(sys.argv) == 3:
        fix(sys.argv[2])
    else:
        print(__doc__)
