import argparse
import json
import os
import time
import warnings

from ase.io import read, write
from atomate2.vasp.jobs.core import RelaxMaker, StaticMaker
from atomate2.vasp.sets.core import RelaxSetGenerator, StaticSetGenerator
from jobflow import run_locally
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Kpoints

import config as C
from build import restore_fixed

warnings.filterwarnings("ignore", message="Overriding POTCARs")

"""
To run one DFT task from dft_runs/manifest.json with atomate2 + custodian:

    python run_dft.py 17          # task index (or uses $SLURM_ARRAY_TASK_ID)
    python run_dft.py 17 --dry    # only write VASP inputs (no POTCAR needed check)
"""

def make_job(t):
    relax = t["kind"] == "relax"
    incar = dict(C.VASP_INCAR)
    if relax:
        incar.update(C.VASP_RELAX)
    if t["system"] == "mol":                 # isolated molecule: no dipole correction needed
        incar.update({"LDIPOL": False, "IDIPOL": None, "ISMEAR": 0, "SIGMA": 0.01})
    gen = (RelaxSetGenerator if relax else StaticSetGenerator)(
        user_incar_settings=incar,
        user_kpoints_settings=Kpoints.gamma_automatic(tuple(t["kpts"])),
        user_potcar_settings=C.POTCARS,
    )
    maker = (RelaxMaker if relax else StaticMaker)(input_set_generator=gen, name=t["id"])
    structure = AseAtomsAdaptor.get_structure(restore_fixed(read(t["structure"])))
    return maker, structure


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("index", nargs="?", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID"))
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    t = json.loads((C.DFT_DIR / "manifest.json").read_text())[int(args.index)]
    run_dir = C.DFT_DIR / "runs" / t["id"]
    out = C.DFT_DIR / "results" / f"{t['id']}.json"
    maker, structure = make_job(t)

    if args.dry:
        maker.input_set_generator.get_input_set(structure, potcar_spec=True).write_input(run_dir)
        print(f"inputs written to {run_dir}")
        raise SystemExit
    if out.exists():
        print(f"{t['id']} already done"); raise SystemExit

    job = maker.make(structure)
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    resp = run_locally(job, create_folders=True, root_dir=str(run_dir), ensure_success=True)
    doc = resp[job.uuid][1].output
    wall = time.time() - t0

    final = AseAtomsAdaptor.get_atoms(doc.output.structure)
    final.info.update({k: v for k, v in t.items() if isinstance(v, (str, int, float))})
    write(run_dir / "final.extxyz", final)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**t, "energy": doc.output.energy, "wall_s": wall,
                               "ncores": int(os.environ.get("SLURM_NTASKS", 1))}, indent=2))
    print(f"{t['id']}  E = {doc.output.energy:.4f} eV  ({wall / 60:.1f} min)")
