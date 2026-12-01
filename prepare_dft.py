import json

import config as C

MLIP_DIR = C.STRUCT_DIR / "mlip"


def select(rows):
    good = sorted((r for r in rows if r["converged"] and r["label"] != "desorbed"),
                  key=lambda r: r["E_ads"])
    picked = []
    for r in good:
        if all(abs(r["E_ads"] - p["E_ads"]) > C.DEDUP_TOL for p in picked):
            picked.append(r)
        if len(picked) == C.N_STATIC:
            break
    return picked


def task(tid, kind, system, struct, kpts, **extra):
    return {"id": f"{kind}__{tid}", "kind": kind, "system": system,
            "structure": str(struct), "kpts": list(kpts), **extra}


if __name__ == "__main__":
    tasks = []
    for s in C.SURFACES:
        for kind in ("static", "relax"):
            tasks.append(task(f"slab__{s}", kind, "slab", MLIP_DIR / f"slab__{s}.extxyz",
                              C.KPOINTS[s], surface=s))
    for p in C.PRECURSORS:
        for kind in ("static", "relax"):
            tasks.append(task(f"mol__{p}", kind, "mol", MLIP_DIR / f"mol__{p}.extxyz",
                              C.KPOINTS["gas"], precursor=p))

    for f in sorted((C.DATA_DIR / "mlip").glob("*.json")):
        picked = select(json.loads(f.read_text()))
        for rank, r in enumerate(picked):
            meta = dict(surface=r["surface"], precursor=r["precursor"], mlip_id=r["id"], rank=rank)
            struct = MLIP_DIR / f"{r['id']}.extxyz"
            tasks.append(task(r["id"], "static", "ads", struct, C.KPOINTS[r["surface"]], **meta))
            if rank < C.N_RELAX:
                tasks.append(task(r["id"], "relax", "ads", struct, C.KPOINTS[r["surface"]], **meta))

    C.DFT_DIR.mkdir(parents=True, exist_ok=True)
    (C.DFT_DIR / "manifest.json").write_text(json.dumps(tasks, indent=2))
    n_rel = sum(t["kind"] == "relax" for t in tasks)
    print(f"{len(tasks)} DFT tasks ({len(tasks) - n_rel} static, {n_rel} relax)")
    print(f"submit with:  sbatch --array=0-{len(tasks) - 1}%20 slurm/dft_array.sh")
