import numpy as np
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms
from ase.geometry import get_distances
from ase.io import write
from ase.spacegroup import crystal
from scipy.spatial.transform import Rotation

import config as C


# --- helpers -------------------------------------------------------------------
def set_fixed(atoms, mask):
    """Store fixed atoms both as an ASE constraint and as a per-atom array (survives extxyz)."""
    mask = np.asarray(mask, dtype=bool)
    atoms.set_constraint(FixAtoms(mask=mask))
    if "fixed" in atoms.arrays:
        del atoms.arrays["fixed"]
    atoms.new_array("fixed", mask.astype(int))
    return atoms


def restore_fixed(atoms):
    if "fixed" in atoms.arrays:
        atoms.set_constraint(FixAtoms(mask=atoms.arrays["fixed"].astype(bool)))
    return atoms


def _planes(z, tol=0.3):
    zs = np.sort(z)
    groups = [[zs[0]]]
    for v in zs[1:]:
        if v - groups[-1][-1] < tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.mean(g)) for g in groups]


# --- surfaces ------------------------------------------------------------------
def hydroxylated_alumina(a, c, o_layers, repeat, vacuum, d_oh=0.97, **_):
    bulk = crystal(["Al", "O"], basis=[(0, 0, 0.35216), (0.30624, 0, 0.25)],
                   spacegroup=167, cellpar=[a, a, c, 90, 90, 120])
    stack = bulk.repeat((1, 1, int(np.ceil(o_layers / 6)) + 1))
    z = stack.positions[:, 2]
    planes = _planes(z[stack.symbols == "O"])
    lo, hi = planes[0], planes[o_layers - 1]
    slab = stack[(z > lo - 0.1) & (z < hi + 0.1)]

    sym, z = slab.symbols, slab.positions[:, 2]
    top = np.where((sym == "O") & (np.abs(z - hi) < 0.1))[0]
    bot = np.where((sym == "O") & (np.abs(z - lo) < 0.1))[0]
    n_h = 2 * np.sum(sym == "O") - 3 * np.sum(sym == "Al")   # charge neutrality
    assert n_h == len(top) + len(bot), f"hydroxylation mismatch: need {n_h} H"
    h_pos = [slab.positions[i] + [0, 0, d_oh] for i in top] + \
            [slab.positions[i] - [0, 0, d_oh] for i in bot]
    slab += Atoms("H" * len(h_pos), positions=h_pos)

    slab = slab.repeat((repeat[0], repeat[1], 1))
    slab.center(vacuum=vacuum / 2, axis=2)
    slab.pbc = True
    z = slab.positions[:, 2]
    return set_fixed(slab, z < z.mean())       # fix lower half


def fcc_111(element, a, size, n_fixed_layers, vacuum, **_):
    slab = fcc111(element, size=size, a=a, vacuum=vacuum / 2, periodic=True)
    # ASE tags: 1 = top layer ... size[2] = bottom layer
    return set_fixed(slab, slab.get_tags() > size[2] - n_fixed_layers)


def build_surface(name):
    p = C.SURFACES[name]
    return {"alumina": hydroxylated_alumina, "fcc111": fcc_111}[p["type"]](**p)


# --- gas-phase precursors ------------------------------------------------------
_TET = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
_TRI = np.array([[np.cos(t), np.sin(t), 0] for t in np.deg2rad([0, 120, 240])])


def _mx4(m, x, d):
    return Atoms(m + x * 4, positions=np.vstack([[0, 0, 0], _TET * d]))


def _mx3(m, x, d):
    return Atoms(m + x * 3, positions=np.vstack([[0, 0, 0], _TRI * d]))


def _tma(d_alc=1.96, d_ch=1.09):
    """Monomeric Al(CH3)3, planar AlC3 with staggered methyls (MLIP/DFT relax refine it)."""
    pos, sym = [[0, 0, 0]], ["Al"]
    theta = np.deg2rad(180 - 109.47)
    for u in _TRI:
        cpos = u * d_alc
        pos.append(cpos); sym.append("C")
        w1 = np.array([0, 0, 1.0]); w2 = np.cross(u, w1)
        for phi in np.deg2rad([0, 120, 240]):
            w = np.cos(phi) * w1 + np.sin(phi) * w2
            pos.append(cpos + d_ch * (np.cos(theta) * u + np.sin(theta) * w)); sym.append("H")
    return Atoms(sym, positions=pos)


MOLECULES = {
    "TMA": _tma,
    "AlCl3": lambda: _mx3("Al", "Cl", 2.06),     # monomer (gas phase is partly Al2Cl6)
    "TiCl4": lambda: _mx4("Ti", "Cl", 2.17),
    "ZrCl4": lambda: _mx4("Zr", "Cl", 2.32),
    "HfCl4": lambda: _mx4("Hf", "Cl", 2.31),
}


def build_molecule(name, box=C.GAS_BOX):
    mol = MOLECULES[name]()
    mol.cell = [box] * 3
    mol.pbc = True
    mol.center()
    return set_fixed(mol, np.zeros(len(mol), bool))


# --- adsorption configurations -------------------------------------------------
def random_configs(slab, mol, n, rng):
    """Place `mol` above `slab` at random xy position, orientation and height."""
    configs, tries = [], 0
    z_top = slab.positions[:, 2].max()
    base = mol.positions - mol.get_center_of_mass()
    while len(configs) < n:
        tries += 1
        if tries > 200 * n:
            raise RuntimeError("could not place molecule; check cell size")
        pos = base @ Rotation.random(random_state=rng).as_matrix().T
        f = rng.random(2)
        pos += f[0] * slab.cell[0] + f[1] * slab.cell[1]
        pos[:, 2] += z_top + rng.uniform(*C.START_HEIGHT) - pos[:, 2].min()
        _, d = get_distances(pos, slab.positions, cell=slab.cell, pbc=slab.pbc)
        if d.min() < C.MIN_DIST:
            continue
        ads = slab.copy()
        ads += Atoms(mol.get_chemical_symbols(), positions=pos)
        set_fixed(ads, np.concatenate([slab.arrays["fixed"].astype(bool), np.zeros(len(mol), bool)]))
        ads.info["n_slab"] = len(slab)
        configs.append(ads)
    return configs


if __name__ == "__main__":
    out = C.STRUCT_DIR / "preview"
    out.mkdir(parents=True, exist_ok=True)
    for s in C.SURFACES:
        slab = build_surface(s)
        write(out / f"POSCAR_{s}", slab, format="vasp", direct=True, sort=True)
        print(f"{s:10s} {len(slab):4d} atoms  {slab.get_chemical_formula()}  "
              f"cell {slab.cell.lengths().round(2)}")
    for m in C.PRECURSORS:
        mol = build_molecule(m)
        write(out / f"POSCAR_{m}", mol, format="vasp")
        print(f"{m:10s} {len(mol):4d} atoms")
