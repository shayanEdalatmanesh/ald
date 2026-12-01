from pathlib import Path

ROOT = Path(__file__).resolve().parent
STRUCT_DIR = ROOT / "structures"
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
DFT_DIR = ROOT / "dft_runs"

# --- Systems -----------------------------------------------------------------
PRECURSORS = ["TMA", "AlCl3", "TiCl4", "ZrCl4", "HfCl4"]

# Lattice constants are approximate PBE-D3 values...
SURFACES = {
    # fully hydroxylated alpha-Al2O3(0001): O-terminated both sides, 1 H per terminal O
    "Al2O3_OH": {"type": "alumina", "a": 4.80, "c": 13.10, "o_layers": 5, "repeat": (2, 2), "vacuum": 18.0},
    "Cu111": {"type": "fcc111", "element": "Cu", "a": 3.57, "size": (4, 4, 4), "n_fixed_layers": 2, "vacuum": 18.0},
}

# --- Configuration sampling ----------------------------------------------------
N_CONFIGS = 30        # random adsorption configurations per precursor/surface pair
SEED = 42
START_HEIGHT = (2.3, 2.8)  # Å, gap between lowest molecular atom and top surface atom
MIN_DIST = 1.6        # Å, reject initial placements closer than this
GAS_BOX = 20.0        # Å, cubic box for gas-phase molecules

# --- MLIP ----------------------------------------------------------------------
MLIP = {
    "model": "medium",      # MACE-MP-0 medium (trained on PBE/PBE+U MPtrj)
    "dispersion": True,     # add D3(BJ) to match IVDW = 12 in VASP
    "device": "cuda",       # "cpu" if no GPU
    "fmax": 0.05,           # eV/Å
    "steps": 400,
}

# --- DFT selection -------------------------------------------------------------
N_STATIC = 8          # DFT single points on the top-N MLIP minima per pair
N_RELAX = 1           # full DFT relaxations of the top-N per pair
DEDUP_TOL = 0.02      # eV, treat minima closer than this as duplicates

# --- VASP ----------------------------------------------------------------------
KPOINTS = {"Al2O3_OH": (3, 3, 1), "Cu111": (4, 4, 1), "gas": (1, 1, 1)}

VASP_INCAR = {
    "GGA": "PE", "ENCUT": 520, "PREC": "Accurate", "EDIFF": 1e-5,
    "ISMEAR": 0, "SIGMA": 0.05, "ISPIN": 1, "LDAU": False,
    "IVDW": 12, "LASPH": True, "LREAL": "Auto", "ALGO": "Fast", "NELM": 200,
    "LDIPOL": True, "IDIPOL": 3,
    "LWAVE": False, "LCHARG": False, "LAECHG": False, "LVHAR": False, "LVTOT": False,
    # "NCORE": 4, "KPAR": 1,  # tune for your cluster
}
VASP_RELAX = {"IBRION": 2, "ISIF": 2, "NSW": 200, "EDIFFG": -0.03, "POTIM": 0.3}
POTCARS = {"Ti": "Ti_pv", "Zr": "Zr_sv", "Hf": "Hf_pv", "Cu": "Cu_pv", "Al": "Al", "Cl": "Cl"}
