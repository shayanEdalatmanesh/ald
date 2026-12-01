import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C


def load():
    mlip = pd.DataFrame([r for f in sorted((C.DATA_DIR / "mlip").glob("*.json"))
                         for r in json.loads(f.read_text())])
    refs = json.loads((C.DATA_DIR / "mlip_refs.json").read_text())
    res = [json.loads(f.read_text()) for f in (C.DFT_DIR / "results").glob("*.json")]
    dft = pd.DataFrame(res) if res else pd.DataFrame(columns=["kind", "system"])
    return mlip, refs, dft


def dft_eads(dft, kind):
    d = dft[dft.kind == kind]
    slab = d[d.system == "slab"].set_index("surface").energy
    mol = d[d.system == "mol"].set_index("precursor").energy
    ads = d[d.system == "ads"].copy()
    ok = ads.surface.isin(slab.index) & ads.precursor.isin(mol.index)
    ads = ads[ok]
    ads["E_ads_dft"] = ads.energy.values - slab[ads.surface].values - mol[ads.precursor].values
    return ads


def stats(x, y):
    err = np.asarray(y) - np.asarray(x)
    rho = spearmanr(x, y).statistic if len(x) > 2 else np.nan
    return {"n": len(x), "MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "mean_err": err.mean(), "spearman": rho}


def main():
    C.FIG_DIR.mkdir(exist_ok=True)
    mlip, refs, dft = load()
    lines = ["# Results\n"]

    # 1. MLIP screening overview ------------------------------------------------
    pairs = [(s, p) for s in C.SURFACES for p in C.PRECURSORS]
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(pairs), 4))
    colors = {"physisorbed": "tab:blue", "chemisorbed": "tab:orange",
              "dissociated": "tab:red", "desorbed": "tab:gray"}
    for i, (s, p) in enumerate(pairs):
        d = mlip[(mlip.surface == s) & (mlip.precursor == p)]
        jitter = np.random.default_rng(i).uniform(-0.2, 0.2, len(d))
        ax.scatter(i + jitter, d.E_ads, c=d.label.map(colors), s=14)
    ax.set_xticks(range(len(pairs)), [f"{p}\n{s}" for s, p in pairs], rotation=60, fontsize=7)
    ax.set_ylabel("MLIP E_ads (eV)")
    ax.legend(handles=[plt.Line2D([], [], ls="", marker="o", color=c, label=l) for l, c in colors.items()],
              fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "mlip_screening.png", dpi=200); plt.close(fig)

    counts = mlip.groupby(["surface", "precursor", "label"]).size().unstack(fill_value=0)
    lines += ["## MLIP screening\n", f"{len(mlip)} configurations relaxed.\n",
              counts.to_markdown(), "\n"]

    # 2. DFT//MLIP parity ---------------------------------------------------------
    sp = dft_eads(dft, "static")
    if len(sp):
        sp = sp.merge(mlip[["id", "E_ads"]], left_on="mlip_id", right_on="id", suffixes=("", "_m"))
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        markers = dict(zip(C.SURFACES, "os^D"))
        for (s, p), d in sp.groupby(["surface", "precursor"]):
            ax.scatter(d.E_ads, d.E_ads_dft, marker=markers[s], s=22,
                       color=f"C{C.PRECURSORS.index(p)}", label=f"{p} / {s}")
        lim = [min(sp.E_ads.min(), sp.E_ads_dft.min()) - 0.2, max(sp.E_ads.max(), sp.E_ads_dft.max()) + 0.2]
        ax.plot(lim, lim, "k--", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("MLIP E_ads (eV)"); ax.set_ylabel("DFT E_ads at MLIP geometry (eV)")
        ax.legend(fontsize=6, frameon=False)
        fig.tight_layout(); fig.savefig(C.FIG_DIR / "parity.png", dpi=200); plt.close(fig)

        rows = {"all": stats(sp.E_ads, sp.E_ads_dft)}
        rows.update({s: stats(d.E_ads, d.E_ads_dft) for s, d in sp.groupby("surface")})
        rows.update({f"{p}/{s}": stats(d.E_ads, d.E_ads_dft) for (s, p), d in sp.groupby(["surface", "precursor"])})
        lines += ["## MLIP vs DFT (single points)\n",
                  pd.DataFrame(rows).T.round(3).to_markdown(), "\n"]

    # 3. Selectivity from relaxed DFT --------------------------------------------
    rl = dft_eads(dft, "relax")
    best_m = mlip[mlip.label != "desorbed"].groupby(["precursor", "surface"]).E_ads.min().unstack()
    sel = pd.DataFrame({f"MLIP {s}": best_m.get(s) for s in C.SURFACES})
    if len(rl):
        best_d = rl.groupby(["precursor", "surface"]).E_ads_dft.min().unstack()
        for s in C.SURFACES:
            sel[f"DFT {s}"] = best_d.get(s)
    s0, s1 = list(C.SURFACES)[:2]
    sel["MLIP selectivity"] = sel[f"MLIP {s0}"] - sel[f"MLIP {s1}"]
    if f"DFT {s0}" in sel and f"DFT {s1}" in sel:
        sel["DFT selectivity"] = sel[f"DFT {s0}"] - sel[f"DFT {s1}"]
    lines += [f"## Best adsorption energy and selectivity (E_ads {s0} − E_ads {s1}, eV)\n",
              sel.round(3).to_markdown(), "\n"]

    fig, ax = plt.subplots(figsize=(5, 3.5))
    x = np.arange(len(sel)); w = 0.2
    cols = [c for c in sel.columns if c.startswith(("MLIP ", "DFT ")) and "selectivity" not in c]
    for k, c in enumerate(cols):
        ax.bar(x + (k - (len(cols) - 1) / 2) * w, sel[c], w, label=c)
    ax.set_xticks(x, sel.index); ax.set_ylabel("best E_ads (eV)"); ax.axhline(0, c="k", lw=0.6)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "selectivity.png", dpi=200); plt.close(fig)

    # 4. Cost ---------------------------------------------------------------------
    mlip_h = (mlip.time_s.sum() + sum(v["time_s"] for k in refs for v in refs[k].values())) / 3600
    lines += ["## Cost\n", f"- MLIP: {len(mlip)} relaxations, {mlip_h:.2f} h wall time "
              f"(device: {C.MLIP['device']})"]
    if len(dft):
        core_h = (dft.wall_s * dft.ncores).sum() / 3600
        lines.append(f"- DFT: {len(dft)} calculations, {core_h:.0f} core-hours")
    (C.ROOT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
