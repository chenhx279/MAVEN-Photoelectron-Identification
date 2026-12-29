# -*- coding: utf-8 -*-
"""Altitude-SZA photoelectron occurrence map for 2017 (near-0 deg PA).

Runs the project MLP over the full 2017 database (day by day), bins records on
an Alt x SZA grid in three |B| ranges, and draws the three-panel figure with the
EUV terminator. Also computes the same map from the library's stored
`prediction` for comparison.

Run:  python src/make_alt_sza_map.py
"""
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import h5py
import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "实验数据与说明")
OUT_FIG = os.path.join(ROOT, "outputs", "figures")
OUT_STATS = os.path.join(ROOT, "outputs", "stats")
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(OUT_STATS, exist_ok=True)

ALT_EDGES = np.arange(100, 1001, 50.0)       # 19 bins
SZA_EDGES = np.arange(0, 181, 2.0)           # 90 bins
NA, NS = len(ALT_EDGES) - 1, len(SZA_EDGES) - 1
B_BINS = [(50.0, np.inf), (30.0, 50.0), (-np.inf, 30.0)]
B_LABELS = ["|B| > 50 nT", "30 < |B| ≤ 50 nT", "|B| ≤ 30 nT"]
MIN_COUNT = 10

d = np.load(os.path.join(ROOT, "dataset", "swea26_seed42.npz"))
cols = d["channel_index"]
model = joblib.load(os.path.join(ROOT, "mlp", "results", "mlp_model.joblib"))


def empty():
    return np.zeros((len(B_BINS), NA, NS), dtype=np.int64)


cnt_mlp, ph_mlp = empty(), empty()
cnt_lib, ph_lib = empty(), empty()
tot = {"n": 0, "valid": 0, "photo": 0, "valid_mlp": 0, "photo_mlp": 0}

with h5py.File(os.path.join(DATA, "SWEA_2017_PA0_below1000km.h5"), "r") as f:
    dates = [x.decode() for x in f["dates"][:]]
    t0 = time.time()
    for k, date in enumerate(dates, 1):
        g = f["days"][date]
        flux = g["flux"][:]
        alt = g["altitude_km"][:]
        sza = g["sza_deg"][:]
        b = g["background_b_nT"][:]
        q = g["quality"][:]
        binning = g["binning"][:]
        lib = g["prediction"][:]

        sub = flux[:, cols]
        with np.errstate(invalid="ignore", divide="ignore"):
            X = np.abs(np.log10(np.where(sub > 0, sub, np.nan)))
        frac = np.isfinite(X).mean(axis=1)

        valid_mlp = (q == 2) & (binning == 1) & (frac >= 0.8)
        valid_lib = (q == 2) & (binning == 1) & (lib >= 0)

        pred_mlp = np.zeros(len(lib), dtype=bool)
        if valid_mlp.any():
            pred_mlp[valid_mlp] = model.predict_proba(X[valid_mlp])[:, 1] >= 0.5
        pred_lib = np.zeros(len(lib), dtype=bool)
        pred_lib[valid_lib] = lib[valid_lib] == 1

        ai = np.digitize(alt, ALT_EDGES) - 1
        si = np.digitize(sza, SZA_EDGES) - 1
        inside = (ai >= 0) & (ai < NA) & (si >= 0) & (si < NS)
        code = ai * NS + si
        ncell = NA * NS

        for bi, (lo, hi) in enumerate(B_BINS):
            m = inside & (b >= lo) & (b < hi)
            for valid, pred, cnt, ph in ((valid_mlp, pred_mlp, cnt_mlp, ph_mlp),
                                          (valid_lib, pred_lib, cnt_lib, ph_lib)):
                sel = m & valid
                cnt[bi] += np.bincount(code[sel], minlength=ncell).reshape(NA, NS)
                ph[bi] += np.bincount(code[sel & pred], minlength=ncell).reshape(NA, NS)

        tot["n"] += len(lib)
        tot["valid_mlp"] += int(valid_mlp.sum())
        tot["photo_mlp"] += int((valid_mlp & pred_mlp).sum())
        tot["valid"] += int(valid_lib.sum())
        tot["photo"] += int((valid_lib & pred_lib).sum())

        if k % 50 == 0 or k == len(dates):
            print(f"{k}/{len(dates)} days, {time.time() - t0:.0f}s", flush=True)

rate_mlp = np.where(cnt_mlp >= MIN_COUNT, 100.0 * ph_mlp / np.maximum(cnt_mlp, 1), np.nan)
rate_lib = np.where(cnt_lib >= MIN_COUNT, 100.0 * ph_lib / np.maximum(cnt_lib, 1), np.nan)

term = np.loadtxt(os.path.join(DATA, "terminator.txt"))


def draw(rate, path, title):
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 9.4), sharex=True, dpi=190,
                             gridspec_kw={"hspace": 0.14})
    cmap = plt.get_cmap("jet").copy()
    cmap.set_bad("#d9d9d9")
    for ax, bi, lab in zip(axes, range(3), B_LABELS):
        z = np.ma.masked_invalid(rate[bi])
        mesh = ax.pcolormesh(SZA_EDGES, ALT_EDGES, z, cmap=cmap, vmin=0, vmax=100,
                             shading="flat")
        ax.plot(term[:, 0], term[:, 1], "k-", lw=1.1, label="EUV terminator")
        ax.set_ylim(100, 1000)
        ax.set_xlim(0, 180)
        ax.set_ylabel("Altitude (km)")
        ax.text(0.985, 0.5, lab, transform=ax.transAxes, rotation=90,
                ha="right", va="center", fontsize=8, color="0.15")
        ax.tick_params(labelsize=8)
        ax.text(0.015, 0.93, "(%s)" % "abc"[bi], transform=ax.transAxes,
                fontsize=10, va="top")
    axes[0].set_title(title, fontsize=11)
    axes[0].legend(loc="lower right", fontsize=7.5, framealpha=0.85)
    axes[-1].set_xlabel("SZA (°)")
    axes[-1].set_xticks([0, 20, 40, 60, 80, 100, 120, 140, 160])
    cbar = fig.colorbar(mesh, ax=axes, fraction=0.035, pad=0.035)
    cbar.set_label("Occurrence (%)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


draw(rate_mlp, os.path.join(OUT_FIG, "alt_sza_occurrence_mlp.png"),
     "Photoelectron occurrence, 2017 (MLP, near-0° PA)")
draw(rate_lib, os.path.join(OUT_FIG, "alt_sza_occurrence_library.png"),
     "Photoelectron occurrence, 2017 (library prediction)")

np.savez_compressed(os.path.join(OUT_STATS, "alt_sza_occ.npz"),
                    alt_edges=ALT_EDGES, sza_edges=SZA_EDGES,
                    cnt_mlp=cnt_mlp, ph_mlp=ph_mlp,
                    cnt_lib=cnt_lib, ph_lib=ph_lib)

summary = {
    "grid": {"alt_edges": ALT_EDGES.tolist(), "sza_edges": SZA_EDGES.tolist(),
             "min_count": MIN_COUNT},
    "b_bins": [[str(lo), str(hi)] for lo, hi in B_BINS],
    "totals": tot,
    "rates": {
        "mlp_overall_pct": round(100 * tot["photo_mlp"] / max(tot["valid_mlp"], 1), 2),
        "library_overall_pct": round(100 * tot["photo"] / max(tot["valid"], 1), 2),
        "mlp_per_bin_pct": [
            round(100 * ph_mlp[i].sum() / max(cnt_mlp[i].sum(), 1), 2) for i in range(3)],
        "library_per_bin_pct": [
            round(100 * ph_lib[i].sum() / max(cnt_lib[i].sum(), 1), 2) for i in range(3)],
    },
}
with open(os.path.join(OUT_STATS, "alt_sza_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2)
print(json.dumps(summary["rates"], ensure_ascii=False, indent=2))
