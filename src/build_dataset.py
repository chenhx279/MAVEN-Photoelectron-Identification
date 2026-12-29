# -*- coding: utf-8 -*-
"""Build the 26-channel SWEA training dataset from SWEA_training.h5.

Steps: select 10-200 eV channels -> drop exact duplicates -> stratified 70/15/15
split -> write npz + csv + manifest. Deterministic (seed=42).

Run:  python src/build_dataset.py
"""
import csv
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone

import h5py
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "实验数据与说明", "SWEA_training.h5")
OUT = os.path.join(ROOT, "dataset")

SEED = 42
ENERGY_LO, ENERGY_HI = 10.0, 200.0
FRACTIONS = (0.70, 0.15, 0.15)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)

    with h5py.File(SRC, "r") as f:
        X64 = f["X"][:]
        y = f["y"][:]
        energy64 = f["energy_eV"][:]
        src_attr = dict(f.attrs)

    cols = np.where((energy64 >= ENERGY_LO) & (energy64 <= ENERGY_HI))[0]
    energy = energy64[cols]
    assert len(cols) == 26, f"expected 26 channels, got {len(cols)}"
    X = X64[:, cols]

    n_before = X.shape[0]

    # exact duplicates on the 26-channel vector (NaN pattern included)
    key = np.nan_to_num(X, nan=-999.0)
    _, keep = np.unique(key, axis=0, return_index=True)
    keep = np.sort(keep)
    X, y, source_index = X[keep], y[keep], keep
    n_after = X.shape[0]

    n_valid = np.isfinite(X).sum(axis=1).astype(np.int8)
    valid_frac = (n_valid / X.shape[1]).astype(np.float32)

    # keep only rows passing the course validity rule (all pass on 26 channels, assert it)
    ok = valid_frac >= 0.80
    assert ok.all(), "some rows fall below 80% valid on the 26 channels"

    # stratified 70/15/15
    idx = np.arange(n_after)
    tr, rest = train_test_split(idx, test_size=1 - FRACTIONS[0],
                                stratify=y, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.5,
                              stratify=y[rest], random_state=SEED)
    tr, va, te = np.sort(tr), np.sort(va), np.sort(te)

    train_median = np.nanmedian(X[tr], axis=0).astype(np.float32)

    def pack(ids):
        return (X[ids].astype(np.float32), y[ids].astype(np.uint8),
                source_index[ids].astype(np.int32), valid_frac[ids],
                n_valid[ids])

    Xtr, ytr, itr, vftr, nvtr = pack(tr)
    Xva, yva, iva, vfva, nvva = pack(va)
    Xte, yte, ite, vfte, nvte = pack(te)

    feat_names = np.array([f"E{e:.1f}" for e in energy])

    npz_path = os.path.join(OUT, f"swea26_seed{SEED}.npz")
    np.savez_compressed(
        npz_path,
        X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva, X_test=Xte, y_test=yte,
        valid_frac_train=vftr, valid_frac_val=vfva, valid_frac_test=vfte,
        n_valid_train=nvtr, n_valid_val=nvva, n_valid_test=nvte,
        source_index_train=itr, source_index_val=iva, source_index_test=ite,
        energy_eV=energy.astype(np.float32),
        channel_index=cols.astype(np.int32),
        feature_names=feat_names,
        train_median=train_median,
    )

    # portable long CSV: split column + 26 features
    csv_path = os.path.join(OUT, f"swea26_seed{SEED}.csv")
    split_of = np.empty(n_after, dtype=object)
    split_of[tr] = "train"
    split_of[va] = "val"
    split_of[te] = "test"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "split", "label", "source_index", "n_valid", *feat_names])
        for i in range(n_after):
            feats = ["" if not np.isfinite(v) else f"{v:.6f}" for v in X[i]]
            w.writerow([i, split_of[i], int(y[i]), int(source_index[i]), int(n_valid[i]), *feats])

    def stats(ids, ys):
        return {
            "n": int(len(ids)),
            "photoelectron": int((ys == 1).sum()),
            "non_photoelectron": int((ys == 0).sum()),
            "photoelectron_ratio": round(float((ys == 1).mean()), 4),
            "mean_valid_channels": round(float(np.mean(n_valid[ids])), 3),
        }

    manifest = {
        "name": "MAVEN SWEA 光电子 26 能道训练集",
        "version": "1.0",
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "seed": SEED,
        "source": {
            "file": os.path.relpath(SRC, ROOT).replace("\\", "/"),
            "sha256": sha256(SRC),
            "bytes": os.path.getsize(SRC),
            "samples": int(n_before),
            "energy_channels": 64,
            "stored_transform": "abs(log10(direction-mean differential energy flux))",
        },
        "selection": {
            "energy_range_eV": [ENERGY_LO, ENERGY_HI],
            "n_channels": 26,
            "channel_index_0based": cols.tolist(),
            "energy_eV_descending": [round(float(e), 4) for e in energy],
            "note": "columns follow the original descending energy order",
        },
        "dedup": {
            "before": int(n_before),
            "after": int(n_after),
            "removed": int(n_before - n_after),
            "key": "exact equality on the 26 channels, NaN positions included",
        },
        "validity": {
            "rule": "fraction of finite values among the 26 channels >= 0.80",
            "all_rows_pass": True,
            "min_valid_channels": int(n_valid.min()),
        },
        "split": {
            "fractions": list(FRACTIONS),
            "stratified_by": "label",
            "train": stats(tr, ytr),
            "val": stats(va, yva),
            "test": stats(te, yte),
        },
        "missing": {
            "nan_total": int(np.isnan(X).sum()),
            "nan_fraction": round(float(np.isnan(X).mean()), 4),
            "rows_with_any_nan": int(np.isnan(X).any(axis=1).sum()),
        },
        "outputs": [],
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "h5py": h5py.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
        },
        "usage_note": "NaN 保留；插补与标准化必须在训练折内拟合（train_median 已给出）。",
    }
    for path in (npz_path, csv_path):
        manifest["outputs"].append({
            "file": os.path.relpath(path, ROOT).replace("\\", "/"),
            "bytes": os.path.getsize(path),
            "sha256": sha256(path),
        })

    man_path = os.path.join(OUT, "manifest.json")
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print("channels:", len(cols), "energy", energy[0], "->", energy[-1])
    print("dedup:", n_before, "->", n_after, "(removed %d)" % (n_before - n_after))
    print("split:", {"train": len(tr), "val": len(va), "test": len(te)})
    print("class train:", stats(tr, ytr))
    print("wrote:", npz_path)
    print("wrote:", csv_path)
    print("wrote:", man_path)


if __name__ == "__main__":
    main()
