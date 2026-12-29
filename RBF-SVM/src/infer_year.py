# -*- coding: utf-8 -*-
"""
用训练好的 RBF-SVM 对 2017 年全量近 0° 数据逐日推理。

清洗规则（课程 PPT）：
  quality == 2, binning == 1, representative_pa_deg 有效,
  26 个能道 (10-200 eV) 有效比例 >= 80%
`flux` 为线性通量：正值取 |log10|，非正/缺测记 NaN。
输出：outputs/predictions/classified_rows.npz, daily_summary.csv, year_summary.json
"""
import json
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
DATA_H5 = PROJ / "data" / "SWEA_2017_PA0_below1000km.h5"
DATA_NPZ = PROJ / "data" / "swea26_seed42.npz"
if not DATA_NPZ.exists():
    DATA_NPZ = Path(r"D:\课程与比赛材料\课程\人工智能导论\大作业\dataset\swea26_seed42.npz")
OUT = PROJ / "outputs"
(OUT / "predictions").mkdir(parents=True, exist_ok=True)

CHUNK = 50_000
KEEP_FIELDS = [
    "time_unix",
    "altitude_km",
    "sza_deg",
    "representative_pa_deg",
    "solar_longitude_deg",
    "latitude_deg",
    "longitude_deg",
    "local_solar_time_h",
    "background_b_nT",
    "quality",
    "prediction",  # 库内旧模型输出，仅作对照
]


def main():
    model = joblib.load(OUT / "models" / "rbf_svm_best.joblib")
    target = np.load(DATA_NPZ)["energy_eV"]

    cols = None
    keep = {k: [] for k in KEEP_FIELDS}
    keep["date"] = []
    keep["label"] = []
    keep["decision_function"] = []
    daily = []
    old_minus1 = 0

    with h5py.File(DATA_H5, "r") as f:
        dates = [d.decode() for d in f["dates"][:]]
        for di, day in enumerate(dates):
            g = f["days"][day]
            energy = g["energy_eV"][:]
            if cols is None:
                cols = np.abs(energy[:, None] - target).argmin(0)
                assert np.allclose(energy[cols], target, rtol=2e-5), "energy axis mismatch"
            n_total = g["time_unix"].shape[0]
            old_minus1 += int((g["prediction"][:] == -1).sum())
            flux = g["flux"][:, cols]
            X = np.abs(np.log10(np.where(flux > 0, flux, np.nan)))
            valid_frac = np.isfinite(X).mean(1)
            mask = (
                (valid_frac >= 0.8)
                & (g["quality"][:] == 2)
                & (g["binning"][:] == 1)
                & np.isfinite(g["representative_pa_deg"][:])
            )
            idx = np.where(mask)[0]
            if len(idx):
                Xv = X[idx]
                pred = np.empty(len(idx), dtype=np.int8)
                dec = np.empty(len(idx), dtype=np.float32)
                for s in range(0, len(idx), CHUNK):
                    sl = slice(s, min(s + CHUNK, len(idx)))
                    pred[sl] = model.predict(Xv[sl])
                    dec[sl] = model.decision_function(Xv[sl])
                for k in KEEP_FIELDS:
                    keep[k].append(g[k][:][idx])
                keep["date"].append(np.full(len(idx), int(day), dtype=np.int32))
                keep["label"].append(pred)
                keep["decision_function"].append(dec)
            daily.append(
                {
                    "date": int(day),
                    "n_total": int(n_total),
                    "n_classified": int(len(idx)),
                    "n_photoelectron": int((pred == 1).sum()) if len(idx) else 0,
                    "occurrence_rate": float((pred == 1).mean()) if len(idx) else np.nan,
                }
            )
            if (di + 1) % 30 == 0 or di == len(dates) - 1:
                print(f"[{di + 1}/{len(dates)}] {day} n={len(idx)}", flush=True)

    arrays = {}
    for k in KEEP_FIELDS:
        arrays[k] = np.concatenate(keep[k])
    arrays["date"] = np.concatenate(keep["date"])
    arrays["label"] = np.concatenate(keep["label"])
    arrays["decision_function"] = np.concatenate(keep["decision_function"])
    np.savez_compressed(OUT / "predictions" / "classified_rows.npz", **arrays)

    daily_df = pd.DataFrame(daily)
    daily_df.to_csv(OUT / "predictions" / "daily_summary.csv", index=False, encoding="utf-8-sig")

    n_cls = len(arrays["label"])
    n_pos = int((arrays["label"] == 1).sum())
    old_pos_agree = float((arrays["prediction"] == arrays["label"]).mean())
    summary = {
        "n_days": len(dates),
        "n_total": int(daily_df["n_total"].sum()),
        "n_classified": int(n_cls),
        "classification_fraction": float(n_cls / daily_df["n_total"].sum()),
        "n_photoelectron": n_pos,
        "n_nonphotoelectron": int(n_cls - n_pos),
        "photoelectron_rate": float(n_pos / n_cls),
        "old_model_prediction_minus1": int(old_minus1),
        "agreement_with_old_model_on_classified": old_pos_agree,
        "filters": "quality==2 & binning==1 & PA valid & valid_frac(26ch)>=0.8",
    }
    (OUT / "predictions" / "year_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
