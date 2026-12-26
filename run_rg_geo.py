"""Run the W-region RG-GEO (reduced-gravity geostrophic) baseline.

Primary method: 1.5-layer reduced-gravity geostrophy driven only by the
thermocline-depth field z0 from the W test CSV.  A scalar reduced gravity g'
is estimated from TRAINING-period raw T/S only (no test T/S, no test u/v).

Outputs under output/RG-GEO/:
    predictions_aligned.csv, metrics.json, metrics.csv, per_day_metrics.csv,
    gprime_estimate.json, train_sanity_check.json
Under output/:
    rg_geo_results_summary.csv, table2_with_RG-GEO.csv/.md,
    row_alignment_check_RG-GEO.json, run_config_RG-GEO.json,
    fields/rg_geo_fields_test.npz
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import config
from rg_geo import estimate_gprime, rg_predict_rows, rg_fields_for_date
from metrics import summarize, save_result

METHOD_LABEL = "RG-GEO (reduced-gravity geostrophy from thermocline depth z0; g' from training T/S)"


def load_split(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df


def split_dates(df):
    return sorted(df["date"].astype(str).unique())


def w_grid():
    ds = xr.open_dataset(config.RAW_NC)
    sub = ds.sel(latitude=slice(config.LAT_MIN, config.LAT_MAX),
                 longitude=slice(config.LON_MIN, config.LON_MAX))
    lat = sub["latitude"].values.astype(float)
    lon = sub["longitude"].values.astype(float)
    ds.close()
    return lat, lon


def per_day_from_aligned(aligned):
    def one(g):
        du = g["pred_uo"] - g["uo"]
        dv = g["pred_vo"] - g["vo"]
        return pd.Series({
            "mae_uo": np.abs(du).mean(), "mae_vo": np.abs(dv).mean(),
            "rmse_u": np.sqrt((du ** 2).mean()), "rmse_v": np.sqrt((dv ** 2).mean()),
            "rmse_vec": np.sqrt((du ** 2 + dv ** 2).mean()),
        })
    return aligned.groupby("date").apply(one, include_groups=False).reset_index()


def sanity_check(train_df, lat_grid, lon_grid, gprime, out_json):
    dates = sorted(train_df["date"].unique())
    idx = np.unique(np.linspace(0, len(dates) - 1, 12).round().astype(int))
    selected = [dates[i] for i in idx]
    rows = train_df[train_df["date"].isin(selected)].copy()
    pu, pv = rg_predict_rows(rows, lat_grid, lon_grid, gprime)
    rows["pred_uo"] = pu
    rows["pred_vo"] = pv
    m = summarize(rows)
    out = {
        "purpose": "training-only sign/magnitude sanity check; NOT used for tuning or selection",
        "dates": selected,
        "n_rows": int(len(rows)),
        "corr_u": float(np.corrcoef(pu, rows["uo"].values)[0, 1]),
        "corr_v": float(np.corrcoef(pv, rows["vo"].values)[0, 1]),
        "metrics": m,
        "g_prime": gprime,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[sanity] dates={len(selected)} rows={len(rows)} corr_u={out['corr_u']:.3f} "
          f"corr_v={out['corr_v']:.3f} MAE_u={m['MAE_u']:.4f} MAE_v={m['MAE_v']:.4f}")
    return out


def build_compare_table(out_dir, rg_metrics, geo_summary_path):
    base = Path(r"E:\Python_where\Python\PythonProject\baseline_rerun_W\results_summary.csv")
    rows = []
    input_map = {
        "Marble": "coordinate/time",
        "ViT": "coordinate/time",
        "UNet": "coordinate/time",
        "FNO": "coordinate/time",
        "4DVarNet": "observations at evaluated cells (hard data consistency)",
        "THC (sparse EOF+AR1)": "training-period 4-variable history + AR(1)",
    }
    if base.exists():
        for _, r in pd.read_csv(base).iterrows():
            rows.append({"method": r["method"], "MAE_u": r["MAE_u"], "MAE_v": r["MAE_v"],
                         "MAE_vec": r["MAE_vec"], "RMSE_u": r.get("RMSE_u"), "RMSE_v": r.get("RMSE_v"),
                         "R2_u": r.get("R2_u"), "R2_v": r.get("R2_v"), "R2_vec": r.get("R2_vec"),
                         "input": input_map.get(r["method"], "see baseline_rerun_W"),
                         "source": "baseline_rerun_W"})
    rows.append({"method": "RG-GEO (primary physical)", "MAE_u": rg_metrics["MAE_u"], "MAE_v": rg_metrics["MAE_v"],
                 "MAE_vec": rg_metrics["MAE_vec"], "RMSE_u": rg_metrics["RMSE_u"], "RMSE_v": rg_metrics["RMSE_v"],
                 "R2_u": rg_metrics["R2_u"], "R2_v": rg_metrics["R2_v"], "R2_vec": rg_metrics["R2_vec"],
                 "input": "W test z0 field + training-only T/S for g' (no test T/S, no test u/v)",
                 "source": "mar_GEO/RG-GEO"})
    if geo_summary_path.exists():
        for _, r in pd.read_csv(geo_summary_path).iterrows():
            rows.append({"method": f"{r['method']} (supplementary)", "MAE_u": r["MAE_u"], "MAE_v": r["MAE_v"],
                         "MAE_vec": r["MAE_vec"], "RMSE_u": r.get("RMSE_u"), "RMSE_v": r.get("RMSE_v"),
                         "R2_u": r.get("R2_u"), "R2_v": r.get("R2_v"), "R2_vec": r.get("R2_vec"),
                         "input": "test raw T/S (+ train u/v for GEO-CLIM); supplementary only",
                         "source": "mar_GEO/GEO"})
    rows.append({"method": "TBL-Net (W, lead-provided reference, not rerun)",
                 "MAE_u": 0.12885, "MAE_v": 0.11234, "MAE_vec": np.nan,
                 "RMSE_u": np.nan, "RMSE_v": np.nan, "R2_u": np.nan, "R2_v": np.nan, "R2_vec": np.nan,
                 "input": "lead-provided", "source": "lead"})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "table2_with_RG-GEO.csv", index=False)
    md = ["# W-region comparison with RG-GEO as the primary physical baseline", "",
          "| Method | MAE_u | MAE_v | MAE_vec | Input regime | Source |", "|---|---:|---:|---:|---|---|"]
    for _, r in df.iterrows():
        def fmt(x):
            return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.5f}"
        md.append(f"| {r['method']} | {fmt(r['MAE_u'])} | {fmt(r['MAE_v'])} | {fmt(r['MAE_vec'])} | {r['input']} | {r['source']} |")
    md += ["",
           "`RG-GEO` is the primary pure-physics baseline from suggestion 2. It uses only the W test-time "
           "thermocline-depth field z0 and a reduced-gravity g' estimated from training-period raw T/S. "
           "The GEO-130/GEO-0/GEO-CLIM rows are retained as supplementary diagnostics; they require test-time raw T/S "
           "and are not the same input regime as the coordinate/time baselines."]
    with open(out_dir / "table2_with_RG-GEO.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # paper-ready table without the supplementary GEO rows
    prim = df[~df["method"].str.contains("supplementary")].copy()
    prim.to_csv(out_dir / "table2_RG-GEO_primary.csv", index=False)
    md2 = ["# Table 2 (W test, 1,440 rows): RG-GEO as the physical baseline", "",
           "| Method | MAE_u | MAE_v | MAE_vec | Input regime | Source |", "|---|---:|---:|---:|---|---|"]
    for _, r in prim.iterrows():
        def fmt(x):
            return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.5f}"
        md2.append(f"| {r['method']} | {fmt(r['MAE_u'])} | {fmt(r['MAE_v'])} | {fmt(r['MAE_vec'])} | {r['input']} | {r['source']} |")
    md2 += ["", "RG-GEO uses only the W test-time thermocline-depth field z0 and a training-only g'; it does not use test T/S or test u/v. "
                "GEO-130/GEO-0/GEO-CLIM (which require test-time raw T/S) are kept only as supplementary diagnostics in "
                "`table2_with_RG-GEO.csv`."]
    with open(out_dir / "table2_RG-GEO_primary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md2))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(config.OUT_DIR))
    ap.add_argument("--skip-sanity", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    rg_dir = out_dir / "RG-GEO"
    rg_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fields").mkdir(exist_ok=True)

    t0 = time.time()
    train_df = load_split(config.TRAIN_CSV)
    test_df = load_split(config.TEST_CSV)
    train_dates = split_dates(train_df)
    test_dates = split_dates(test_df)
    lat_grid, lon_grid = w_grid()
    print(f"train rows={len(train_df)} dates={len(train_dates)} | test rows={len(test_df)} dates={len(test_dates)}")
    print(f"W grid: lat={lat_grid.size} lon={lon_grid.size}")

    # 1) g' from training-only T/S + training z0
    gprime, gdetails = estimate_gprime(train_df, train_dates)
    with open(rg_dir / "gprime_estimate.json", "w", encoding="utf-8") as f:
        json.dump(gdetails, f, indent=2)
    print(f"[g'] primary={gprime:.6f} m/s^2; alternative z0+-10m={gdetails['alternative_z0_pm10']} "
          f"surface-deep={gdetails['alternative_surface_to_deepest']}")

    # 2) test predictions
    pu, pv = rg_predict_rows(test_df, lat_grid, lon_grid, gprime)
    aligned = test_df.copy()
    aligned["pred_uo"] = pu
    aligned["pred_vo"] = pv
    m = summarize(aligned)
    extra = {
        "variant": "RG-GEO",
        "g_prime": gprime,
        "g_prime_definition": gdetails["primary_definition"],
        "reference_model": "1.5-layer reduced gravity, lower layer at rest; upper-layer geostrophic velocity evaluated at the thermocline depth row",
        "input": "W test-time z0 field only (date, segment lat/lon, depth); training-period raw T/S for g' only",
        "uses_test_uo_vo": False,
        "uses_test_ts": False,
        "gridding_z0": "linear griddata from the 90 segments to the raw 28x70 W grid, nearest fill outside the convex hull",
    }
    payload = save_result(str(rg_dir), aligned, m, METHOD_LABEL, extra)
    per_day_from_aligned(aligned).to_csv(rg_dir / "per_day_metrics.csv", index=False)
    print("[RG-GEO]", json.dumps({k: payload[k] for k in ["MAE_u", "MAE_v", "MAE_vec", "RMSE_u", "RMSE_v",
                                                          "R2_u", "R2_v", "R2_vec", "n_rows"]}))

    # 3) g' sensitivity (linear scaling; no test tuning of the primary g')
    sens_rows = []
    alternatives = [("primary_layer_mean", gprime)]
    if gdetails.get("alternative_z0_pm10"):
        alternatives.append(("z0_pm10", gdetails["alternative_z0_pm10"]))
    if gdetails.get("alternative_surface_to_deepest"):
        alternatives.append(("surface_to_deepest", gdetails["alternative_surface_to_deepest"]))
    for name, gp in alternatives:
        alt = aligned.copy()
        ratio = gp / gprime
        alt["pred_uo"] = aligned["pred_uo"] * ratio
        alt["pred_vo"] = aligned["pred_vo"] * ratio
        mm = summarize(alt)
        sens_rows.append({"gprime_name": name, "g_prime": float(gp),
                          "MAE_u": mm["MAE_u"], "MAE_v": mm["MAE_v"], "MAE_vec": mm["MAE_vec"],
                          "RMSE_u": mm["RMSE_u"], "RMSE_v": mm["RMSE_v"],
                          "R2_u": mm["R2_u"], "R2_v": mm["R2_v"], "R2_vec": mm["R2_vec"]})
    pd.DataFrame(sens_rows).to_csv(rg_dir / "gprime_sensitivity.csv", index=False)

    # 4) training-only sign/magnitude sanity check
    sanity = None
    if not args.skip_sanity:
        sanity = sanity_check(train_df, lat_grid, lon_grid, gprime, rg_dir / "train_sanity_check.json")

    # 5) save test fields (z0, u, v) for reproducibility
    fields = []
    dates_saved = []
    for d, g in test_df.groupby("date", sort=True):
        z0 = g["depth"].values.astype(float)
        seg_lat = g["latitude"].values.astype(float)
        seg_lon = g["longitude"].values.astype(float)
        zg, u, v = rg_fields_for_date(z0, seg_lat, seg_lon, lat_grid, lon_grid, gprime)
        fields.append((zg, u, v))
        dates_saved.append(d)
    np.savez_compressed(out_dir / "fields" / "rg_geo_fields_test.npz",
                        dates=np.array(dates_saved), lat=lat_grid, lon=lon_grid,
                        z0=np.stack([f[0] for f in fields]),
                        u=np.stack([f[1] for f in fields]),
                        v=np.stack([f[2] for f in fields]))

    # 6) alignment check
    al = pd.read_csv(rg_dir / "predictions_aligned.csv")
    al["date"] = al["date"].astype(str).str.slice(0, 10)
    test_key = set(zip(test_df["date"].astype(str), test_df["segment_id"].astype(int)))
    al_key = set(zip(al["date"], al["segment_id"].astype(int)))
    align_info = {
        "n_rows": int(len(al)),
        "n_unique_date_segment": int(al[["date", "segment_id"]].drop_duplicates().shape[0]),
        "n_days": int(al["date"].nunique()),
        "n_segments": int(al["segment_id"].nunique()),
        "all_pred_finite": bool(np.isfinite(al[["pred_uo", "pred_vo"]].values).all()),
        "keys_match_test_csv": bool(al_key == test_key),
        "test_rows": int(len(test_df)),
    }
    with open(out_dir / "row_alignment_check_RG-GEO.json", "w", encoding="utf-8") as f:
        json.dump(align_info, f, indent=2)
    print("[alignment]", align_info)

    # 7) summary/comparison and run config
    pd.DataFrame([{"method": "RG-GEO", **{k: m[k] for k in ["MAE_u", "MAE_v", "MAE_vec", "RMSE_u", "RMSE_v",
                                                             "R2_u", "R2_v", "R2_vec", "n_rows"]},
                  "g_prime": gprime, "source": "mar_GEO/RG-GEO"}]).to_csv(
        out_dir / "rg_geo_results_summary.csv", index=False)
    build_compare_table(out_dir, m, out_dir / "geo_results_summary.csv")
    run_cfg = {
        "method": "RG-GEO: 1.5-layer reduced-gravity geostrophic velocity from thermocline depth z0",
        "command": " ".join([sys.executable, os.path.basename(__file__)] + sys.argv[1:]),
        "raw_nc_for_gprime_only": str(config.RAW_NC),
        "train_csv": str(config.TRAIN_CSV),
        "test_csv": str(config.TEST_CSV),
        "n_test_rows": int(len(test_df)),
        "test_dates": test_dates,
        "g_prime": gprime,
        "g_prime_estimate": gdetails,
        "formula": "u = -(g'/f) * d(z0)/dy ; v = +(g'/f) * d(z0)/dx ; h=z0 positive downward",
        "input_protocol": "Test-time input is the per-segment thermocline depth z0 (date, segment latitude/longitude, depth) from the W test CSV. "
                          "The 90 z0 values per day are interpolated to the raw 28x70 W grid, differentiated, and the resulting velocity is "
                          "interpolated back to the 90 segments. Training-period raw T/S is used ONLY to estimate the scalar g'. "
                          "No test T/S, no test u/v, no test-time calibration.",
        "assumptions": [
            "1.5-layer reduced-gravity model; lower layer at rest",
            "upper-layer velocity uniform with depth and equal to the velocity at the thermocline",
            "single scalar g' from the training-period layer-mean density contrast",
            "z0 field (90 segments/day) linearly interpolated to the 28x70 grid; nearest fill outside the convex hull",
            "barotropic component not represented",
        ],
        "gprime_sensitivity": sens_rows,
        "sanity_check": sanity,
        "row_alignment_check": align_info,
        "elapsed_sec": time.time() - t0,
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "xarray": __import__("xarray").__version__,
            "scipy": __import__("scipy").__version__,
            "gsw": __import__("gsw").__version__,
        },
    }
    with open(out_dir / "run_config_RG-GEO.json", "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, indent=2, ensure_ascii=False)
    print("Done. outputs:", rg_dir)


if __name__ == "__main__":
    main()
