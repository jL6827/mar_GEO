"""Run the W-region geostrophic / thermal-wind baseline (GEO-130, GEO-0, GEO-CLIM).

Outputs (under mar_GEO/output):
    GEO-130/predictions_aligned.csv, metrics.json, metrics.csv, per_day_metrics.csv
    GEO-0/...
    GEO-CLIM/...
    fields/geo_fields_<variant>_test.npz
    geo_results_summary.csv
    table2_with_geo.csv / .md
    train_sanity_check.json
    run_config.json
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

import config
from geostrophy import (
    load_raw_subset,
    raw_grid,
    density_from_ts,
    thermal_wind_shear,
    integrate_velocity,
    interpolate_fields_to_rows,
    fill_nan_nearest,
    deepest_valid_index,
)
from metrics import summarize, save_result

METHOD_LABELS = {
    "GEO-130": "GEO-130 (thermal wind, zero velocity at deepest available level)",
    "GEO-0": "GEO-0 (thermal wind, zero velocity at surface)",
    "GEO-CLIM": "GEO-CLIM (GEO-130 + training-mean reference velocity; hybrid)",
}


def load_split(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df


def test_dates(df):
    return sorted(df["date"].astype(str).unique())


def base_fields(dates):
    """Load T/S for dates, return density, shear, grid, raw dates."""
    ds = load_raw_subset(dates, variables=("thetao", "so"))
    depth, lat, lon, raw_dates = raw_grid(ds)
    thetao = ds["thetao"].values.astype(np.float64)
    so = ds["so"].values.astype(np.float64)
    rho = density_from_ts(thetao, so, depth, lat, lon)
    du_dd, dv_dd = thermal_wind_shear(rho, depth, lat, lon)
    return rho, du_dd, dv_dd, depth, lat, lon, raw_dates


def load_train_reference(train_dates):
    """Training-period mean raw u/v at every depth level (train days only)."""
    ds = load_raw_subset(train_dates, variables=("uo", "vo"))
    depth, lat, lon, raw_dates = raw_grid(ds)
    u = ds["uo"].values.astype(np.float64)
    v = ds["vo"].values.astype(np.float64)
    cnt_u = np.isfinite(u).sum(axis=0)
    cnt_v = np.isfinite(v).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        u_mean = np.nansum(u, axis=0) / np.where(cnt_u > 0, cnt_u, np.nan)
        v_mean = np.nansum(v, axis=0) / np.where(cnt_v > 0, cnt_v, np.nan)
    # fill land NaNs at each depth from the nearest wet cell; only used at local
    # reference levels of wet columns.
    u_mean = fill_nan_nearest(u_mean)
    v_mean = fill_nan_nearest(v_mean)
    return u_mean, v_mean, (depth, lat, lon, raw_dates)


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


def save_variant(out_dir, variant, aligned, extra):
    m = summarize(aligned)
    payload = save_result(str(out_dir / variant), aligned, m, METHOD_LABELS[variant], extra)
    per_day_from_aligned(aligned).to_csv(out_dir / variant / "per_day_metrics.csv", index=False)
    print(f"[{variant}] " + json.dumps({k: payload[k] for k in
          ["MAE_u", "MAE_v", "MAE_vec", "RMSE_u", "RMSE_v", "R2_u", "R2_v", "R2_vec", "n_rows"]}))
    return payload


def sanity_check_geo130(train_df, out_dir):
    """Evaluate GEO-130 against raw u/v on a subset of TRAINING days only.

    This is strictly a sign/magnitude sanity check. It is never used to choose
    or tune the reference level or any parameter.
    """
    dates = sorted(train_df["date"].unique())
    # 12 evenly spaced training days, avoiding any test dates
    idx = np.unique(np.linspace(0, len(dates) - 1, 12).round().astype(int))
    selected = [dates[i] for i in idx]
    rows = train_df[train_df["date"].isin(selected)].copy()
    rho, du_dd, dv_dd, depth, lat, lon, raw_dates = base_fields(selected)
    u, v = integrate_velocity(rho, du_dd, dv_dd, depth, reference="deep")
    pu, pv = interpolate_fields_to_rows(u, v, raw_dates, depth, lat, lon, rows)
    fin = np.isfinite(pu) & np.isfinite(pv)
    tu = rows["uo"].values[fin]
    tv = rows["vo"].values[fin]
    pu = pu[fin]
    pv = pv[fin]
    m = summarize(pd.DataFrame({
        "date": rows["date"].values[fin], "segment_id": rows["segment_id"].values[fin],
        "uo": tu, "vo": tv, "pred_uo": pu, "pred_vo": pv,
    }))
    corr_u = float(np.corrcoef(tu, pu)[0, 1])
    corr_v = float(np.corrcoef(tv, pv)[0, 1])
    out = {
        "purpose": "training-only sign/magnitude sanity check; NOT used for tuning or selection",
        "dates": selected,
        "n_rows": int(fin.sum()),
        "n_rows_total": int(len(rows)),
        "corr_u": corr_u,
        "corr_v": corr_v,
        "metrics": m,
    }
    with open(out_dir / "train_sanity_check.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[sanity] train dates={len(selected)} rows={int(fin.sum())} corr_u={corr_u:.3f} corr_v={corr_v:.3f} "
          f"MAE_u={m['MAE_u']:.4f} MAE_v={m['MAE_v']:.4f}")
    return out


def build_compare_table(out_dir, geo_rows):
    """Append GEO variants to the existing W baseline summary (read-only)."""
    base = Path(r"E:\Python_where\Python\PythonProject\baseline_rerun_W\results_summary.csv")
    rows = []
    if base.exists():
        old = pd.read_csv(base)
        for _, r in old.iterrows():
            rows.append({"method": r["method"], "MAE_u": r["MAE_u"], "MAE_v": r["MAE_v"],
                         "MAE_vec": r["MAE_vec"], "RMSE_u": r.get("RMSE_u"), "RMSE_v": r.get("RMSE_v"),
                         "R2_u": r.get("R2_u"), "R2_v": r.get("R2_v"), "R2_vec": r.get("R2_vec"),
                         "source": "baseline_rerun_W"})
    for name, m in geo_rows.items():
        rows.append({"method": name, "MAE_u": m["MAE_u"], "MAE_v": m["MAE_v"], "MAE_vec": m["MAE_vec"],
                     "RMSE_u": m["RMSE_u"], "RMSE_v": m["RMSE_v"], "R2_u": m["R2_u"],
                     "R2_v": m["R2_v"], "R2_vec": m["R2_vec"], "source": "mar_GEO (this project)"})
    rows.append({"method": "TBL-Net (W, lead-provided reference, not rerun)",
                 "MAE_u": 0.12885, "MAE_v": 0.11234, "MAE_vec": np.nan,
                 "RMSE_u": np.nan, "RMSE_v": np.nan, "R2_u": np.nan, "R2_v": np.nan, "R2_vec": np.nan,
                 "source": "lead-provided"})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "table2_with_geo.csv", index=False)
    md = ["# W-region comparison including the geostrophic physical baseline", "",
          "| Method | MAE_u | MAE_v | MAE_vec | Source |", "|---|---:|---:|---:|---|"]
    for _, r in df.iterrows():
        def fmt(x):
            return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.5f}"
        md.append(f"| {r['method']} | {fmt(r['MAE_u'])} | {fmt(r['MAE_v'])} | {fmt(r['MAE_vec'])} | {r['source']} |")
    md += ["", "The six `baseline_rerun_W` rows and the TBL-Net reference are read-only comparisons; "
               "only the GEO rows are produced by this project. See `README.md` for the input-regime caveat: "
               "GEO uses test-time raw T/S, while Marble/ViT/UNet/FNO use coordinates/time only."]
    with open(out_dir / "table2_with_geo.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sanity", action="store_true")
    ap.add_argument("--out-dir", default=str(config.OUT_DIR))
    ap.add_argument("--primary-only", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for v in config.VARIANTS:
        (out_dir / v).mkdir(exist_ok=True)
    (out_dir / "fields").mkdir(exist_ok=True)

    t0 = time.time()
    train_df = load_split(config.TRAIN_CSV)
    test_df = load_split(config.TEST_CSV)
    tr_dates = test_dates(train_df)
    te_dates = test_dates(test_df)
    print(f"train rows={len(train_df)} dates={len(tr_dates)} | test rows={len(test_df)} dates={len(te_dates)}")

    # --- test-time base fields: use ONLY raw thetao/so ---
    rho, du_dd, dv_dd, depth, lat, lon, raw_dates = base_fields(te_dates)
    print(f"test base fields: shape={rho.shape}, valid={np.isfinite(rho).mean():.4f}")
    valid = np.isfinite(rho)
    nz = rho.shape[1]
    deepest = deepest_valid_index(valid)
    # nearest-grid-cell coverage at the 1,440 test rows (mask/depth only, no u/v)
    ilat = np.abs(lat[:, None] - test_df["latitude"].values[None, :]).argmin(axis=0)
    ilon = np.abs(lon[:, None] - test_df["longitude"].values[None, :]).argmin(axis=0)
    te_date_idx = {pd.Timestamp(d).strftime("%Y-%m-%d"): i for i, d in enumerate(pd.to_datetime(raw_dates))}
    tidx = test_df["date"].map(te_date_idx).values
    v_at_rows = valid[tidx, :, ilat, ilon]
    deepest_at_rows = np.full(len(test_df), -1, dtype=int)
    for r in range(len(test_df)):
        levels = np.where(v_at_rows[r])[0]
        if levels.size:
            deepest_at_rows[r] = levels.max()
    row_depth_below_bottom = int(np.sum(
        test_df["depth"].values > depth[np.maximum(deepest_at_rows, 0)]))
    ref_coverage = {
        "n_test_days": int(rho.shape[0]),
        "frac_grid_cells_with_deepest_level_valid": float(valid[:, -1].mean()),
        "frac_grid_cells_using_local_bottom_reference": float((deepest < (nz - 1)).mean()),
        "frac_target_rows_nearest_cell_missing_deepest_level": float(np.mean(~v_at_rows[:, -1])),
        "frac_target_rows_nearest_cell_uses_local_bottom": float(np.mean(deepest_at_rows < (nz - 1))),
        "n_target_rows_target_depth_below_nearest_bottom": row_depth_below_bottom,
        "deepest_level_m": float(depth[-1]),
        "note": "GEO-130 uses 130.666 m where wet, otherwise the local deepest wet level; the target rows are interpolated from the grid after nearest filling of land NaNs.",
    }

    variants = ["GEO-130"] if args.primary_only else list(config.VARIANTS)
    geo_rows = {}

    if "GEO-130" in variants:
        u130, v130 = integrate_velocity(rho, du_dd, dv_dd, depth, reference="deep")
        pu, pv = interpolate_fields_to_rows(u130, v130, raw_dates, depth, lat, lon, test_df)
        aligned = test_df.copy()
        aligned["pred_uo"] = pu
        aligned["pred_vo"] = pv
        np.savez_compressed(out_dir / "fields" / "geo_fields_GEO-130_test.npz",
                            dates=np.array([str(pd.Timestamp(d).date()) for d in raw_dates]),
                            depth=depth, lat=lat, lon=lon, u=u130, v=v130)
        extra = {
            "variant": "GEO-130",
            "reference": "deepest available level (130.666 m where wet, otherwise local bottom); reference velocity = 0",
            "input": "raw thetao/so on the test dates (no velocity input, no training)",
            "uses_test_uo_vo": False,
        }
        geo_rows["GEO-130"] = save_variant(out_dir, "GEO-130", aligned, extra)

    if not args.primary_only and "GEO-0" in variants:
        u0, v0 = integrate_velocity(rho, du_dd, dv_dd, depth, reference="surface")
        pu, pv = interpolate_fields_to_rows(u0, v0, raw_dates, depth, lat, lon, test_df)
        aligned = test_df.copy()
        aligned["pred_uo"] = pu
        aligned["pred_vo"] = pv
        np.savez_compressed(out_dir / "fields" / "geo_fields_GEO-0_test.npz",
                            dates=np.array([str(pd.Timestamp(d).date()) for d in raw_dates]),
                            depth=depth, lat=lat, lon=lon, u=u0, v=v0)
        extra = {
            "variant": "GEO-0",
            "reference": "shallowest available level (~0.494 m); reference velocity = 0",
            "input": "raw thetao/so on the test dates (no velocity input, no training)",
            "uses_test_uo_vo": False,
        }
        geo_rows["GEO-0"] = save_variant(out_dir, "GEO-0", aligned, extra)

    if not args.primary_only and "GEO-CLIM" in variants:
        u_mean, v_mean, (_, _, _, train_raw_dates) = load_train_reference(tr_dates)
        print(f"training reference mean computed over {len(tr_dates)} days")
        uclim, vclim = integrate_velocity(rho, du_dd, dv_dd, depth, reference="deep",
                                          u_ref_field=u_mean, v_ref_field=v_mean)
        pu, pv = interpolate_fields_to_rows(uclim, vclim, raw_dates, depth, lat, lon, test_df)
        aligned = test_df.copy()
        aligned["pred_uo"] = pu
        aligned["pred_vo"] = pv
        np.savez_compressed(out_dir / "fields" / "geo_fields_GEO-CLIM_test.npz",
                            dates=np.array([str(pd.Timestamp(d).date()) for d in raw_dates]),
                            depth=depth, lat=lat, lon=lon, u=uclim, v=vclim)
        extra = {
            "variant": "GEO-CLIM",
            "reference": "deepest available level + training-period mean raw u/v at that level (hybrid)",
            "input": "raw thetao/so on test dates + raw u/v on TRAINING days only for the reference velocity",
            "uses_test_uo_vo": False,
        }
        geo_rows["GEO-CLIM"] = save_variant(out_dir, "GEO-CLIM", aligned, extra)

    # --- train-only sanity check for the pure primary variant ---
    sanity = None
    if (not args.skip_sanity) and config.RUN_TRAIN_SANITY_CHECK and "GEO-130" in variants:
        sanity = sanity_check_geo130(train_df, out_dir)

    # --- row-alignment check for the primary variant ---
    primary_dir = out_dir / "GEO-130"
    align_info = {}
    if (primary_dir / "predictions_aligned.csv").exists():
        al = pd.read_csv(primary_dir / "predictions_aligned.csv")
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
        with open(out_dir / "row_alignment_check.json", "w", encoding="utf-8") as f:
            json.dump(align_info, f, indent=2)
        print("[alignment]", align_info)

    # --- summary and comparison ---
    rows = []
    for name, m in geo_rows.items():
        rows.append({"method": name, "MAE_u": m["MAE_u"], "MAE_v": m["MAE_v"], "MAE_vec": m["MAE_vec"],
                     "RMSE_u": m["RMSE_u"], "RMSE_v": m["RMSE_v"], "R2_u": m["R2_u"],
                     "R2_v": m["R2_v"], "R2_vec": m["R2_vec"], "direction_error_deg": m.get("dir_err_deg"),
                     "n_test_rows": m["n_rows"], "source": "mar_GEO"})
    pd.DataFrame(rows).to_csv(out_dir / "geo_results_summary.csv", index=False)
    build_compare_table(out_dir, geo_rows)

    run_cfg = {
        "method": "GEO/TW: geostrophic/thermal-wind reconstruction from raw T/S",
        "command": " ".join([sys.executable, os.path.basename(__file__)] + sys.argv[1:]),
        "raw_nc": str(config.RAW_NC),
        "train_csv": str(config.TRAIN_CSV),
        "test_csv": str(config.TEST_CSV),
        "w_box": {"lat": [config.LAT_MIN, config.LAT_MAX], "lon": [config.LON_MIN, config.LON_MAX]},
        "n_test_rows": int(len(test_df)),
        "test_dates": te_dates,
        "references": {
            "GEO-130": "zero velocity at the deepest available level (130.666 m where wet, local bottom otherwise)",
            "GEO-0": "zero velocity at the shallowest available level (~0.494 m)",
            "GEO-CLIM": "GEO-130 + training-period mean raw u/v at the local deepest level (hybrid; train u/v only)",
        },
        "primary_variant": "GEO-130",
        "physics": {
            "density": "TEOS-10 in-situ density from gsw; GLORYS thetao is potential temperature -> CT_from_pt; so is practical salinity -> SA_from_SP",
            "shear": "du/dd = -(g/(f*rho0))*drho/dy ; dv/dd = +(g/(f*rho0))*drho/dx ; depth positive downward",
            "integration": "trapezoidal from the reference level; no barotropic component unless a reference velocity is supplied",
            "horizontal_gradients": "central differences with one-sided fallback at NaN/land/boundary",
            "interpolation": "trilinear (depth,lat,lon) to the 1,440 W test rows; land/dry-cell NaNs filled by nearest value only for interpolation",
            "clim_reference": "GEO-CLIM training-mean raw u/v per depth level (training days only); land NaNs in that reference field filled by nearest for the reference only",
        },
        "input_regime": "Uses raw thetao/so at the test dates. This is a T/S-driven diagnostic, NOT the same input set as the coordinate-only Marble/ViT/UNet/FNO baselines.",
        "geo_ssh_note": "GEO-SSH was not run: the raw file has no zos/SSH; external altimetry would be required.",
        "uses_test_uo_vo": False,
        "sanity_check": sanity,
        "reference_coverage": ref_coverage,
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
    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, indent=2, ensure_ascii=False)
    print("Done. outputs:", out_dir)


if __name__ == "__main__":
    main()
