"""Row-aligned metrics for the mar_GEO W-region geostrophic baseline.

Uses exactly the same definitions as baseline_rerun_W/common/common_metrics.py:
1,440 rows (90 segments x 16 days), MAE_u/v/vec, RMSE_u/v/vec, pooled R2,
and direction error for |U_true| >= 0.02 m/s.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

TEST_CSV_DEFAULT = os.path.join(os.path.dirname(__file__), "data", "processed_data_mean_test.csv")
SPEED_THRESHOLD = 0.02


def load_test(path: str = TEST_CSV_DEFAULT) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    return df


def compute_metrics(y_true_u: np.ndarray, y_true_v: np.ndarray,
                    y_pred_u: np.ndarray, y_pred_v: np.ndarray) -> Dict[str, float]:
    tu = np.asarray(y_true_u, dtype=np.float64)
    tv = np.asarray(y_true_v, dtype=np.float64)
    pu = np.asarray(y_pred_u, dtype=np.float64)
    pv = np.asarray(y_pred_v, dtype=np.float64)
    ok = np.isfinite(tu) & np.isfinite(tv) & np.isfinite(pu) & np.isfinite(pv)
    n = int(ok.sum())
    if n == 0:
        raise ValueError("No valid rows for metrics")
    tu, tv, pu, pv = tu[ok], tv[ok], pu[ok], pv[ok]
    du = pu - tu
    dv = pv - tv
    vec_err = np.sqrt(du ** 2 + dv ** 2)

    def r2(t, p):
        ss_res = np.sum((p - t) ** 2)
        ss_tot = np.sum((t - t.mean()) ** 2)
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    # vector R2: pooled variance of the 2-D velocity vector
    ss_res_vec = np.sum(du ** 2 + dv ** 2)
    ss_tot_vec = np.sum((tu - tu.mean()) ** 2 + (tv - tv.mean()) ** 2)
    r2_vec = float(1.0 - ss_res_vec / ss_tot_vec) if ss_tot_vec > 0 else float("nan")

    # direction error: mean angular difference (deg) for |U_true| >= 0.02 m/s
    speed_t = np.sqrt(tu ** 2 + tv ** 2)
    speed_p = np.sqrt(pu ** 2 + pv ** 2)
    sel = speed_t >= SPEED_THRESHOLD
    if sel.sum() > 0:
        dot = pu[sel] * tu[sel] + pv[sel] * tv[sel]
        cross = pu[sel] * tv[sel] - pv[sel] * tu[sel]
        denom = speed_p[sel] * speed_t[sel]
        cosang = np.clip(dot / np.where(denom > 0, denom, np.nan), -1.0, 1.0)
        ang = np.degrees(np.arccos(cosang))
        ang = np.where(np.isfinite(ang), ang, 180.0)
        dir_err = float(np.mean(ang))
    else:
        dir_err = float("nan")

    return {
        "MAE_u": float(np.mean(np.abs(du))),
        "MAE_v": float(np.mean(np.abs(dv))),
        "MAE_vec": float(np.mean(vec_err)),
        "RMSE_u": float(np.sqrt(np.mean(du ** 2))),
        "RMSE_v": float(np.sqrt(np.mean(dv ** 2))),
        "RMSE_vec": float(np.sqrt(np.mean(vec_err ** 2))),
        "R2_u": r2(tu, pu),
        "R2_v": r2(tv, pv),
        "R2_vec": r2_vec,
        "dir_err_deg": dir_err,
        "dir_err_speed_threshold": SPEED_THRESHOLD,
        "n_rows": n,
        "n_rows_total": int(len(tu) + (~ok).sum()),
    }


def metrics_from_arrays(true_u, true_v, pred_u, pred_v) -> Dict[str, float]:
    return compute_metrics(true_u, true_v, pred_u, pred_v)


def align_by_position(pred_df: pd.DataFrame, test_df: pd.DataFrame,
                      pred_u_col: str = "pred_uo", pred_v_col: str = "pred_vo",
                      true_u_col: Optional[str] = "true_uo", true_v_col: Optional[str] = "true_vo",
                      check_date: bool = True) -> pd.DataFrame:
    if len(pred_df) != len(test_df):
        raise ValueError(f"row count mismatch: pred {len(pred_df)} vs test {len(test_df)}")
    out = test_df.copy().reset_index(drop=True)
    p = pred_df.reset_index(drop=True)
    if check_date and "date" in p.columns:
        pd_dates = p["date"].astype(str).str.slice(0, 10).values
        if not np.array_equal(pd_dates, out["date"].values):
            raise ValueError("date order mismatch between predictions and test CSV")
    if true_u_col and true_u_col in p.columns:
        if not np.allclose(p[true_u_col].values, out["uo"].values, atol=1e-6):
            raise ValueError("true uo mismatch between predictions and test CSV")
    out["pred_uo"] = p[pred_u_col].values
    out["pred_vo"] = p[pred_v_col].values
    return out


def align_by_keys(pred_df: pd.DataFrame, test_df: pd.DataFrame,
                  key_cols=("date", "segment_id"),
                  pred_u_col: str = "pred_uo", pred_v_col: str = "pred_vo") -> pd.DataFrame:
    p = pred_df.copy()
    t = test_df.copy()
    p["date"] = p["date"].astype(str).str.slice(0, 10)
    t["date"] = t["date"].astype(str).str.slice(0, 10)
    for c in key_cols:
        if c not in p.columns:
            raise KeyError(f"prediction missing key column {c}")
    merged = t.merge(p[list(key_cols) + [pred_u_col, pred_v_col]], on=list(key_cols), how="left",
                     validate="one_to_one")
    if merged[[pred_u_col, pred_v_col]].isna().any().any():
        raise ValueError("missing predictions after merge")
    if len(merged) != len(t):
        raise ValueError("merge changed row count")
    return merged


def summarize(aligned: pd.DataFrame) -> Dict[str, float]:
    return compute_metrics(aligned["uo"].values, aligned["vo"].values,
                           aligned["pred_uo"].values, aligned["pred_vo"].values)


def save_result(out_dir: str, aligned: pd.DataFrame, metrics: Dict[str, float],
                method: str, extra: Optional[dict] = None):
    os.makedirs(out_dir, exist_ok=True)
    aligned.to_csv(os.path.join(out_dir, "predictions_aligned.csv"), index=False)
    payload = {"method": method, **metrics}
    if extra:
        payload.update(extra)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    rows = [{"method": method, **metrics}]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", required=True, help="CSV with uo,vo,pred_uo,pred_vo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="")
    args = ap.parse_args()
    df = pd.read_csv(args.aligned)
    m = summarize(df)
    os.makedirs(args.out, exist_ok=True)
    payload = {"method": args.method, **m}
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
