"""Reduced-gravity geostrophic velocity from the thermocline-depth field z0.

1.5-layer reduced-gravity geostrophy (h = thermocline depth, positive downward):

    u_g = -(g'/f) * dh/dy
    v_g = +(g'/f) * dh/dx
    g'  = g * (rho_lower - rho_upper) / rho0

For the W rerun, g' is a single scalar estimated from TRAINING-period raw T/S
only (training-mean density profiles and training-mean z0 per segment).  The
test-time input is only the per-segment z0 field from the W test CSV
(date, segment latitude/longitude, depth); test T/S and test u/v are not used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

import config
from geostrophy import (
    load_raw_subset,
    raw_grid,
    density_from_ts,
    _grad_lon,
    _grad_lat,
    fill_nan_nearest,
    horizontal_spacing,
)
from scipy.interpolate import griddata, RegularGridInterpolator


def _nearest_indices(grid_values, points):
    return np.abs(grid_values[:, None] - points[None, :]).argmin(axis=0)


def training_mean_density(train_dates):
    """Training-period time-mean in-situ density at each raw (depth, lat, lon)."""
    ds = load_raw_subset(train_dates, variables=("thetao", "so"))
    depth, lat, lon, raw_dates = raw_grid(ds)
    thetao = ds["thetao"].values.astype(np.float64)
    so = ds["so"].values.astype(np.float64)
    rho = density_from_ts(thetao, so, depth, lat, lon)
    cnt = np.isfinite(rho).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        meanrho = np.nansum(rho, axis=0) / np.where(cnt > 0, cnt, np.nan)
    return meanrho, depth, lat, lon, raw_dates


def estimate_gprime(train_df, train_dates, delta=10.0):
    """Estimate reduced gravity from training-only T/S and training z0.

    Primary definition (pre-registered):
      For each of the 90 segments, use the training-mean density profile at the
      nearest raw grid column and the training-mean z0 of that segment; average
      density above and below z0; g' = g*(rho_below - rho_above)/rho0.
      The primary scalar is the median over segments.

    Alternative definitions are also recorded for sensitivity only.
    """
    meanrho, depth, lat, lon, raw_dates = training_mean_density(train_dates)
    segs = (train_df[["segment_id", "latitude", "longitude"]]
            .drop_duplicates().sort_values("segment_id").reset_index(drop=True))
    z0mean = (train_df.groupby("segment_id")["depth"].mean()
              .reindex(segs["segment_id"]).values.astype(float))
    ilat = _nearest_indices(lat, segs["latitude"].values)
    ilon = _nearest_indices(lon, segs["longitude"].values)
    prof = meanrho[:, ilat, ilon]  # (depth, segment)

    gps = []
    gps_pm = []
    gps_sd = []
    for s in range(prof.shape[1]):
        rr = prof[:, s]
        m = np.isfinite(rr)
        if m.sum() < 2:
            continue
        z0 = z0mean[s]
        up = m & (depth < z0)
        lo = m & (depth > z0)
        if up.any() and lo.any():
            ru = np.nanmean(rr[up])
            rl = np.nanmean(rr[lo])
            gps.append(config.G * (rl - ru) / config.RHO0)
        # local jump z0 +/- delta (requires both depths inside the profile range)
        zp = z0 - delta
        zm = z0 + delta
        if zp >= depth[0] and zm <= depth[-1]:
            ru = np.interp(zp, depth[m], rr[m])
            rl = np.interp(zm, depth[m], rr[m])
            gps_pm.append(config.G * (rl - ru) / config.RHO0)
        # surface-to-deepest density jump
        if m[0] and m[-1]:
            gps_sd.append(config.G * (rr[-1] - rr[0]) / config.RHO0)

    gps = np.asarray(gps, dtype=float)
    gprime = float(np.nanmedian(gps))
    details = {
        "primary_definition": "median over 90 segments of g*(mean rho below z0 - mean rho above z0)/rho0; "
                              "training-mean raw T/S profile at nearest raw grid column and training-mean z0",
        "g_prime_primary": gprime,
        "n_segments": int(np.isfinite(gps).sum()),
        "per_segment_gprime_median": gprime,
        "per_segment_gprime_mean": float(np.nanmean(gps)),
        "per_segment_gprime_p10": float(np.nanpercentile(gps, 10)),
        "per_segment_gprime_p90": float(np.nanpercentile(gps, 90)),
        "alternative_z0_pm10": float(np.nanmedian(gps_pm)) if gps_pm else None,
        "alternative_surface_to_deepest": float(np.nanmedian(gps_sd)) if gps_sd else None,
        "training_dates": int(len(train_dates)),
        "train_start": str(pd.Timestamp(raw_dates.min()).date()),
        "train_end": str(pd.Timestamp(raw_dates.max()).date()),
        "delta_m_for_alternative": delta,
        "note": "Only training-period raw thetao/so and training-period z0 are used. "
                "No test T/S, no test u/v and no test-time g' calibration.",
    }
    return gprime, details


def grid_z0(z0, seg_lat, seg_lon, lat_grid, lon_grid):
    """Interpolate the 90 segment z0 values to the raw W grid (linear + nearest fill)."""
    Lon, Lat = np.meshgrid(lon_grid, lat_grid)
    zg = griddata((seg_lon, seg_lat), z0, (Lon, Lat), method="linear")
    if np.isnan(zg).any():
        zn = griddata((seg_lon, seg_lat), z0, (Lon, Lat), method="nearest")
        zg[np.isnan(zg)] = zn[np.isnan(zg)]
    return zg


def rg_velocity_field(z0_grid, lat_grid, lon_grid, gprime):
    """Return u, v on the grid from the reduced-gravity relation."""
    dx, dy = horizontal_spacing(lat_grid, lon_grid)
    dzdx = _grad_lon(z0_grid, dx)
    dzdy = _grad_lat(z0_grid, dy)
    f = 2.0 * config.OMEGA * np.sin(np.deg2rad(np.asarray(lat_grid, dtype=float)))
    f = np.where(np.abs(f) < 1e-12, np.nan, f)
    u = -(gprime / f[:, None]) * dzdy
    v = +(gprime / f[:, None]) * dzdx
    return u, v, dzdx, dzdy, z0_grid


def _velocity_to_segments(u, v, lat_grid, lon_grid, seg_lat, seg_lon):
    U = fill_nan_nearest(u)
    V = fill_nan_nearest(v)
    iu = RegularGridInterpolator((lat_grid, lon_grid), U, method="linear",
                                 bounds_error=False, fill_value=np.nan)
    iv = RegularGridInterpolator((lat_grid, lon_grid), V, method="linear",
                                 bounds_error=False, fill_value=np.nan)
    q = np.column_stack([seg_lat, seg_lon])
    pu = iu(q)
    pv = iv(q)
    if not np.isfinite(pu).all() or not np.isfinite(pv).all():
        raise RuntimeError("Non-finite RG-GEO interpolation")
    return pu, pv


def rg_predict_rows(rows, lat_grid, lon_grid, gprime):
    """Predict RG-GEO u/v for rows with date, latitude, longitude, depth (z0)."""
    rows = rows.reset_index(drop=True).copy()
    rows["date"] = pd.to_datetime(rows["date"]).dt.strftime("%Y-%m-%d")
    pred_u = np.full(len(rows), np.nan)
    pred_v = np.full(len(rows), np.nan)
    for d, g in rows.groupby("date", sort=False):
        z0 = g["depth"].values.astype(float)
        seg_lat = g["latitude"].values.astype(float)
        seg_lon = g["longitude"].values.astype(float)
        zg = grid_z0(z0, seg_lat, seg_lon, lat_grid, lon_grid)
        u, v, _, _, _ = rg_velocity_field(zg, lat_grid, lon_grid, gprime)
        pu, pv = _velocity_to_segments(u, v, lat_grid, lon_grid, seg_lat, seg_lon)
        pred_u[g.index.values] = pu
        pred_v[g.index.values] = pv
    return pred_u, pred_v


def rg_fields_for_date(z0, seg_lat, seg_lon, lat_grid, lon_grid, gprime):
    """Return gridded z0, u, v for one date (for saving/plotting)."""
    zg = grid_z0(z0, seg_lat, seg_lon, lat_grid, lon_grid)
    u, v, dzdx, dzdy, _ = rg_velocity_field(zg, lat_grid, lon_grid, gprime)
    return zg, u, v
