"""Geostrophic / thermal-wind velocity from raw GLORYS temperature and salinity.

Method (z-coordinate, Boussinesq):
    f * du/dd = -(g / rho0) * drho/dy
    f * dv/dd = +(g / rho0) * drho/dx
where d is depth (positive downward), f = 2*Omega*sin(latitude), and rho is
in-situ density computed with TEOS-10 (gsw) from practical salinity and
potential temperature.  The velocity is obtained by integrating the shear from
a reference level.

Two pure-physics reference choices are supported:
    "deep"    : zero velocity at the deepest available level (local bottom if
                the 130.666 m level is dry).  For the W box this is 130.666 m
                where available.
    "surface" : zero velocity at the shallowest available level (~0.494 m).
A hybrid reference can also be supplied (GEO-CLIM): the training-period mean
velocity at each level, used at the local deepest available level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
import gsw
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

import config


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_raw_subset(dates=None, variables=("thetao", "so")):
    """Open the raw GLORYS file, subset to the W box and requested dates."""
    ds = xr.open_dataset(config.RAW_NC)
    sub = ds.sel(latitude=slice(config.LAT_MIN, config.LAT_MAX),
                 longitude=slice(config.LON_MIN, config.LON_MAX))
    if dates is not None:
        sub = sub.sel(time=pd.to_datetime(list(dates)))
    sub = sub[list(variables)].load()
    ds.close()
    return sub


def raw_grid(ds):
    return (ds["depth"].values.astype(np.float64),
            ds["latitude"].values.astype(np.float64),
            ds["longitude"].values.astype(np.float64),
            ds["time"].values)


# ---------------------------------------------------------------------------
# TEOS-10 density
# ---------------------------------------------------------------------------
def density_from_ts(thetao, so, depth, lat, lon):
    """In-situ density (kg m-3) from GLORYS potential temperature and practical salinity.

    Parameters
    ----------
    thetao, so : ndarray (time, depth, lat, lon)
    depth, lat, lon : 1-D coordinate arrays
    """
    thetao = np.asarray(thetao, dtype=np.float64)
    so = np.asarray(so, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)

    p = gsw.p_from_z(-depth[:, None, None], lat[None, :, None])
    p = np.broadcast_to(p, (depth.size, lat.size, lon.size))
    lon3 = np.broadcast_to(lon[None, None, :], p.shape)
    lat3 = np.broadcast_to(lat[None, :, None], p.shape)

    nt = thetao.shape[0]
    rho = np.full(thetao.shape, np.nan, dtype=np.float64)
    for ti in range(nt):
        SA = gsw.SA_from_SP(so[ti], p, lon3, lat3)
        # GLORYS thetao is sea_water_potential_temperature (referenced to 0 dbar).
        CT = gsw.CT_from_pt(SA, thetao[ti])
        rho[ti] = gsw.rho(SA, CT, p)
    return rho


# ---------------------------------------------------------------------------
# NaN-aware horizontal gradients on the regular lon/lat grid
# ---------------------------------------------------------------------------
def _grad_lon(F, dx):
    """dF/dx along the last axis; dx is a per-latitude spacing vector."""
    F = np.asarray(F, dtype=np.float64)
    Fm = np.full_like(F, np.nan)
    Fp = np.full_like(F, np.nan)
    Fm[..., 1:] = F[..., :-1]
    Fp[..., :-1] = F[..., 1:]
    dxb = np.asarray(dx, dtype=np.float64).reshape((1,) * (F.ndim - 2) + (F.shape[-2], 1))
    central = (Fp - Fm) / (2.0 * dxb)
    backward = (F - Fm) / dxb
    forward = (Fp - F) / dxb
    out = np.full_like(F, np.nan)
    both = np.isfinite(Fm) & np.isfinite(Fp)
    only_back = (~both) & np.isfinite(Fm)
    only_fwd = (~both) & (~np.isfinite(Fm)) & np.isfinite(Fp)
    out[both] = central[both]
    out[only_back] = backward[only_back]
    out[only_fwd] = forward[only_fwd]
    out[~np.isfinite(F)] = np.nan
    return out


def _grad_lat(F, dy):
    """dF/dy along the second-to-last axis; dy is a scalar spacing."""
    F = np.asarray(F, dtype=np.float64)
    Fm = np.full_like(F, np.nan)
    Fp = np.full_like(F, np.nan)
    Fm[..., 1:, :] = F[..., :-1, :]
    Fp[..., :-1, :] = F[..., 1:, :]
    central = (Fp - Fm) / (2.0 * dy)
    backward = (F - Fm) / dy
    forward = (Fp - F) / dy
    out = np.full_like(F, np.nan)
    both = np.isfinite(Fm) & np.isfinite(Fp)
    only_back = (~both) & np.isfinite(Fm)
    only_fwd = (~both) & (~np.isfinite(Fm)) & np.isfinite(Fp)
    out[both] = central[both]
    out[only_back] = backward[only_back]
    out[only_fwd] = forward[only_fwd]
    out[~np.isfinite(F)] = np.nan
    return out


def horizontal_spacing(lat, lon):
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    d2r = np.pi / 180.0
    dx = config.EARTH_RADIUS * np.cos(lat * d2r) * (lon[1] - lon[0]) * d2r
    dy = config.EARTH_RADIUS * (lat[1] - lat[0]) * d2r
    return dx, float(dy)


def thermal_wind_shear(rho, depth, lat, lon):
    """Return du/dd and dv/dd (s-1) for depth positive downward."""
    dx, dy = horizontal_spacing(lat, lon)
    drho_dx = _grad_lon(rho, dx)
    drho_dy = _grad_lat(rho, dy)
    f = 2.0 * config.OMEGA * np.sin(np.deg2rad(np.asarray(lat, dtype=np.float64)))
    f = np.where(np.abs(f) < 1e-12, np.nan, f)
    factor = config.G / (f[None, None, :, None] * config.RHO0)
    du_dd = -factor * drho_dy
    dv_dd = factor * drho_dx
    return du_dd, dv_dd


# ---------------------------------------------------------------------------
# Vertical integration from a reference level
# ---------------------------------------------------------------------------
def deepest_valid_index(valid):
    """Index of the deepest valid level for each (time, lat, lon); -1 if none."""
    nz = valid.shape[1]
    rev = valid[:, ::-1, :, :]
    has = rev.any(axis=1)
    iref = (nz - 1) - np.argmax(rev, axis=1)
    return np.where(has, iref, -1)


def _trapezoid_or_one_sided(g0, g1, dz):
    """Vertical integral of shear over one layer, with a one-sided fallback."""
    central = 0.5 * (g0 + g1) * dz
    fallback = np.where(np.isfinite(g0), g0 * dz,
                        np.where(np.isfinite(g1), g1 * dz, np.nan))
    return np.where(np.isfinite(central), central, fallback)


def integrate_velocity(rho, du_dd, dv_dd, depth, reference="deep",
                       u_ref_field=None, v_ref_field=None):
    """Integrate thermal-wind shear from a reference level.

    reference : "deep" (zero velocity at the deepest valid level) or "surface"
    u_ref_field, v_ref_field : optional arrays shape (nz, nlat, nlon) or
        (nt, nz, nlat, nlon), used at the deepest level when reference="deep".
    """
    depth = np.asarray(depth, dtype=np.float64)
    nz = depth.size
    valid = np.isfinite(rho)
    nt = rho.shape[0]
    u = np.full(rho.shape, np.nan, dtype=np.float64)
    v = np.full(rho.shape, np.nan, dtype=np.float64)

    if reference == "surface":
        u[:, 0] = np.where(valid[:, 0], 0.0, np.nan)
        v[:, 0] = np.where(valid[:, 0], 0.0, np.nan)
        for i in range(1, nz):
            ext = valid[:, i] & valid[:, i - 1]
            dz = depth[i] - depth[i - 1]
            ds_u = _trapezoid_or_one_sided(du_dd[:, i], du_dd[:, i - 1], dz)
            ds_v = _trapezoid_or_one_sided(dv_dd[:, i], dv_dd[:, i - 1], dz)
            u[:, i] = np.where(ext, u[:, i - 1] + ds_u, u[:, i])
            v[:, i] = np.where(ext, v[:, i - 1] + ds_v, v[:, i])
        return u, v

    if reference != "deep":
        raise ValueError(f"Unknown reference: {reference}")

    iref = deepest_valid_index(valid)
    for i in range(nz - 1, -1, -1):
        is_ref = (iref == i) & valid[:, i]
        if u_ref_field is None:
            u[:, i] = np.where(is_ref, 0.0, u[:, i])
            v[:, i] = np.where(is_ref, 0.0, v[:, i])
        else:
            if u_ref_field.ndim == 3:
                ru = np.broadcast_to(u_ref_field[i][None, :, :], (nt,) + u.shape[2:])
                rv = np.broadcast_to(v_ref_field[i][None, :, :], (nt,) + v.shape[2:])
            else:
                ru = u_ref_field[:, i]
                rv = v_ref_field[:, i]
            u[:, i] = np.where(is_ref, ru, u[:, i])
            v[:, i] = np.where(is_ref, rv, v[:, i])
        if i < nz - 1:
            ext = valid[:, i] & valid[:, i + 1]
            dz = depth[i + 1] - depth[i]
            ds_u = _trapezoid_or_one_sided(du_dd[:, i], du_dd[:, i + 1], dz)
            ds_v = _trapezoid_or_one_sided(dv_dd[:, i], dv_dd[:, i + 1], dz)
            u[:, i] = np.where(ext, u[:, i + 1] - ds_u, u[:, i])
            v[:, i] = np.where(ext, v[:, i + 1] - ds_v, v[:, i])
    return u, v


# ---------------------------------------------------------------------------
# NaN filling and interpolation to the W segment rows
# ---------------------------------------------------------------------------
def fill_nan_nearest_2d(field):
    """Fill NaNs in a 2-D field by the nearest finite value (copy)."""
    field = np.asarray(field, dtype=np.float64)
    if not np.isnan(field).any():
        return field.copy()
    if not np.isfinite(field).any():
        return field.copy()
    valid = np.isfinite(field)
    inds = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return field[tuple(inds)]


def fill_nan_nearest(field):
    """Fill NaNs by nearest finite value on the last two axes.

    field shape: (..., nlat, nlon) or (..., nz, nlat, nlon).
    """
    field = np.asarray(field, dtype=np.float64)
    out = field.copy()
    if out.ndim == 2:
        return fill_nan_nearest_2d(out)
    lead = out.shape[:-2]
    flat = out.reshape((-1,) + out.shape[-2:])
    for i in range(flat.shape[0]):
        flat[i] = fill_nan_nearest_2d(flat[i])
    return flat.reshape(lead + out.shape[-2:])


def interpolate_fields_to_rows(u_fields, v_fields, raw_dates, depth, lat, lon,
                               rows, fill_nan=True):
    """Interpolate (nt, nz, nlat, nlon) fields to rows with date/latitude/longitude/depth.

    Returns pred_u, pred_v aligned with rows.index.
    """
    rows = rows.reset_index(drop=True).copy()
    rows["date"] = pd.to_datetime(rows["date"]).dt.strftime("%Y-%m-%d")
    date_to_idx = {pd.Timestamp(d).strftime("%Y-%m-%d"): i for i, d in enumerate(pd.to_datetime(raw_dates))}
    pred_u = np.full(len(rows), np.nan, dtype=np.float64)
    pred_v = np.full(len(rows), np.nan, dtype=np.float64)
    for d, g in rows.groupby("date", sort=False):
        if d not in date_to_idx:
            raise KeyError(f"No raw field for date {d}")
        ti = date_to_idx[d]
        U = np.asarray(u_fields[ti], dtype=np.float64)
        V = np.asarray(v_fields[ti], dtype=np.float64)
        if fill_nan:
            U = fill_nan_nearest(U)
            V = fill_nan_nearest(V)
        interp_u = RegularGridInterpolator((depth, lat, lon), U, method="linear",
                                           bounds_error=False, fill_value=np.nan)
        interp_v = RegularGridInterpolator((depth, lat, lon), V, method="linear",
                                           bounds_error=False, fill_value=np.nan)
        q = np.column_stack([g["depth"].values.astype(float),
                             g["latitude"].values.astype(float),
                             g["longitude"].values.astype(float)])
        pu = interp_u(q)
        pv = interp_v(q)
        # Fallback to nearest if linear interpolation hits a residual NaN (e.g. outside the convex hull).
        bad_u = ~np.isfinite(pu)
        bad_v = ~np.isfinite(pv)
        if bad_u.any() or bad_v.any():
            # fill_nan_nearest should have made the whole field finite; this is a safety net.
            raise RuntimeError(f"Non-finite interpolated values on date {d}: u={bad_u.sum()} v={bad_v.sum()}")
        pred_u[g.index.values] = pu
        pred_v[g.index.values] = pv
    return pred_u, pred_v


def decode_month_days(rows):
    return pd.to_datetime(rows["date"]).dt.strftime("%Y-%m-%d")
