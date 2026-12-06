import numpy as np
import pandas as pd
from scipy.ndimage import (correlate1d, distance_transform_edt, gaussian_filter,
                           maximum_filter, minimum_filter)

# ------------------------------------------------------------------ settings
T_COL, LON_COL, LAT_COL, VAL_COL = "idx_utc", "idx_lon", "idx_lat", "value"
POWER = 1.0      # weight = 1 / distance**POWER  (1 = linear, 2 = classic IDW)
MAX_GAP = 5      # only use neighbours at most this many pixels away (1 pixel ~ 0.93 km)

R, PIX = 6371007.181, 926.625433     # MODIS sinusoidal sphere radius and 1 km pixel size (m)
NCOL, NROW = 43200, 21600            # global 1 km grid size in pixels


# ----------------------------------------------------------- 1. MODIS indices
def add_modis_indices(df):
    lon, lat = np.radians(df[LON_COL].to_numpy()), np.radians(df[LAT_COL].to_numpy())
    col_f = R * lon * np.cos(lat) / PIX + NCOL / 2 - 0.5
    row_f = NROW / 2 - R * lat / PIX - 0.5
    df["idx_col"] = np.rint(col_f).astype(np.int32)
    df["idx_row"] = np.rint(row_f).astype(np.int32)
    print(f"max residual (pixels): col {np.abs(col_f - df['idx_col']).max():.4f}, "
          f"row {np.abs(row_f - df['idx_row']).max():.4f}")
    dup = df.duplicated([T_COL, "idx_row", "idx_col"]).sum()
    if dup:
        raise ValueError(f"{dup} duplicate (time, row, col) cells: aggregate them first")
    return df


# ------------------------------------------------------------------ 2. cube
def build_cube(df, val_col=VAL_COL, max_cells=600e6):
    t_u, ti = np.unique(df[T_COL].to_numpy(), return_inverse=True)
    r0, c0 = int(df["idx_row"].min()), int(df["idx_col"].min())
    r = (df["idx_row"].to_numpy() - r0).astype(np.int64)
    c = (df["idx_col"].to_numpy() - c0).astype(np.int64)
    n_t, n_r, n_c = len(t_u), int(r.max()) + 1, int(c.max()) + 1
    cells = n_t * n_r * n_c
    print(f"cube {n_t} x {n_r} x {n_c} = {cells:,} cells, {cells * 4 / 1e9:.2f} GB (float32), "
          f"{len(df):,} observed ({len(df) / cells:.1%})")
    if cells > max_cells:
        raise MemoryError("cube too large: process the data in blocks of rows/columns instead")
    cube = np.full((n_t, n_r, n_c), np.nan, dtype=np.float32)
    cube[ti, r, c] = df[val_col].to_numpy(dtype=np.float32)
    domain = np.zeros((n_r, n_c), dtype=bool)      # pixels present at any timestamp
    domain[r, c] = True
    return cube, domain, (ti, r, c), (t_u, r0, c0)


# ------------------------------------------------------------- 3. gap filling
def _directional(g, axis, max_gap):
    """Yield (weight, value) for the nearest valid pixel on each side along `axis`."""
    gm = np.moveaxis(g, axis, -1)
    n = gm.shape[-1]
    pos = np.arange(n, dtype=np.int32)
    valid = ~np.isnan(gm)
    prev = np.maximum.accumulate(np.where(valid, pos, np.int32(-1)), axis=-1)
    nxt = np.minimum.accumulate(np.where(valid, pos, np.int32(n))[..., ::-1], axis=-1)[..., ::-1]
    for ix in (prev, nxt):
        d = np.abs(pos - ix)                                   # distance in pixels
        ok = (ix >= 0) & (ix < n) & (d > 0) & (d <= max_gap)
        val = np.take_along_axis(gm, np.clip(ix, 0, n - 1), axis=-1)
        w = np.where(ok, 1.0 / np.maximum(d, 1).astype(np.float32) ** POWER, 0).astype(np.float32)
        yield w, np.where(ok, val, 0).astype(np.float32)


def fill_chunk(g, max_gap=None):
    """Weighted average of the nearest valid pixel west/east/north/south (weights 1/d**POWER).
    Only neighbours up to `max_gap` pixels away are used (default: MAX_GAP)."""
    max_gap = MAX_GAP if max_gap is None else max_gap
    num, den = np.zeros_like(g), np.zeros_like(g)
    for axis in (-1, -2):                                      # west/east, then north/south
        for w, v in _directional(g, axis, max_gap):
            num += np.moveaxis(w * v, -1, axis)
            den += np.moveaxis(w, -1, axis)
    est = np.divide(num, den, out=np.full_like(g, np.nan), where=den > 0)
    return np.where(np.isnan(g), est, g)


def fill_chain(*fns):
    """Fallback chain: the first method fills what it can, each later method only fills the pixels
    still empty. Every method sees the ORIGINAL observed values, never earlier estimates, so
    errors don't build up. Example: fill_chain(normconv, lambda g: fill_chunk(g, max_gap=60))."""
    def run(g):
        out = fns[0](g)
        for fn in fns[1:]:
            left = np.isnan(out)
            if not left.any():
                break
            out = np.where(left, fn(g), out)
        return out
    return run


def fill_plane_chunk(g, radius=5, ridge=1e-3, min_pts=3, clip=True):
    """Least-squares plane through all valid pixels within `radius` pixels (square window),
    evaluated at the centre. Minimises sum((z - (a + b*dx + c*dy))**2); the estimate is `a`."""
    g = g.astype(np.float64)
    valid = ~np.isnan(g)
    m, z = valid.astype(np.float64), np.where(valid, g, 0.0)
    k = np.arange(-radius, radius + 1, dtype=np.float64)       # offsets -R..R
    one = np.ones_like(k)

    def S(a, kr, kc):                                          # sum over window of a * kr(dy) * kc(dx)
        return correlate1d(correlate1d(a, kc, axis=-1, mode="constant"), kr, axis=-2, mode="constant")

    S0, Sx, Sy = S(m, one, one), S(m, one, k), S(m, k, one)
    Sxx, Syy, Sxy = S(m, one, k * k) + ridge, S(m, k * k, one) + ridge, S(m, k, k)
    Sz, Sxz, Syz = S(z, one, one), S(z, one, k), S(z, k, one)

    # solve [[S0,Sx,Sy],[Sx,Sxx,Sxy],[Sy,Sxy,Syy]] @ [a,b,c] = [Sz,Sxz,Syz] for a (Cramer's rule)
    det = S0 * (Sxx * Syy - Sxy ** 2) - Sx * (Sx * Syy - Sxy * Sy) + Sy * (Sx * Sxy - Sxx * Sy)
    num = Sz * (Sxx * Syy - Sxy ** 2) - Sx * (Sxz * Syy - Sxy * Syz) + Sy * (Sxz * Sxy - Sxx * Syz)
    est = np.divide(num, det, out=np.full_like(g, np.nan), where=(S0 >= min_pts) & (np.abs(det) > 1e-12))

    if clip:                                                   # keep the estimate inside the local data range
        size = (1,) * (g.ndim - 2) + (2 * radius + 1,) * 2
        hi = maximum_filter(np.where(valid, g, -np.inf), size=size, mode="constant", cval=-np.inf)
        lo = minimum_filter(np.where(valid, g, np.inf), size=size, mode="constant", cval=np.inf)
        est = np.clip(est, lo, hi)
    return np.where(np.isnan(g), est, g).astype(np.float32)


def fill_nearest_chunk(g, max_dist=None):
    """Copy the value of the nearest valid pixel (Euclidean distance in pixels, diagonals included),
    separately for each timestamp. Pixels further than `max_dist` stay NaN (default MAX_GAP;
    pass np.inf for no limit)."""
    max_dist = MAX_GAP if max_dist is None else max_dist
    out = g.copy()
    for i in range(g.shape[0]):
        empty = np.isnan(g[i])
        if not empty.any() or empty.all():                     # nothing to fill, or nothing to copy from
            continue
        dist, (ri, ci) = distance_transform_edt(empty, return_indices=True)
        take = empty & (dist <= max_dist)
        out[i][take] = g[i][ri[take], ci[take]]
    return out


def fill_normconv_chunk(g, sigma=3.0, min_weight=0.05):
    """2D normalized convolution, one timestamp at a time (no smoothing across time).
    estimate = gauss(values, missing -> 0) / gauss(validity mask).
    sigma       Gaussian width in pixels (rows and columns, same units as MODIS pixels)
    min_weight  fraction of the kernel's weight that must sit on valid pixels (0..1); pixels with
                less stay NaN. 0.05 is roughly 1.65 sigma from a straight edge of valid data."""
    g = g.astype(np.float64)
    valid = ~np.isnan(g)
    sig = (0,) * (g.ndim - 2) + (sigma, sigma)                 # sigma 0 on the time axis
    num = gaussian_filter(np.where(valid, g, 0.0), sig, mode="constant", cval=0.0)
    den = gaussian_filter(valid.astype(np.float64), sig, mode="constant", cval=0.0)
    est = np.divide(num, den, out=np.full_like(g, np.nan), where=den > max(min_weight, 1e-12))
    return np.where(valid, g, est).astype(np.float32)          # observed pixels are never changed


def fill_cube(cube, domain, target=None, fn=fill_chunk, cells=5e6):
    """Fill NaN pixels inside `domain`. If `target` (bool cube, same shape) is given,
    only those pixels are filled and every other NaN is left untouched.
    fn = fill_chunk (weighted average, default), fill_plane_chunk (local plane fit)
    or fill_nearest_chunk (nearest valid pixel)."""
    n_t, n_r, n_c = cube.shape
    chunk = max(1, int(cells // (n_r * n_c)))                  # ~20 MB per working array at 5e6
    out = np.empty_like(cube)
    for s in range(0, n_t, chunk):
        est = fn(cube[s:s + chunk])
        out[s:s + chunk] = est if target is None else np.where(target[s:s + chunk], est, cube[s:s + chunk])
    out[:, ~domain] = np.nan                                   # never extrapolate outside the footprint
    return out


# ------------------------------------------------------------- 4. validation
MASK_COL = "_masked"


def _masked_frame(df, flag, truth_col):
    """Light copy of df (time + index columns) with `truth_col` blanked out where `flag` is True."""
    if df.duplicated([T_COL, "idx_row", "idx_col"]).any():
        raise ValueError("duplicate (time, row, col) cells: aggregate them first")
    work = df[[T_COL, "idx_row", "idx_col"]].copy()
    work[MASK_COL] = df[truth_col].where(~flag)
    return work


def validate(df, flag_col="is_artificially_missing", truth_col="optical_depth_055",
             fn=fill_chunk, cells=5e6):
    """Mask `truth_col` at the rows flagged in `flag_col`, fill them, and score the estimates
    against `truth_col`. Returns the estimates."""
    flag = df[flag_col].fillna(False).to_numpy(dtype=bool)
    work = _masked_frame(df, flag, truth_col)
    mask_col = MASK_COL

    cube, domain, (ti, r, c), _ = build_cube(work, mask_col)
    target = np.zeros(cube.shape, dtype=bool)
    target[ti, r, c] = flag                      # fill only the artificially missing pixels
    est = fill_cube(cube, domain, target, fn=fn, cells=cells)[ti, r, c].astype(np.float64)
    truth = df[truth_col].to_numpy(dtype=np.float64)
    base = work.groupby(T_COL)[mask_col].transform("mean").to_numpy()   # baseline: per-timestamp mean

    test = flag & ~np.isnan(truth)               # flagged rows that have a true value to compare with
    got = test & ~np.isnan(est)                  # ... and received an estimate (neighbour within MAX_GAP)
    err, berr = est[got] - truth[got], base[got] - truth[got]
    sst = ((truth[got] - truth[got].mean()) ** 2).sum()
    print(f"flagged {flag.sum():,} | scored {test.sum():,} | filled {got.sum() / test.sum():.1%}")
    print(f"MSE {(err ** 2).mean():.4g} | MAE {np.abs(err).mean():.4g} | "
          f"bias {err.mean():.4g} | R2 {1 - (err ** 2).sum() / sst:.3f}")
    print(f"baseline (per-timestamp mean) MSE {np.nanmean(berr ** 2):.4g}")
    return pd.Series(est, index=df.index, name="filled")


def compare(df, methods, flag_col="is_artificially_missing", truth_col="optical_depth_055", cells=2e6):
    """Run several fill methods on the same masked data and score them on the flagged rows.

    The masked input is built here: `truth_col` with the rows flagged in `flag_col` set to NaN.
    methods  {"name": fn} or {"name": (fn, cells)}; fn takes a (time, row, col) chunk, like fill_chunk.
    Scores are given twice: on each method's own filled pixels ("own"), and on the pixels that ALL
    methods filled ("common"), where RMSE and R2 rank the methods consistently.
    Returns (table, estimates)."""
    flag = df[flag_col].fillna(False).to_numpy(dtype=bool)
    work = _masked_frame(df, flag, truth_col)

    cube, domain, (ti, r, c), _ = build_cube(work, MASK_COL)
    target = np.zeros(cube.shape, dtype=bool)
    target[ti, r, c] = flag
    truth = df[truth_col].to_numpy(dtype=np.float64)
    test = flag & ~np.isnan(truth)

    ests = {}
    for name, m in methods.items():
        fn, cl = m if isinstance(m, tuple) else (m, cells)
        ests[name] = fill_cube(cube, domain, target, fn=fn, cells=cl)[ti, r, c].astype(np.float64)
    common = test.copy()
    for name in methods:
        common &= ~np.isnan(ests[name])
    sst = ((truth[common] - truth[common].mean()) ** 2).sum() if common.any() else np.nan

    rows = {}
    for name, e in ests.items():
        got = test & ~np.isnan(e)
        err = e - truth
        rows[name] = {
            "filled %": 100 * got.sum() / test.sum(),
            "RMSE (own)": np.sqrt((err[got] ** 2).mean()),
            "RMSE (common)": np.sqrt((err[common] ** 2).mean()),
            "MAE (common)": np.abs(err[common]).mean(),
            "bias (common)": err[common].mean(),
            "R2 (common)": 1 - (err[common] ** 2).sum() / sst,
        }
    table = pd.DataFrame(rows).T
    print(f"scored {test.sum():,} flagged pixels | filled by ALL methods ('common'): {common.sum():,} "
          f"({common.sum() / test.sum():.1%})")
    print(table.to_string(float_format=lambda x: f"{x:.4g}"))
    return table, pd.DataFrame(ests, index=df.index).astype(np.float32)


def diagnose(df, flag_col="is_artificially_missing", truth_col="optical_depth_055"):
    """Count which kinds of empty pixels fill_cube(cube, domain) fills when no target is given."""
    flag = df[flag_col].fillna(False).to_numpy(dtype=bool)
    work = _masked_frame(df, flag, truth_col)
    cube, domain, (ti, r, c), _ = build_cube(work, MASK_COL)
    filled = fill_cube(cube, domain)                           # no target: fills every empty pixel
    val = work[MASK_COL].to_numpy(dtype=np.float64)
    est = filled[ti, r, c].astype(np.float64)
    row_nan = np.isnan(val)
    got = ~np.isnan(est)

    n_new = int((np.isnan(cube) & ~np.isnan(filled)).sum())    # all pixels that received a value
    n_absent = int(domain.sum()) * cube.shape[0] - len(df)     # pixels with no row at that timestamp
    absent_filled = n_new - int((row_nan & got).sum())
    table = pd.DataFrame({
        "empty pixels": [int(flag.sum()), int((row_nan & ~flag).sum()), n_absent],
        "filled": [int((flag & got).sum()), int((row_nan & ~flag & got).sum()), absent_filled],
    }, index=["flagged (artificial gaps)", "NaN but not flagged (row exists)",
              "no row at that timestamp"])
    print(table.to_string())
    print("observed values unchanged:", bool(np.allclose(est[~row_nan], val[~row_nan])))
    return table
