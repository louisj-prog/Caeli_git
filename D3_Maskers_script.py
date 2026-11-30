# In dit script maken we per orbit de missende waarde een masker, en plakken we dit masker random op een andere orbit.
"""Build a training DataFrame with artificial missing values from the .npy cubes
written by download_modis.py.

Columns:
    idx_utc                      orbit timestamp
    idx_col, idx_row             absolute MODIS sinusoidal grid indices
    optical_depth_055            ground truth (original, known value)
    optical_depth_055_masked     model input: NaN where the borrowed mask hides the pixel
    is_artificially_missing      True where the value was known but hidden by the mask

Only cells with a known original value are kept (the rest carry no ground truth),
so `is_artificially_missing` is exactly `optical_depth_055_masked.isna()`.

Mask strategies (MASK_MODE):
    "same_month"   the mask (= missing pixels) of a random *other* orbit of the target month
    "other_month"  the mask of a random orbit from DONOR_PERIOD
The donor orbit is drawn independently for every target orbit; the choice is stored in
`df.attrs["donor_frames"]` (index into the donor month's frames).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("data/npy")
VALUE_COL = "optical_depth_055"
TARGET_PERIOD = "2026-07"
DONOR_PERIOD = "2026-06"        # only used for MASK_MODE = "other_month"
MASK_MODE = "other_month"        # "same_month" or "other_month"
SEED = 42


def _load(period, out_dir):
    d = Path(out_dir) / period
    meta = json.loads((d / "meta.json").read_text())
    cube = np.load(d / f"{VALUE_COL}.npy", mmap_mode="r")
    times = np.load(d / "times.npy")
    return cube, times, meta


def _donor_mask(donor_frame, d_meta, t_meta, hw):
    """Missing-mask (True = missing) of a donor frame, aligned to the target grid.

    The cubes of different months can have slightly different extents, so align on the
    absolute (row0, col0) origins. Cells outside the donor's extent are left unmasked.
    """
    H, W = hw
    t_r0, t_c0 = t_meta["row0"], t_meta["col0"]
    d_r0, d_c0 = d_meta["row0"], d_meta["col0"]
    Hd, Wd = donor_frame.shape
    r_lo, r_hi = max(t_r0, d_r0), min(t_r0 + H, d_r0 + Hd)
    c_lo, c_hi = max(t_c0, d_c0), min(t_c0 + W, d_c0 + Wd)
    mask = np.zeros((H, W), dtype=bool)
    if r_lo < r_hi and c_lo < c_hi:
        mask[r_lo - t_r0:r_hi - t_r0, c_lo - t_c0:c_hi - t_c0] = np.isnan(
            donor_frame[r_lo - d_r0:r_hi - d_r0, c_lo - d_c0:c_hi - d_c0])
    return mask


def _pick_donors(mode, n_target, n_donor, rng):
    if mode == "same_month":
        if n_target < 2:
            raise ValueError("need at least 2 orbits for same_month masking")
        d = rng.integers(0, n_target - 1, size=n_target)
        return d + (d >= np.arange(n_target))      # uniform over all orbits except itself
    if mode == "other_month":
        return rng.integers(0, n_donor, size=n_target)
    raise ValueError(f"unknown mask mode {mode!r}")


def build_dataframe(target_period=TARGET_PERIOD, mask_mode=MASK_MODE,
                    donor_period=DONOR_PERIOD, seed=SEED, out_dir=OUT_DIR):
    cube, times, meta = _load(target_period, out_dir)
    if mask_mode == "same_month":
        donor_cube, d_meta = cube, meta
    else:
        donor_cube, _, d_meta = _load(donor_period, out_dir)

    rng = np.random.default_rng(seed)
    donors = _pick_donors(mask_mode, cube.shape[0], donor_cube.shape[0], rng)

    parts = []
    for t in range(cube.shape[0]):
        frame = np.asarray(cube[t])
        r, c = np.nonzero(~np.isnan(frame))
        if r.size == 0:
            continue
        vals = frame[r, c]
        hidden = _donor_mask(donor_cube[donors[t]], d_meta, meta, frame.shape)[r, c]
        parts.append(pd.DataFrame({
            "idx_utc": np.full(r.size, times[t]),
            "idx_col": (c + meta["col0"]).astype(np.int32),
            "idx_row": (r + meta["row0"]).astype(np.int32),
            VALUE_COL: vals,
            f"{VALUE_COL}_masked": np.where(hidden, np.float32(np.nan), vals),
            "is_artificially_missing": hidden,
        }))

    df = pd.concat(parts, ignore_index=True)
    df.attrs["donor_frames"] = donors
    return df


if __name__ == "__main__":
    df = build_dataframe()
    print(df.head())
    print(df.dtypes)
    print(f"{len(df):,} known cells, {df['is_artificially_missing'].mean():.1%} artificially hidden")
