import os
import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from scipy.ndimage import distance_transform_edt

VALUES = ListedColormap(plt.cm.Oranges(np.linspace(0.15, 1.0, 256)))   # one hue, light -> dark
GREY = ListedColormap(["#c9c9c9"])                                      # inside the footprint, no value


# ------------------------------------------------------------------ helpers
def _extent(shape, r0, c0):
    n_r, n_c = shape[-2:]
    return (c0, c0 + n_c, r0 + n_r, r0)                       # axes in MODIS idx_col / idx_row, north up


def _error(filled, truth, target):
    """filled - truth on the flagged pixels, NaN everywhere else."""
    return np.where(target, filled - truth, np.nan)


def _as_dict(filleds):
    return filleds if isinstance(filleds, dict) else {"filled": filleds}


def _common(filleds, truth, target):
    """Flagged pixels that have a true value and an estimate from every method."""
    m = target & np.isfinite(truth)
    for f in filleds.values():
        m &= np.isfinite(f)
    return m


def compute_depth(cube):
    """Distance (pixels, Euclidean) from every pixel to the nearest valid pixel of the same timestamp
    in the model input `cube` (the masked data). 0 for valid pixels, inf if a slice has no valid pixel."""
    depth = np.full(cube.shape, np.inf, dtype=np.float32)
    for t in range(cube.shape[0]):
        empty = np.isnan(cube[t])
        if not empty.all():
            depth[t] = distance_transform_edt(empty)
    return depth


# --------------------------------------------- per-orbit plot (input | original | filled | error)
def _draw_orbit(axes, inp, orig, after, err, domain, extent, lo, hi, elim):
    footprint = np.where(domain, 1.0, np.nan)
    for ax, img, title in zip(axes[:3], (inp, orig, after),
                              ("Model input (mask applied)", "Original", "Filled")):
        ax.imshow(footprint, cmap=GREY, vmin=0, vmax=1, extent=extent, interpolation="nearest")
        im = ax.imshow(img, cmap=VALUES, vmin=lo, vmax=hi, extent=extent, interpolation="nearest")
        ax.set_title(title)
    ax = axes[3]                                              # error: flagged pixels only
    ax.imshow(footprint, cmap=GREY, vmin=0, vmax=1, extent=extent, interpolation="nearest")
    im_err = ax.imshow(err, cmap="RdBu_r", vmin=-elim, vmax=elim, extent=extent, interpolation="nearest")
    ax.set_title("Error on flagged pixels (filled - original)")
    for ax in axes:
        ax.set_xlabel("idx_col")
    axes[0].set_ylabel("idx_row")
    return im, im_err


def _orbit_figure(t, filled, truth, target, cube, domain, t_u, r0, c0, label, vlim, q, elim, zoom, figsize,
                  prefix):
    orig, after, flag = truth[t], filled[t], target[t]
    inp = cube[t] if cube is not None else np.where(flag, np.nan, orig)
    err = _error(after, orig, flag)

    if vlim is not None:
        lo, hi = vlim
    elif np.isfinite(orig).any():
        lo, hi = np.nanpercentile(orig, q)
    else:
        lo, hi = 0.0, 1.0
    if elim is None:                                          # symmetric error limits from this orbit
        e = np.abs(err[np.isfinite(err)])
        elim_t = float(np.percentile(e, 98)) if e.size else 1.0
        elim_t = elim_t if elim_t > 0 else 1e-6
    else:
        elim_t = elim

    fig, axes = plt.subplots(1, 4, figsize=figsize, sharex=True, sharey=True, constrained_layout=True)
    im, im_err = _draw_orbit(axes, inp, orig, after, err, domain, _extent(filled.shape, r0, c0), lo, hi, elim_t)
    if zoom is not None:
        r_lo, r_hi, c_lo, c_hi = zoom
        axes[0].set_xlim(c_lo, c_hi)
        axes[0].set_ylim(r_hi, r_lo)                          # shared axes: all panels follow

    n_flag = int(flag.sum())
    n_fill = int((flag & np.isfinite(after)).sum())
    ok = np.isfinite(err)
    mae = float(np.abs(err[ok]).mean()) if ok.any() else float("nan")
    fig.suptitle(f"{prefix} {t_u[t]}   |   flagged pixels {n_flag:,}   filled {n_fill:,}   MAE {mae:.4f}")
    fig.colorbar(im, ax=axes[:3], shrink=0.8, label=label)
    fig.colorbar(im_err, ax=axes[3], shrink=0.8, label="filled - original")
    return fig


def plot_fill(filled, truth, target, domain, t_u, r0, c0, t=None, cube=None, zoom=None,
              label="value", q=(2, 98), vlim=None, elim=None, figsize=(26, 6)):
    """One timestamp: model input | original | filled | error map.

    filled, truth, target  cubes (time, row, col): filled values, original values, bool mask of the
                           artificially missing pixels
    cube   the model input (masked data); default: truth with the flagged pixels set to NaN
    t      index on the time axis (default: the timestamp with the most artificial gaps)
    elim   symmetric colour limit of the error map (default: per orbit, 98th percentile of |error|)
    zoom   (row_min, row_max, col_min, col_max) in idx_row / idx_col units
    """
    if t is None:
        t = int(target.sum(axis=(1, 2)).argmax())
    return _orbit_figure(t, filled, truth, target, cube, domain, t_u, r0, c0, label, vlim, q, elim, zoom,
                         figsize, prefix="")


def plot_orbits(filled, truth, target, domain, t_u, r0, c0, out_dir="plots", ts=None, cube=None,
                label="value", vlim=None, q=(2, 98), elim=None, dpi=110, zoom=None, figsize=(26, 6)):
    """One figure per orbit (timestamp), saved as a PNG in `out_dir` (created if missing).
    Panels: model input | original | filled | error (filled - original, flagged pixels only).
    Grey = pixel inside the data footprint without a value.

    cube   the model input (masked data, the `cube` from build_cube); default: truth with the flagged
           pixels set to NaN
    ts     indices on the time axis to plot (default: all orbits)
    vlim   (low, high) colour limits of the value panels (default: per orbit, percentiles q of the original)
    elim   symmetric colour limit of the error panel; pass a number to compare orbits on the same scale
           (default: per orbit, 98th percentile of |error|)
    zoom   (row_min, row_max, col_min, col_max) in idx_row / idx_col units
    Returns the list of saved file paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for t in (range(filled.shape[0]) if ts is None else ts):
        fig = _orbit_figure(t, filled, truth, target, cube, domain, t_u, r0, c0, label, vlim, q, elim, zoom,
                            figsize, prefix="orbit")
        safe = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(t_u[t])).strip("_")
        path = os.path.join(out_dir, f"orbit_{t:03d}_{safe}.png")
        fig.savefig(path, dpi=dpi)
        plt.close(fig)                                        # no inline display, frees memory
        paths.append(path)
    print(f"saved {len(paths)} plots to {os.path.abspath(out_dir)}")
    return paths


# ------------------------------------------- error aggregated over all orbits (spatial map)
def _block_sum(a, b):
    pr, pc = (-a.shape[0]) % b, (-a.shape[1]) % b
    a = np.pad(a, ((0, pr), (0, pc)))
    return a.reshape(a.shape[0] // b, b, a.shape[1] // b, b).sum(axis=(1, 3))


def plot_error_map(filled, truth, target, domain, r0, c0, block=10, stat="mae", min_count=5,
                   q=98, figsize=(16, 6)):
    """Error per pixel block, aggregated over all orbits. Left: the statistic. Right: how many scored
    (flagged) pixels went into each block, so you can see which blocks to trust.

    block      block size in pixels (1 = per pixel)
    stat       "mae", "rmse" or "bias" (mean of filled - original)
    min_count  blocks with fewer scored pixels are left grey
    q          colour limit = this percentile of the block values
    """
    err = _error(filled, truth, target)
    ok = np.isfinite(err)
    f = {"mae": np.abs, "rmse": np.square, "bias": lambda x: x}[stat]   # rmse: mean of squares, then sqrt
    tot = np.where(ok, f(err), 0.0).sum(axis=0, dtype=np.float64)
    cnt = ok.sum(axis=0)
    tot_b, cnt_b = _block_sum(tot, block), _block_sum(cnt, block)
    val = np.divide(tot_b, cnt_b, out=np.full(tot_b.shape, np.nan), where=cnt_b >= max(min_count, 1))
    if stat == "rmse":
        val = np.sqrt(val)
    foot = np.where(_block_sum(domain.astype(int), block) > 0, 1.0, np.nan)

    n_r, n_c = tot_b.shape
    extent = (c0, c0 + n_c * block, r0 + n_r * block, r0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=figsize, sharex=True, sharey=True, constrained_layout=True)
    for ax in (a1, a2):
        ax.imshow(foot, cmap=GREY, vmin=0, vmax=1, extent=extent, interpolation="nearest")
        ax.set_xlabel("idx_col")
    finite = val[np.isfinite(val)]
    if stat == "bias":
        lim = float(np.percentile(np.abs(finite), q)) if finite.size else 1.0
        im1 = a1.imshow(val, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=extent, interpolation="nearest")
    else:
        lim = float(np.percentile(finite, q)) if finite.size else 1.0
        im1 = a1.imshow(val, cmap="YlOrRd", vmin=0, vmax=lim, extent=extent, interpolation="nearest")
    a1.set_title(f"{stat.upper()} per {block}x{block} block, all orbits")
    a1.set_ylabel("idx_row")
    fig.colorbar(im1, ax=a1, shrink=0.8, label=stat.upper() if stat != "bias" else "mean(filled - original)")

    cshow = np.where(cnt_b > 0, cnt_b, np.nan)
    im2 = a2.imshow(cshow, cmap="Blues", norm=LogNorm(), extent=extent, interpolation="nearest")
    a2.set_title("Scored pixels per block")
    fig.colorbar(im2, ax=a2, shrink=0.8, label="count")
    return fig


# ------------------------------------------------------ estimate vs truth (density)
def plot_scatter(filleds, truth, target, gridsize=80, lim_q=(0.1, 99.9), figsize_each=(6, 5.5)):
    """Density plot of estimate vs truth on the flagged pixels, one panel per method, with a 1:1 line.
    Scored on the pixels that ALL methods filled. A fit slope below 1 means regression to the mean.

    filleds  a filled cube, or {"name": filled cube} to compare methods"""
    filleds = _as_dict(filleds)
    m = _common(filleds, truth, target)
    t = truth[m].astype(np.float64)
    lo, hi = np.percentile(t, lim_q)
    n = len(filleds)
    fig, axes = plt.subplots(1, n, figsize=(figsize_each[0] * n, figsize_each[1]), sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)
    for ax, (name, f) in zip(axes[0], filleds.items()):
        e = f[m].astype(np.float64)
        hb = ax.hexbin(t, e, gridsize=gridsize, extent=(lo, hi, lo, hi), bins="log", mincnt=1, cmap="viridis")
        ax.plot([lo, hi], [lo, hi], color="white", lw=2.5)
        ax.plot([lo, hi], [lo, hi], color="red", lw=1, ls="--")
        slope, icpt = np.polyfit(t, e, 1)
        rmse = np.sqrt(np.mean((e - t) ** 2))
        r2 = 1 - np.sum((e - t) ** 2) / np.sum((t - t.mean()) ** 2)
        ax.text(0.04, 0.96, f"n {len(t):,}\nRMSE {rmse:.3g}\nbias {np.mean(e - t):.3g}\nR2 {r2:.3f}\nslope {slope:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="none"))
        ax.set_title(name)
        ax.set_xlabel("original")
        ax.set_aspect("equal")
        fig.colorbar(hb, ax=ax, shrink=0.8, label="count (log)")
    axes[0, 0].set_ylabel("filled")
    return fig


# ---------------------------------------------------------------- error vs depth
def plot_error_vs_depth(filleds, truth, target, cube, max_depth=30, width=1.0, min_count=20,
                        logy=True, figsize=(18, 5.5), depth=None):
    """RMSE and MAE against depth (distance in pixels to the nearest valid input pixel), one line per
    method, plus the number of pixels per depth bin. Scored on the pixels that ALL methods filled.
    The last bin collects everything deeper than max_depth - width.

    filleds  a filled cube, or {"name": filled cube} to compare methods
    cube     the model input (masked data), used for the depth
    depth    optional precomputed compute_depth(cube) (saves time when you call this repeatedly)"""
    filleds = _as_dict(filleds)
    if depth is None:
        depth = compute_depth(cube)
    m = _common(filleds, truth, target)
    nb = int(np.ceil(max_depth / width))
    idx = np.minimum((depth[m] // width).astype(np.int64), nb - 1)
    cnt = np.bincount(idx, minlength=nb)
    x = (np.arange(nb) + 0.5) * width
    t = truth[m].astype(np.float64)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
    for name, f in filleds.items():
        err = f[m].astype(np.float64) - t
        for ax, vals, post in ((a1, err ** 2, np.sqrt), (a2, np.abs(err), lambda v: v)):
            s = np.bincount(idx, weights=vals, minlength=nb)
            y = np.divide(s, cnt, out=np.full(nb, np.nan), where=cnt >= min_count)
            ax.plot(x, post(y), marker="o", ms=3, label=name)       # RMSE: sqrt of the mean square
    a3.bar(x, cnt, width=width * 0.9, color="#4c72b0")
    for ax, title, yl in ((a1, "RMSE vs depth", "RMSE"), (a2, "MAE vs depth", "MAE"),
                          (a3, "Scored pixels per depth bin", "count")):
        ax.set_title(title)
        ax.set_xlabel("depth (pixels to nearest valid input pixel)")
        ax.set_ylabel(yl)
        if logy:
            ax.set_yscale("log")
    a1.legend(fontsize=8)
    return fig
