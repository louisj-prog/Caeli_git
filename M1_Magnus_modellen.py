import numpy as np
import pandas as pd

import gapfill as G
from plotfill import *


def add_grid_indices(df):
    """Voeg idx_row (noord -> zuid) en idx_col (west -> oost) toe op basis van idx_lat/idx_lon."""
    lat = df["idx_lat"].to_numpy(np.float64)
    lon = df["idx_lon"].to_numpy(np.float64)

    def on_grid(k):
        return np.abs(k - np.round(k)).max() < 0.05

    # 1) MODIS sinusoidaal 1 km-grid: absolute indices
    R = 6371007.181                    # aardstraal MODIS (m)
    size = 1111950.5196666666 / 1200   # pixelgrootte (m)
    x = R * np.radians(lon) * np.cos(np.radians(lat))
    y = R * np.radians(lat)
    col = (x + 18 * 1111950.5196666666) / size - 0.5
    row = (9 * 1111950.5196666666 - y) / size - 0.5
    grid = "MODIS sinusoidaal"

    if not (on_grid(row) and on_grid(col)):
        # 2) regelmatig lat/lon-grid: indices vanaf de noordwesthoek
        def steps(values):
            u = np.unique(np.round(values, 5))
            span = u[-1] - u[0]
            return span / np.round(span / np.median(np.diff(u)))

        row = (lat.max() - lat) / steps(lat)
        col = (lon - lon.min()) / steps(lon)
        grid = "regelmatig lat/lon"
        if not (on_grid(row) and on_grid(col)):
            raise ValueError("coördinaten passen niet op een bekend vast grid")

    print(f"grid: {grid}")
    return df.assign(idx_row=np.round(row).astype(np.int32),
                     idx_col=np.round(col).astype(np.int32))

#df = add_grid_indices(pd.read_parquet("mcd19a2_1km_2026-07_train_masked.parquet"))
df = pd.read_csv('MODIS_Juli_Gatklassen.csv')
print(df.head())
print(f"{len(df):,} known cells, {df['verborgen_spikkel'].mean():.1%} artificially hidden")

nc  = lambda s, mw=0.005: (lambda g: G.fill_normconv_chunk(g, s, mw))
idw = lambda g: G.fill_chunk(g, max_gap=200)                    # reaches far into a gap
nn  = lambda g: G.fill_nearest_chunk(g, max_dist=np.inf)        # last resort

table, ests = G.compare(df, {
    # "nc2 -> IDW -> nearest": G.fill_chain(nc(2), idw, nn),
    # "nc2 -> nc4 -> nc8 -> nc16 -> IDW -> nearest": G.fill_chain(nc(2), nc(4), nc(8), nc(16), idw, nn),
    "nn": G.fill_chain(nn),
    "nc2 -> nc4 -> nc8 -> nc16 -> nearest": G.fill_chain(nc(2), nc(4), nc(8), nc(16), nn),
    "nc2 -> nc4 -> nc8 -> nc16 -> nc32 -> nearest": G.fill_chain(nc(2), nc(4), nc(8), nc(16), nc(32), nn),
    "nc2 -> nc4 -> nc8 -> nc16 -> nc32 -> nc64 -> nearest": G.fill_chain(nc(2), nc(4), nc(8), nc(16), nc(32), nc(64), nn),
    "nc2 -> nc4 -> nc8 -> nc16 -> nc32 -> nc64": G.fill_chain(nc(2), nc(4), nc(8), nc(16), nc(32), nc(64)),
    "nc64 -> nearest": G.fill_chain(nc(64), nn),
    "nc64": G.fill_chain(nc(64)),
}, bins=(1.5, 3, 5, 10))
print(table)

fn = G.fill_chain(nc(2), nc(4), nc(8), nc(16), nc(32), nn)

cube, domain, (ti, r, c), (t_u, r0, c0) = G.build_cube(df, "optical_depth_055_masked")
truth  = G.build_cube(df, "optical_depth_055")[0]
target = np.zeros(cube.shape, dtype=bool)
target[ti, r, c] = df["verborgen_spikkel"].to_numpy(dtype=bool)
filled = G.fill_cube(cube, domain, target, fn=fn, cells=2e6)    # fn = the method or chain you chose

paths = plot_orbits(filled, truth, target, domain, t_u, r0, c0,
                    out_dir="plots", label="optical_depth_055")
