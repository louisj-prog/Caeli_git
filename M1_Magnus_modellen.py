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

df = pd.read_parquet('MODIS_Juli_Gatklassen.parquet')
df = df[df["set"] == "test"].reset_index(drop=True)   # nieuw: zelfde dagen als XGBoost
df = add_grid_indices(df)
# pd.set_option('display.max_columns', None)
# pd.set_option('display.max_rows', None)
# print(df.head())
# print(df.columns)

nc  = lambda s, mw=0.005: (lambda g: G.fill_normconv_chunk(g, s, mw))
# idw = lambda g: G.fill_chunk(g, max_gap=200)
nn  = lambda g: G.fill_nearest_chunk(g, max_dist=np.inf)

# Het testen van verschillende modellen

for i, col_name in enumerate(('spikkel', 'klein', 'middel', 'groot', 'masker')):
    table, ests = G.compare(df, {
        "nn": G.fill_chain(nn),
        # "nc2 -> nc4 -> nc8 -> nc16 -> nearest": G.fill_chain(nc(2), nc(4), nc(8), nc(16), nn),
        "nc2 -> nc4 -> nc8 -> nc16 -> nc32 -> nearest": G.fill_chain(nc(2), nc(4), nc(8), nc(16), nc(32), nn),
        # "nc2 -> nc4 -> nc8 -> nc16 -> nc32 -> nc64 -> nearest": G.fill_chain(nc(2), nc(4), nc(8), nc(16), nc(32), nc(64), nn),
    }, flag_col=f'verborgen_{col_name}', truth_col='optical_depth_055_original')

    # print(table)
    table.to_csv(f'{i}_{col_name}_results.csv')


# Het plotten van de oplossingen van model "fn"

# fn = G.fill_chain(nc(2), nc(4), nc(8), nc(16), nc(32), nc(64), nn)
# truth, domain, (ti, r, c), (t_u, r0, c0) = G.build_cube(df, 'optical_depth_055_original')
# target = np.zeros(truth.shape, dtype=bool)
# target[ti, r, c] = df['verborgen_groot'].fillna(False).to_numpy(dtype=bool)
# cube = np.where(target, np.nan, truth)
#
# filled = G.fill_cube(cube, domain, target, fn=fn, cells=2e6)  # fn = the method or chain you chose
#
# paths = plot_orbits(filled, truth, target, domain, t_u, r0, c0, cube=cube,
#                     out_dir="plots", label="optical_depth_055")
