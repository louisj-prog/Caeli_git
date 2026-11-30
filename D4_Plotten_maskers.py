# In dit script plotten we de maskers van de orbits, we doen er 1 per dataset, dus 1 train, 1 validatie en 1 test plot.

"""Plot per set (train, val, test) één orbit: origineel naast gemaskeerd."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch

BASIS = "mcd19a2_1km_2026-07"
SPLITS = {"train": "Train", "val": "Validatie", "test": "Test"}
# Vul een tijdstip in om zelf een orbit te kiezen; None = automatisch
ORBITS = {"train": None, "val": None, "test": None}

VALUE_COL = "optical_depth_055"
COLUMNS = ["idx_utc", "idx_lon", "idx_lat", VALUE_COL,
           f"{VALUE_COL}_masked", "is_artificially_missing"]

NO_DATA = "#e4e3df"   # geen waarde in het origineel
HIDDEN = "#eb6834"    # kunstmatig verborgen
CMAP = LinearSegmentedColormap.from_list("aod_blauw", ["#b7d3f6", "#3987e5", "#0d366b"])


def choose_orbit(df):
    """Orbit met de meeste bekende pixels, waarvan 20-80% verborgen is."""
    stats = df.groupby("idx_utc")["is_artificially_missing"].agg(["size", "mean"])
    suitable = stats[stats["mean"].between(0.2, 0.8)]
    return (suitable if len(suitable) else stats)["size"].idxmax()


def plot_split(split, title):
    df = pd.read_parquet(f"{BASIS}_{split}_masked.parquet", columns=COLUMNS)
    time = ORBITS[split] if ORBITS[split] is not None else choose_orbit(df)
    orbit = df[df["idx_utc"] == time]
    if orbit.empty:
        raise ValueError(f"orbit {time} zit niet in de {split}-set")

    lon = orbit["idx_lon"].to_numpy()
    lat = orbit["idx_lat"].to_numpy()
    values = orbit[VALUE_COL].to_numpy()
    hidden = orbit["is_artificially_missing"].to_numpy(bool)
    norm = Normalize(*np.nanpercentile(values, [2, 98]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True,
                             layout="constrained")
    for ax in axes:
        ax.set_facecolor(NO_DATA)
        # Zelfde kaartuitsnede voor de hele set, met kloppende verhoudingen
        ax.set_xlim(df["idx_lon"].min(), df["idx_lon"].max())
        ax.set_ylim(df["idx_lat"].min(), df["idx_lat"].max())
        ax.set_aspect(1 / np.cos(np.deg2rad(df["idx_lat"].mean())))
        ax.set_xlabel("Lengtegraad")
    axes[0].set_ylabel("Breedtegraad")

    share = hidden.mean()
    axes[0].set_title(f"Origineel ({len(orbit):,} bekende pixels)")
    axes[1].set_title(f"Gemaskeerd ({share:.1%} verborgen)")
    fig.suptitle(f"{title}: orbit {time}")
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
    fig.colorbar(mappable, ax=axes, label=VALUE_COL, shrink=0.8, extend="both")
    fig.legend(handles=[Patch(color=NO_DATA, label="Geen data in origineel"),
                        Patch(color=HIDDEN, label="Kunstmatig verborgen")],
               loc="outside lower center", ncols=2, frameon=False)

    # Maak elk vierkantje ongeveer zo groot als één pixel
    fig.canvas.draw()
    step = np.median(np.diff(np.unique(np.round(df["idx_lat"].to_numpy(), 5))))
    y0, y1 = axes[0].transData.transform([(0, 0), (0, step)])[:, 1]
    size = (1.2 * abs(y1 - y0) * 72 / fig.dpi) ** 2  # in punten^2
    style = dict(marker="s", s=size, linewidths=0, rasterized=True)

    axes[0].scatter(lon, lat, c=values, cmap=CMAP, norm=norm, **style)
    axes[1].scatter(lon[~hidden], lat[~hidden], c=values[~hidden],
                    cmap=CMAP, norm=norm, **style)
    axes[1].scatter(lon[hidden], lat[hidden], color=HIDDEN, **style)

    output = f"orbit_{split}.png"
    fig.savefig(output, dpi=200)
    print(f"{title}: orbit {time} -> {output}")


if __name__ == "__main__":
    for split, title in SPLITS.items():
        plot_split(split, title)
    plt.show()
