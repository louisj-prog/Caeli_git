# In dit script maken we per orbit de missende waarde een masker, en plakken we dit masker random op een andere orbit.
# In dit script maken we per orbit de missende waarde een masker, en plakken we dit masker random op een andere orbit.
"""Maak kunstmatige gaten in train, validatie en test: het patroon van missende waarden
van een willekeurige andere orbit wordt op elke orbit geplakt.

Uitvoerkolommen:
    idx_utc                    tijdstip van de orbit
    idx_lon, idx_lat           coördinaten van de pixel
    optical_depth_055          ground truth (originele, bekende waarde)
    optical_depth_055_masked   modelinput: NaN waar het geleende masker de pixel verbergt
    is_artificially_missing    True waar een bekende waarde verborgen is
    donor_idx_utc              orbit waar het masker vandaan komt

MASK_MODE:
    "same_split"   masker van een willekeurige andere orbit uit hetzelfde bestand
    "donor_file"   masker van een willekeurige orbit uit DONOR_FILE (zelfde bbox!)
"""
import numpy as np
import pandas as pd

BASIS = "mcd19a2_1km_2026-07"
SPLITS = ["train", "val", "test"]
TIME_COL, X_COL, Y_COL = "idx_utc", "idx_lon", "idx_lat"
VALUE_COL = "optical_depth_055"
MASK_MODE = "same_split"                      # "same_split" of "donor_file"
DONOR_FILE = "mcd19a2_1km_2026-06.parquet"    # alleen voor "donor_file"
SEED = 42


def pixel_key(df):
    """Eén geheel getal per pixel. Coördinaten worden op 5 decimalen vergeleken (ca. 1 m)."""
    x = np.rint(df[X_COL].to_numpy(np.float64) * 100_000).astype(np.int64)
    y = np.rint(df[Y_COL].to_numpy(np.float64) * 100_000).astype(np.int64)
    return y * 100_000_000 + x


def load_orbits(path):
    """Lees een parquet-bestand en geef {tijdstip: rijen van die orbit}."""
    df = pd.read_parquet(path)
    if any(name is not None for name in df.index.names):
        df = df.reset_index()  # benoemde index wordt een gewone kolom

    needed = [TIME_COL, X_COL, Y_COL, VALUE_COL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"{path}: kolommen {missing} ontbreken. Aanwezig: {list(df.columns)}")

    df = df[needed].copy()
    df["pixel"] = pixel_key(df)  # zodat orbits snel te vergelijken zijn
    print(f"{path}: {df['pixel'].nunique():,} unieke pixels")
    return dict(tuple(df.groupby(TIME_COL, sort=True)))


def pick_donors(n_target, n_donor, same_split, rng):
    if same_split:
        if n_target < 2:
            raise ValueError("minstens 2 orbits nodig voor same_split")
        d = rng.integers(0, n_target - 1, size=n_target)
        return d + (d >= np.arange(n_target))  # uniform over alle orbits behalve zichzelf
    return rng.integers(0, n_donor, size=n_target)


def build_dataframe(target, donor, same_split, rng):
    target_times, donor_times = list(target), list(donor)
    donors = pick_donors(len(target_times), len(donor_times), same_split, rng)

    parts = []
    for time, d in zip(target_times, donors):
        orbit = target[time]
        orbit = orbit[orbit[VALUE_COL].notna()]  # alleen pixels met ground truth
        if orbit.empty:
            continue

        donor_orbit = donor[donor_times[d]]
        donor_known = donor_orbit.loc[donor_orbit[VALUE_COL].notna(), "pixel"]
        # Verberg wat in de donor ontbreekt (geen rij, of NaN)
        hidden = ~np.isin(orbit["pixel"].to_numpy(), donor_known.to_numpy())

        parts.append(orbit.drop(columns="pixel").assign(**{
            f"{VALUE_COL}_masked": orbit[VALUE_COL].mask(hidden),
            "is_artificially_missing": hidden,
            "donor_idx_utc": donor_times[d],
        }))

    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    if MASK_MODE not in ("same_split", "donor_file"):
        raise ValueError(f"onbekende MASK_MODE {MASK_MODE!r}")
    same_split = MASK_MODE == "same_split"
    donor_orbits = None if same_split else load_orbits(DONOR_FILE)

    for i, split in enumerate(SPLITS):
        orbits = load_orbits(f"{BASIS}_{split}.parquet")
        df = build_dataframe(orbits, orbits if same_split else donor_orbits,
                             same_split, np.random.default_rng([SEED, i]))
        output = f"{BASIS}_{split}_masked.parquet"
        df.to_parquet(output, index=False)
        print(f"{split:5s}: {len(df):,} bekende pixels, "
              f"{df['is_artificially_missing'].mean():.1%} kunstmatig verborgen -> {output}")
