# In dit script splitten we de data in 3e, een train set waarmee we het model trainen. Een validatieset, waarmee we de parameter van het model finetunen.
# En een testsset, waarmee we het model kunnen evalueren.

"""Splits de MODIS AOD-data per dag in train (80%), validatie (10%) en test (10%)."""
import numpy as np
import pandas as pd

INVOER = "mcd19a2_1km_2026-07.parquet"
TIJD_KOLOM = "idx_utc"  
SEED = 42            

dataset = pd.read_parquet(INVOER)

# Zoek de tijd in de kolommen of in de index
if TIJD_KOLOM in dataset.columns:
    tijd = dataset[TIJD_KOLOM]
elif TIJD_KOLOM in dataset.index.names:
    tijd = dataset.index.get_level_values(TIJD_KOLOM)
else:
    raise KeyError(
        f"'{TIJD_KOLOM}' niet gevonden. Kolommen: {list(dataset.columns)}, "
        f"index: {list(dataset.index.names)}"
    )

# Alle metingen van dezelfde dag komen in dezelfde set
dag = pd.to_datetime(np.asarray(tijd)).normalize()
dagen = np.array(dag.unique().sort_values())

if len(dagen) < 10:
    raise ValueError(
        f"Maar {len(dagen)} unieke dag(en) gevonden. Controleer TIJD_KOLOM "
        "en het datumformaat, of download een langere periode."
    )

np.random.default_rng(SEED).shuffle(dagen)

n_train = round(0.8 * len(dagen))
n_val = round(0.1 * len(dagen))

splits = {
    "train": dagen[:n_train],
    "val": dagen[n_train:n_train + n_val],
    "test": dagen[n_train + n_val:],
}

for naam, dagen_split in splits.items():
    deel = dataset[dag.isin(dagen_split)]
    uitvoer = INVOER.replace(".parquet", f"_{naam}.parquet")
    deel.to_parquet(uitvoer)
    print(
        f"{naam:5s}: {len(dagen_split):2d} dagen, {len(deel):,} rijen "
        f"({len(deel) / len(dataset):.1%}) -> {uitvoer}"
    )
