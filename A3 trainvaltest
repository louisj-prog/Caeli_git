# In dit script splitten we de data in 3e, een train set waarmee we het model trainen. Een validatieset, waarmee we de parameter van het model finetunen.
# En een testsset, waarmee we het model kunnen evalueren.

"""Splits de MODIS AOD-data per dag in train (80%), validatie (10%) en test (10%).

Geheugenvriendelijk: het bestand wordt nooit in zijn geheel ingelezen. Eerst lezen we alleen de
tijdkolom (in batches) om de unieke dagen te vinden. Daarna lezen we de data batch voor batch en
schrijven elke batch meteen naar het juiste uitvoerbestand (train/val/test).
"""
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

INVOER = "mcd19a2_1km_2026-6_2026-11.parquet"
TIJD_KOLOM = "idx_utc"
SEED = 42
BATCH_RIJEN = 2_000_000   # rijen per batch; kleiner maken als je toch nog geheugenproblemen krijgt

pf = pq.ParquetFile(INVOER)
if TIJD_KOLOM not in pf.schema_arrow.names:      # kolom, of index die als kolom is opgeslagen
    raise KeyError(f"'{TIJD_KOLOM}' niet gevonden. Kolommen: {pf.schema_arrow.names}")
totaal = pf.metadata.num_rows


def dag_van(kolom):
    """Arrow-tijdkolom -> numpy datetime64[ns] met de dag (middernacht) van elke rij."""
    return pc.floor_temporal(kolom, unit="day").to_numpy(zero_copy_only=False).astype("datetime64[ns]")


# ---------------------------------------------------------- 1. unieke dagen (alleen de tijdkolom, per batch)
per_batch = [np.unique(dag_van(b.column(TIJD_KOLOM)))
             for b in pf.iter_batches(batch_size=BATCH_RIJEN, columns=[TIJD_KOLOM])]
dagen = np.unique(np.concatenate(per_batch))
dagen = dagen[~np.isnat(dagen)]                  # gesorteerd, zonder lege tijden

if len(dagen) < 10:
    raise ValueError(
        f"Maar {len(dagen)} unieke dag(en) gevonden. Controleer TIJD_KOLOM "
        "en het datumformaat, of download een langere periode."
    )

# ---------------------------------------------------------- 2. dagen verdelen (alle metingen van een dag in dezelfde set)
dagen_gesorteerd = dagen.copy()
np.random.default_rng(SEED).shuffle(dagen)

n_train = round(0.8 * len(dagen))
n_val = round(0.1 * len(dagen))

splits = {
    "train": dagen[:n_train],
    "val": dagen[n_train:n_train + n_val],
    "test": dagen[n_train + n_val:],
}
namen = list(splits)
split_van_dag = np.full(len(dagen_gesorteerd), -1)          # per dag (gesorteerd): 0 train, 1 val, 2 test
for nr, naam in enumerate(namen):
    split_van_dag[np.searchsorted(dagen_gesorteerd, splits[naam])] = nr

# ---------------------------------------------------------- 3. data per batch wegschrijven
uitvoer = {naam: INVOER.replace(".parquet", f"_{naam}.parquet") for naam in namen}
aantal = dict.fromkeys(namen, 0)
schrijvers = {}
try:
    for batch in pf.iter_batches(batch_size=BATCH_RIJEN):
        tabel = pa.Table.from_batches([batch]).replace_schema_metadata(pf.schema_arrow.metadata)
        d = dag_van(batch.column(TIJD_KOLOM))
        pos = np.clip(np.searchsorted(dagen_gesorteerd, d), 0, len(dagen_gesorteerd) - 1)
        nr = np.where(dagen_gesorteerd[pos] == d, split_van_dag[pos], -1)
        for i, naam in enumerate(namen):
            masker = nr == i
            if not masker.any():
                continue
            deel = tabel.filter(pa.array(masker))
            if naam not in schrijvers:
                schrijvers[naam] = pq.ParquetWriter(uitvoer[naam], deel.schema)
            schrijvers[naam].write_table(deel)
            aantal[naam] += deel.num_rows
finally:
    for w in schrijvers.values():
        w.close()

for naam, dagen_split in splits.items():
    print(
        f"{naam:5s}: {len(dagen_split):2d} dagen, {aantal[naam]:,} rijen "
        f"({aantal[naam] / totaal:.1%}) -> {uitvoer[naam]}"
    )
