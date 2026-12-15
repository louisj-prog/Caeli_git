import pandas as pd
from caeli_data import Repository
months = pd.period_range("2026-6", "2026-11", freq="M")

repo = Repository(api_key="ck_7RvFU6OtqbM1RWka0tvDolE2qIKbGjwa62C38JFAPzf68")

# In dit script laden we de MODIS data in, hierbij kan je de datum aanpassen om 
# meer of minder data te downloaden.

modis_dfs = []

for month in months:
    period = str(month)
    filename = f"modis_{period}.parquet"

    repo.download(
        "earthdata_mcd19a2_1km", 
        filename,
        regions="N_EU",
        bbox=(0, 50, 9.99999, 54.99999),
        period=period,
        columns=["aod_qa", "aod_uncertainty", "optical_depth_055"],
        progress=print
    )

    df = pd.read_parquet(filename)
    modis_dfs.append(df)

# Combineer alle maanden
