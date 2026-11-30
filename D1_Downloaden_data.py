# In dit script laden we de MODIS data in, hierbij kan je de datum aanpassen om 
# meer of minder data te downloaden.

import pandas as pd
from caeli_data import Repository


Repository(api_key="ck_7RvFU6OtqbM1RWka0tvDolE2qIKbGjwa62C38JFAPzf68").download(
    "earthdata_mcd19a2_1km", "mcd19a2_1km_2026-07.parquet",
    regions="N_EU", bbox=(0, 50, 9.99999, 54.99999), period="2026-07",
    columns=["aod_qa", "aod_uncertainty", "optical_depth_055"], progress=print)

dataset = pd.read_parquet("mcd19a2_1km_2026-07.parquet")
dataset.head()

# FILTREREN OP 0000 AOD_QA
