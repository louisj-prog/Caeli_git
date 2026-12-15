import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

months = pd.period_range("2026-6", "2026-11", freq="M")
bestanden = [f"modis_{m}.parquet" for m in months]
UITVOER = "mcd19a2_1km_2026-6_2026-11.parquet"

schema = pq.ParquetFile(bestanden[0]).schema_arrow
with pq.ParquetWriter(UITVOER, schema) as w:
    for b in bestanden:
        pf = pq.ParquetFile(b)
        for batch in pf.iter_batches(batch_size=2_000_000):
            tabel = pa.Table.from_batches([batch]).select(schema.names).cast(schema)
            w.write_table(tabel)
        print(b, f"{pf.metadata.num_rows:,} rijen")

print("Kolommen:", schema.names)
