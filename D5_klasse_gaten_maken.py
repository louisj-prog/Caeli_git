# =========================================================
# CAELI - Testdataset met klassen van realistische gaten
#
# 1. Verzamel alle echte gaten (gemeten, maar geen Best quality) uit train, val EN test
#    en deel ze in op diepte d_max:
#    spikkel <= 2 < klein <= 5 < middel <= 15 < groot <= 40 < wolkveld (km).
#    Van train/val wordt alleen de VORM van de gaten gebruikt, geen AOD-waarden.
# 2. Budget per klasse = 90e percentiel van het echte aandeel over alle orbits (train+val+test).
# 3. Plak per doel-orbit (alleen testset) en per klasse gaten uit andere orbits op plekken met data.
# 4. Masker: leg het gatenpatroon van een bijna lege testorbit over het doel.
# Output: per pixel met data (alleen testset) de echte AOD + per klasse verborgen_k (True = verborgen),
#         afstand_k en gat_k (nummer van het geplakte gat, -1 = niet verborgen).
# Model per klasse k: input = optical_depth_055_original met NaN waar verborgen_k True is.
# =========================================================
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import ndimage
from scipy.signal import fftconvolve

BASIS = "mcd19a2_1km_2026-6_2026-11"
TEST = f"{BASIS}_test.parquet"
BIBLIOTHEEK_UIT = [f"{BASIS}_train.parquet", f"{BASIS}_val.parquet"]   # alleen voor de vorm van gaten
UITVOER = "MODIS_Jun_Nov_Test_Gatklassen.parquet"
SEED = 42

# Instellingen (zie bijlage)
KLASSE_GRENZEN = [2, 5, 15, 40]       # diepte d_max in km
KLASSEN = ["spikkel", "klein", "middel", "groot", "wolkveld"]
MIN_DATA = 0.25           # doel heeft >= 25% van de data van de volste orbit
MIN_OP_DATA = 0.8         # geplakt gat ligt voor >= 80% op data
BUDGET_PERCENTIEL = 90    # budget per klasse = 90e percentiel van het echte aandeel ...
MAX_BUDGET = 0.4          # ... maar nooit meer dan 40% van de data van het doel
MAX_GEBRUIK = 2           # elk gat hoogstens 2 keer plakken
AFSTAND_KM = 2            # geplakte gaten liggen minstens 2 km uit elkaar
MAX_RAND_AANDEEL = 0.1    # randgat mag mee als <= 10% van de omtrek aan de rand ligt
NEK_KM, MIN_A_DEEL = 3, 20                      # randgaten splitsen op smalle stukken
KNIP_KM, MIN_DATA_IN_VAK, MAX_DMAX_KNIP = 100, 0.1, 5   # grote randgaten in vakken knippen
MIN_A_DUBBEL, MAX_OVERLAP_DUBBEL = 50, 0.5      # zelfde wolk in een orbit van dezelfde dag
GERICHT_KM2, POGINGEN = 200, 300                # grote gaten: alle plekken uitrekenen; kleine: gokken
MAX_MISLUKT, MAX_GATEN_PROBEREN = 200, 3000     # wanneer stoppen met zoeken
MIN_DATA_MASKER = 0.01    # masker-donor heeft >= 1% van de data van de volste orbit

N_RIJ, N_KOL = 600, 772   # 1 km-raster voor 50-55°N, 0-10°E
rng = np.random.default_rng(SEED)
KOLOMMEN = ["idx_utc", "idx_lat", "idx_lon", "aod_qa", "optical_depth_055"]


def raster(lat, lon):
    rij = np.rint((55 - lat) * 120 - 0.5).astype(int)
    kol = np.rint(lon * np.cos(np.radians(lat)) * 120 - 0.5).astype(int)
    binnen = (rij >= 0) & (rij < N_RIJ) & (kol >= 0) & (kol < N_KOL)
    return rij * N_KOL + kol, binnen


# ---------------------------------------------------------- 1. inlezen
def lees(bestand, bewaar_data):
    """Per orbit: kaart met gemeten pixels, gatpixels en Best-pixels. Bij de testset ook de data zelf."""
    gemeten, gat_kaart, best, delen = {}, {}, {}, []
    for batch in pq.ParquetFile(bestand).iter_batches(batch_size=2_000_000,
                                                      columns=None if bewaar_data else KOLOMMEN):
        d = batch.to_pandas()
        if "idx_utc" not in d.columns:
            d = d.reset_index()
        d = d.dropna(subset=["aod_qa"])
        d["idx_utc"] = pd.to_datetime(d["idx_utc"])
        qa = d["aod_qa"].astype("int64").to_numpy()
        cel, binnen = raster(d["idx_lat"].to_numpy(), d["idx_lon"].to_numpy())
        is_gemeten = binnen & ((qa & 0b111) != 0)                       # binnen de swath
        is_best = (((qa >> 8) & 0b1111) == 0) & d["optical_depth_055"].notna().to_numpy()
        for o, r in d.groupby("idx_utc").indices.items():
            o = pd.Timestamp(o)
            for kaart in (gemeten, gat_kaart, best):
                kaart.setdefault(o, np.zeros(N_RIJ * N_KOL, bool))
            gemeten[o][cel[r][is_gemeten[r]]] = True
            gat_kaart[o][cel[r][is_gemeten[r] & ~is_best[r]]] = True
            best[o][cel[r][binnen[r] & is_best[r]]] = True
        if bewaar_data:
            delen.append(d[is_best])
    return gemeten, gat_kaart, best, delen


# ---------------------------------------------------------- 2. bibliotheek van echte gaten
def gaten_van(o, gat_vlak, gemeten_vlak, data_vlak):
    g = gat_vlak.reshape(N_RIJ, N_KOL)
    lab, n = ndimage.label(g, structure=np.ones((3, 3)))
    rand = ndimage.binary_dilation(np.pad(~gemeten_vlak.reshape(N_RIJ, N_KOL), 1, constant_values=True))[1:-1, 1:-1] & g
    dat = data_vlak.reshape(N_RIJ, N_KOL)
    gem = gemeten_vlak.reshape(N_RIJ, N_KOL)
    gaten = []

    def voeg_toe(rij, kol):
        m = np.zeros((rij.max() - rij.min() + 1, kol.max() - kol.min() + 1), bool)
        m[rij - rij.min(), kol - kol.min()] = True
        gaten.append(dict(bron=o, rij=rij, kol=kol, A=int(m.sum()),
                          dmax=float(ndimage.distance_transform_edt(np.pad(m, 1)).max())))

    def rand_aandeel(rij, kol):
        m = np.zeros((rij.max() - rij.min() + 3, kol.max() - kol.min() + 3), bool)
        m[rij - rij.min() + 1, kol - kol.min() + 1] = True
        return rand[rij, kol].sum() / (m & ~ndimage.binary_erosion(m)).sum()

    for nr, s in enumerate(ndimage.find_objects(lab), start=1):
        eigen = lab[s] == nr
        rij, kol = np.nonzero(eigen)
        rij, kol = rij + s[0].start, kol + s[1].start
        if not rand[rij, kol].any() or rand_aandeel(rij, kol) <= MAX_RAND_AANDEEL:
            voeg_toe(rij, kol)                                      # heel gat (vorm bekend)
            continue
        # Randgat: splitsen op smalle verbindingen, delen die de rand (bijna) niet raken bewaren
        kern = ndimage.binary_erosion(np.pad(eigen, 1), np.ones((3, 3)), iterations=NEK_KM)[1:-1, 1:-1]
        klab, nk = ndimage.label(kern, structure=np.ones((3, 3)))
        if nk >= 2:
            afst, (ir, ik) = ndimage.distance_transform_edt(klab == 0, return_indices=True)
            deel = np.where(afst <= NEK_KM + 1, klab[ir, ik], 0)[eigen]
            rest = deel == 0
            for d_nr in range(1, nk + 1):
                x = deel == d_nr
                if x.sum() >= MIN_A_DEEL and rand_aandeel(rij[x], kol[x]) <= MAX_RAND_AANDEEL:
                    voeg_toe(rij[x], kol[x])
                else:
                    rest |= x
            rij, kol = rij[rest], kol[rest]
            if len(rij) == 0 or (np.ptp(rij) < KNIP_KM and np.ptp(kol) < KNIP_KM):
                continue
        elif eigen.shape[0] <= KNIP_KM and eigen.shape[1] <= KNIP_KM:
            continue                                                # klein randgat: vorm onbekend
        # Groot randgat: vakken van 100 x 100 km bewaren die de rand niet raken, met data ertussen
        vak = (rij // KNIP_KM) * 1000 + kol // KNIP_KM
        for v in np.unique(vak):
            x = vak == v
            if rand[rij[x], kol[x]].any():
                continue
            sl = (slice(v // 1000 * KNIP_KM, (v // 1000 + 1) * KNIP_KM), slice(v % 1000 * KNIP_KM, (v % 1000 + 1) * KNIP_KM))
            if gem[sl].sum() and dat[sl].sum() / gem[sl].sum() >= MIN_DATA_IN_VAK:
                voeg_toe(rij[x], kol[x])
                if gaten[-1]["dmax"] > MAX_DMAX_KNIP:              # massieve wolk: niet bewaren
                    gaten.pop()
    return gaten


# Train en val: alleen gaten (vorm) en aantal gemeten pixels per orbit bewaren, de kaarten weer weggooien
bibliotheek, n_gemeten = [], {}
for bestand in BIBLIOTHEEK_UIT:
    gm, gk, bs, _ = lees(bestand, bewaar_data=False)
    for o in sorted(gk):
        bibliotheek += gaten_van(o, gk[o], gm[o], bs[o])
        n_gemeten[o] = gm[o].sum()
    print(f"{bestand}: {len(gk)} orbits, bibliotheek nu {len(bibliotheek):,} gaten")
    del gm, gk, bs

# Test: alles bewaren, hier wordt op geplakt
gemeten, gat_kaart, _, delen = lees(TEST, bewaar_data=True)
data = pd.concat(delen, ignore_index=True).sort_values(["idx_utc", "idx_lat", "idx_lon"]).reset_index(drop=True)
del delen
cellen, binnen = raster(data["idx_lat"].to_numpy(), data["idx_lon"].to_numpy())
orbit_rijen = data.groupby("idx_utc").indices
orbits = sorted(orbit_rijen)
heeft_data = {}
for o in orbits:
    i = orbit_rijen[o][binnen[orbit_rijen[o]]]
    heeft_data[o] = np.zeros(N_RIJ * N_KOL, bool)
    heeft_data[o][cellen[i]] = True
n_data = {o: heeft_data[o].sum() for o in orbits}
for o in sorted(gat_kaart):
    bibliotheek += gaten_van(o, gat_kaart[o], gemeten[o], heeft_data.get(o, np.zeros(N_RIJ * N_KOL, bool)))
    n_gemeten[o] = gemeten[o].sum()
print(f"Testset: {len(data):,} pixels met data in {len(orbits)} orbits")
print(f"Bibliotheek uit {len(n_gemeten)} orbits (train + val + test)\n")

# Dubbele gaten weg: zelfde wolk in een eerdere orbit van dezelfde dag (overlap >= 50%)
bibliotheek.sort(key=lambda g: g["bron"])
houden, dag = [], None
for g in bibliotheek:
    if g["bron"].normalize() != dag:
        dag, eigenaar, eerder_A = g["bron"].normalize(), np.full(N_RIJ * N_KOL, -1), {}
    c = g["rij"] * N_KOL + g["kol"]
    if g["A"] >= MIN_A_DUBBEL:
        e = eigenaar[c][eigenaar[c] >= 0]
        if len(e):
            ids, n = np.unique(e, return_counts=True)
            if n.max() / (g["A"] + eerder_A[ids[n.argmax()]] - n.max()) >= MAX_OVERLAP_DUBBEL:
                continue
        eerder_A[len(eerder_A)] = g["A"]
        eigenaar[c] = len(eerder_A) - 1
    houden.append(g)
bibliotheek = houden

kenmerken = pd.DataFrame([{k: g[k] for k in ("bron", "A", "dmax")} for g in bibliotheek])
kenmerken["klasse"] = pd.cut(kenmerken["dmax"], [0] + KLASSE_GRENZEN + [np.inf],
                             labels=KLASSEN, include_lowest=True).astype(str)
print(kenmerken.groupby("klasse").agg(aantal=("A", "size"), A_km2=("A", "median"),
                                       dmax_km=("dmax", "median")).reindex(KLASSEN).to_string())

# Budget per klasse: 90e percentiel van (gatpixels van de klasse / gemeten pixels) over alle orbits
n_gemeten = pd.Series(n_gemeten)
n_gemeten = n_gemeten[n_gemeten > 0]
aandeel = (kenmerken.groupby(["bron", "klasse"])["A"].sum().unstack(fill_value=0)
           .reindex(index=n_gemeten.index, columns=KLASSEN, fill_value=0).div(n_gemeten, axis=0))
BUDGET = {k: min(np.percentile(aandeel[k], BUDGET_PERCENTIEL), MAX_BUDGET) for k in KLASSEN}
print("\nBudget per klasse:", {k: f"{v:.1%}" for k, v in BUDGET.items()})


# ---------------------------------------------------------- 3. gaten plakken (alleen op testorbits)
per_klasse = {k: np.flatnonzero(kenmerken["klasse"].to_numpy() == k) for k in KLASSEN}
gebruikt = np.zeros(len(bibliotheek), int)
rondom = ndimage.generate_binary_structure(2, 2)


def plaats(doel, klasse):
    hd = heeft_data[doel].reshape(N_RIJ, N_KOL)
    data_cellen = np.argwhere(hd)
    max_px = min(BUDGET[klasse] * gemeten[doel].sum(), MAX_BUDGET * n_data[doel])
    weg = np.zeros((N_RIJ, N_KOL), bool)
    bezet = np.zeros((N_RIJ, N_KOL), bool)                         # geplakte gaten + 2 km eromheen
    gat_nr = np.full((N_RIJ, N_KOL), -1, dtype=np.int32)           # welk gat waar geplakt is
    kandidaten = [g for g in rng.permutation(per_klasse[klasse])
                  if bibliotheek[g]["bron"] != doel and gebruikt[g] < MAX_GEBRUIK]
    kandidaten.sort(key=lambda g: gebruikt[g])                     # minst gebruikte eerst
    geplaatst = mislukt = 0
    for g in kandidaten[:MAX_GATEN_PROBEREN]:
        if weg.sum() >= max_px or mislukt >= MAX_MISLUKT:
            break
        gat = bibliotheek[g]
        rij, kol = gat["rij"] - gat["rij"].min(), gat["kol"] - gat["kol"].min()
        stand = rng.integers(8)                                    # draaien / spiegelen
        if stand & 1:
            rij, kol = kol, rij
        if stand & 2:
            rij = rij.max() - rij
        if stand & 4:
            kol = kol.max() - kol
        # het eerste gat mag tot 40% (zodat ook een groot gat past), daarna binnen het budget
        if gat["A"] > (MAX_BUDGET * n_data[doel] if geplaatst == 0 else max_px - weg.sum()):
            continue
        r2 = None
        if gat["A"] >= GERICHT_KM2:                                # groot gat: alle plekken uitrekenen
            m = np.zeros((rij.max() + 1, kol.max() + 1))
            m[rij, kol] = 1
            if m.shape[0] <= N_RIJ and m.shape[1] <= N_KOL:
                op_data = fftconvolve(hd.astype(float), m[::-1, ::-1], mode="valid")
                overlap = fftconvolve(bezet.astype(float), m[::-1, ::-1], mode="valid") if bezet.any() else 0
                past = np.argwhere((op_data >= MIN_OP_DATA * gat["A"] - 0.5) & (overlap < 0.5))
                if len(past):
                    pr, pk = past[rng.integers(len(past))]
                    r2, k2 = rij + pr, kol + pk
        else:                                                      # klein gat: willekeurige plekken
            mr, mk = int(rij.mean()), int(kol.mean())
            for _ in range(POGINGEN):
                ar, ak = data_cellen[rng.integers(len(data_cellen))]
                a2, b2 = rij + ar - mr, kol + ak - mk
                if (a2.min() >= 0 and b2.min() >= 0 and a2.max() < N_RIJ and b2.max() < N_KOL
                        and hd[a2, b2].mean() >= MIN_OP_DATA and not bezet[a2, b2].any()):
                    r2, k2 = a2, b2
                    break
        if r2 is None:
            mislukt += 1
            continue
        op = hd[r2, k2]
        weg[r2[op], k2[op]] = True
        gat_nr[r2[op], k2[op]] = g
        stuk = np.zeros((N_RIJ, N_KOL), bool)
        stuk[r2, k2] = True
        bezet |= ndimage.binary_dilation(stuk, rondom, iterations=AFSTAND_KM)
        gebruikt[g] += 1
        geplaatst += 1
        mislukt = 0
    return weg, gat_nr


doelen = sorted(o for o in orbits if n_data[o] >= MIN_DATA * max(n_data.values()))
donors = [o for o in orbits if o not in doelen and n_data[o] >= MIN_DATA_MASKER * max(n_data.values())]
donors = [donors[i] for i in rng.permutation(len(donors))]
VERSIES = KLASSEN + (["masker"] if donors else [])
verborgen = {k: np.zeros(len(data), bool) for k in VERSIES}
afstand = {k: np.full(len(data), np.nan, dtype=np.float32) for k in VERSIES}
gat_id = {k: np.full(len(data), -1, dtype=np.int32) for k in KLASSEN}   # nummer van het geplakte gat

print(f"\n{len(doelen)} doel-orbits, gaten plakken...")
for nr, doel in enumerate([doelen[i] for i in rng.permutation(len(doelen))]):
    hd = heeft_data[doel].reshape(N_RIJ, N_KOL)
    i = orbit_rijen[doel][binnen[orbit_rijen[doel]]]
    regel = []
    for k in VERSIES:
        if k == "masker":
            weg = hd & ~heeft_data[donors[nr % len(donors)]].reshape(N_RIJ, N_KOL)
        else:
            weg, gat_nr = plaats(doel, k)
        j = i[weg.ravel()[cellen[i]]]
        if k != "masker":
            gat_id[k][j] = gat_nr.ravel()[cellen[j]]
        verborgen[k][j] = True
        afstand[k][j] = ndimage.distance_transform_edt(~(hd & ~weg)).ravel()[cellen[j]]
        regel.append(f"{k} {len(j) / n_data[doel]:.0%}")
    print(f"  {doel:%Y-%m-%d %H:%M}: " + " | ".join(regel))


# ---------------------------------------------------------- 4. opslaan
data = data.rename(columns={"optical_depth_055": "optical_depth_055_original"})
data["set"] = "test"
for k in VERSIES:
    data[f"verborgen_{k}"] = verborgen[k]
    data[f"afstand_{k}"] = afstand[k]
    if k != "masker":
        data[f"gat_{k}"] = gat_id[k]                # -1 = niet verborgen
data.to_parquet(UITVOER, index=False)
print(f"\nOpgeslagen: {UITVOER} ({len(data):,} rijen, {len(orbits)} orbits, {len(doelen)} doel-orbits)")
