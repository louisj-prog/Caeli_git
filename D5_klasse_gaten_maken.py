# =========================================================
# CAELI - Testdataset met KLASSEN van realistische gaten (juli 2026)
#
# Idee: we verzamelen ALLE echte gaten uit de data (wolken, wolkranden, meetfouten/blokken,
# kust, glint, ...) in een bibliotheek, beschrijven elk gat wiskundig en delen ze in klassen in
# op diepte (hoe ver het verste punt van data ligt). Daarna krijgt elke doel-orbit voor ELKE klasse
# een eigen versie met gaten uit die klasse, verschoven naar plekken waar het doel data heeft.
# Zo test je alle klassen op precies dezelfde orbits en zie je welk model per klasse het best werkt.
#
# Wiskundige beschrijving per gat G (aaneengesloten gatpixels, 8-buren, 1 pixel = 1 km²):
#   A     = |G|                                   oppervlakte (km²)
#   d_max = max_{p in G} min_{q not in G} |p - q| diepte: afstand verste punt tot de rand van het gat (km)
#   oorzaak = meest voorkomende QA-reden in G: wolk / wolkrand / glint / kust_water / overig
# Gaten die de swath-rand raken vallen af; alleen als zo'n gat groter is dan 100 x 100 km worden de
# vakken van 100 x 100 km bewaard die de rand niet raken, voor >= 10% uit data bestaan en waarin
# het gat gespikkeld is (diepte <= 5 km): zones met stippen en blokken.
# Een gat dat de rand wel raakt, mag toch mee als hoogstens 10% van zijn omtrek aan de rand ligt
# (de vorm is dan bijna helemaal bekend).
# Plakken: per doel en per klasse gaten uit de bibliotheek (van andere orbits) plakken tot het
# budget op is. Budget per klasse = 90e percentiel van het echte aandeel van die klasse, nooit meer
# dan 40% van de data van het doel. Elk gat hoogstens 2 keer. Geplakte gaten liggen minstens 2 km van elkaar.
# Extra versie 'masker': het HELE gatenpatroon van een bijna lege orbit (geen doel) wordt op dezelfde plek
# over het doel gelegd. Alle data van het doel waar de donor geen data had, wordt verborgen. Zo test je
# bijna lege kaarten (70-95% verborgen), zoals op een echte bewolkte dag.
# Klassen op diepte d_max (km): 1 spikkel <= 2 < 2 klein <= 5 < 3 middel <= 15 < 4 groot <= 40 < 5 wolkveld
#
# Input:  de lokaal opgeslagen ONGEFILTERDE data (map met CSV's of één CSV), zie ONGEFILTERD
# Output: MODIS_Juli_Gatklassen.csv, één rij per pixel met data (Best quality). Kolommen:
#   originele kolommen, optical_depth_055_original (waarheid), set (train/val/test op datum), en
#   per klasse (spikkel, klein, middel, groot, wolkveld), bv. voor "middel":
#     verborgen_middel   True = in de versie "middel" verborgen
#     donor_middel, oorzaak_middel, A_middel, dmax_middel
#                        kenmerken van het originele gat
#     afstand_middel     afstand tot zichtbare data in die versie (km)
#
# Afspraken voor het team:
#   - Per klasse k: input = optical_depth_055_original met NaN waar verborgen_k True is;
#     voorspellen en scoren op de pixels met verborgen_k == True. Zo draai je elk model 5 keer.
#   - Met dezelfde SEED en dezelfde data krijgt iedereen exact hetzelfde resultaat.
# =========================================================
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.signal import fftconvolve
import pyarrow.parquet as pq

# Waar staat de ongefilterde data? Een map met CSV's (bv. één per dag) of één groot CSV-bestand
ONGEFILTERD = r"mcd19a2_1km_2026-07.parquet"
OUTPUT_CSV = "MODIS_Juli_Gatklassen.csv"

TRAIN_TOT = "2026-07-20"    # train: t/m 20 juli
VAL_TOT = "2026-07-25"      # val: 21 t/m 25 juli, test: 26 t/m 31 juli
SEED = 42

# Vast 1 km MODIS-raster voor het gebied 50-55°N, 0-10°E
N_RIJ, N_KOL = 600, 772
OORZAKEN = ["", "wolk", "wolkrand", "glint", "kust_water", "overig"]   # code 0 = geen gat

def raster(lat, lon):
    rij = np.rint((55 - lat) * 120 - 0.5).astype(int)
    kol = np.rint(lon * np.cos(np.radians(lat)) * 120 - 0.5).astype(int)
    binnen = (rij >= 0) & (rij < N_RIJ) & (kol >= 0) & (kol < N_KOL)
    return rij * N_KOL + kol, binnen

# =========================================================
# 1. ONGEFILTERDE DATA LOKAAL INLEZEN (in stukken), PER OVERVLUCHT VERWERKEN
#    Per overvlucht slaan we op:
#      - gemeten: pixels binnen de swath (wolkmasker != 000)
#      - oorzaak: per gatpixel (gemeten, maar geen Best quality-AOD) de reden volgens de QA-bits
#      - de Best quality-pixels zelf (= de data waarin we gaten maken)
# =========================================================
bestanden = (sorted(glob.glob(os.path.join(ONGEFILTERD, "*.parquet"))) if os.path.isdir(ONGEFILTERD)
             else [ONGEFILTERD])
if not bestanden or not os.path.exists(bestanden[0]):
    raise FileNotFoundError(f"Geen Parquet-bestanden gevonden op {ONGEFILTERD}")
print(f"Inlezen uit {len(bestanden)} bestand(en)...")

gemeten, oorzaak = {}, {}                        # per overvlucht: platte kaart
best_delen = []
for bestand in bestanden:
    for batch in pq.ParquetFile(bestand).iter_batches(batch_size=2_000_000):  # in stukken, past in het geheugen
        dag = batch.to_pandas()
        dag = dag.dropna(subset=["aod_qa"])
        dag["idx_utc"] = pd.to_datetime(dag["idx_utc"])
        qa = dag["aod_qa"].astype("int64").values
        wm = qa & 0b111                          # bits 0-2: wolkmasker (000 = buiten de swath)
        qa_aod = (qa >> 8) & 0b1111              # bits 8-11: 0000 = Best
        cel, binnen = raster(dag["idx_lat"].values, dag["idx_lon"].values)
        is_gemeten = binnen & (wm != 0)
        is_best = (qa_aod == 0) & dag["optical_depth_055"].notna().values
        # Reden per gatpixel (volgorde bepaalt voorrang)
        reden = np.full(len(dag), 5, np.uint8)                               # overig
        reden[np.isin(qa_aod, [3, 4])] = 2                                   # wolkrand
        reden[np.isin(qa_aod, [1, 10]) | (wm == 7)] = 4                      # kust / water
        reden[np.isin(qa_aod, [8, 9])] = 3                                   # glint
        reden[np.isin(wm, [2, 3, 5])] = 1                                    # wolk (masker)
        reden[~(is_gemeten & ~is_best)] = 0                                  # geen gat

        for o, rijen in dag.groupby("idx_utc").indices.items():      # elke overvlucht apart
            o = pd.Timestamp(o)
            if o not in gemeten:                 # een overvlucht kan over twee stukken verdeeld zijn
                gemeten[o] = np.zeros(N_RIJ * N_KOL, bool)
                oorzaak[o] = np.zeros(N_RIJ * N_KOL, np.uint8)
            gemeten[o][cel[rijen][is_gemeten[rijen]]] = True
            g = rijen[reden[rijen] > 0]
            oorzaak[o][cel[g]] = reden[g]

        best = dag[is_best].copy()               # zelfde filter als MODIS_Juli.csv
        best["qa_aod_flag"] = 0
        best["datum"] = best["idx_utc"].dt.strftime("%Y-%m-%d")
        best_delen.append(best)
        del dag
    print(f"  {os.path.basename(bestand)} klaar")
print(f"{len(gemeten)} overvluchten ingelezen")

# =========================================================
# 2. DATA WAARIN WE GATEN MAKEN (Best quality, alle overvluchten)
# =========================================================
data = pd.concat(best_delen, ignore_index=True).sort_values(["idx_utc", "idx_lat", "idx_lon"])
data = data.reset_index(drop=True)
del best_delen
cellen, binnen = raster(data["idx_lat"].values, data["idx_lon"].values)
orbit_rijen = data.groupby("idx_utc").indices
orbits = sorted(orbit_rijen)
heeft_data = {}
for o in orbits:
    m = np.zeros(N_RIJ * N_KOL, bool)
    i = orbit_rijen[o]
    m[cellen[i][binnen[i]]] = True
    heeft_data[o] = m
n_data = {o: heeft_data[o].sum() for o in orbits}
print(f"\n{len(data):,} pixels met data in {len(orbits)} overvluchten")
# =========================================================
# 3. BIBLIOTHEEK VAN ALLE ECHTE GATEN, MET KENMERKEN EN KLASSE
# =========================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage

# Instellingen (hier aanpassen en alleen deze cel opnieuw draaien)
KLASSE_GRENZEN = [2, 5, 15, 40]   # diepte d_max (km): <=2 spikkel, <=5 klein, <=15 middel, <=40 groot, >40 wolkveld
KLASSE_NAMEN = ["1_spikkel", "2_klein", "3_middel", "4_groot", "5_wolkveld"]
MIN_DATA = 0.25                   # doel alleen met >= 25% van de data van de volste overvlucht
MIN_OP_DATA = 0.8                 # geplaatst gat telt alleen als >= 80% ervan op data valt
MIN_A_DUBBEL = 50                 # gaten vanaf deze grootte controleren op dubbelen ...
MAX_OVERLAP_DUBBEL = 0.5          # ... dubbel = overlap (IoU) >= 50% met een gat uit een eerdere orbit van die dag
BUDGET_PERCENTIEL = 90            # budget per klasse = dit percentiel van het echte aandeel van die klasse
                                  # (aandeel = gatpixels van de klasse / gemeten pixels van de orbit)
MAX_BUDGET = 0.4                  # ... maar nooit meer dan 40% van de data van een doel verbergen
MAX_GEBRUIK = 2                   # elk gat hoogstens zo vaak plakken (over alle doelen en klassen)
DRAAIEN = True                    # gaten willekeurig 0/90/180/270 graden draaien en/of spiegelen
AFSTAND_KM = 2                    # minimale afstand tussen geplakte gaten (km), zodat ze niet samengroeien
NEK_KM = 3                        # gaten aan de rand splitsen op verbindingen smaller dan ~2*NEK_KM km
MIN_A_DEEL = 20                   # een gesplitst deel moet minstens zo groot zijn (km²)
MAX_RAND_AANDEEL = 0.1            # gat aan de rand mag mee als hoogstens 10% van zijn omtrek aan de rand ligt
KNIP_KM = 100                     # grote gaten aan de swath-rand worden in vakken van 100 x 100 km geknipt
MIN_DATA_IN_VAK = 0.1             # ... een vak blijft alleen als >= 10% ervan data is
MAX_DMAX_KNIP = 5                 # ... en het stuk gat erin gespikkeld is (diepte <= 5 km)
GERICHT_KM2 = 200                 # gaten vanaf deze grootte: alle passende plekken uitrekenen i.p.v. gokken
POGINGEN = 300                    # kleine gaten: zoveel willekeurige plekken proberen
MAX_MISLUKT = 200                 # stoppen na zoveel gaten achter elkaar die nergens passen
MAX_GATEN_PROBEREN = 3000         # per doel hoogstens zoveel gaten uit de bibliotheek proberen
MASKER = True                     # extra versie 'masker' (heel gatenpatroon van een bijna lege orbit)
MIN_DATA_MASKER = 0.01            # masker-donor heeft minstens 1% van de data van de volste orbit (anders alles weg)
PLOT_PER_ORBIT = False            # per doel een figuur: origineel + één kaart per klasse
rng = np.random.default_rng(SEED)

# data terugzetten naar de staat na het downloaden (voor als een eerdere run hem had aangepast)
if "optical_depth_055" not in data.columns:
    data["optical_depth_055"] = data["optical_depth_055_original"]
data = data.drop(columns=[c for c in data.columns if c.startswith("gat_") or c in [
    "optical_depth_055_original", "optical_depth_055_masked", "is_artificially_missing", "set",
    "donor_orbit", "afstand_tot_data_km"]], errors="ignore")

def gaten_van(o):
    """Alle echte gaten van één overvlucht met hun wiskundige kenmerken.
    Een gat dat de swath-rand of kaartrand niet raakt, wordt altijd heel bewaard.
    Een gat dat de rand wel raakt, mag mee als hoogstens MAX_RAND_AANDEEL van zijn omtrek aan de
    rand ligt. Anders wordt het gesplitst op smalle plekken (zelfde regel per deel). Wat dan
    overblijft valt af (vorm onbekend), behalve als het groter is dan
    KNIP_KM x KNIP_KM: dan wordt het in vakken geknipt en blijven de vakken bewaard die de rand
    niet raken, waarin >= MIN_DATA_IN_VAK van de gemeten pixels data is en waarvan het stuk gat
    een diepte <= MAX_DMAX_KNIP heeft (zones met stippen en blokken). Massieve stukken wolk
    vallen zo af, ook als er naast de wolk data in het vak ligt."""
    g = (oorzaak[o] > 0).reshape(N_RIJ, N_KOL)
    lab, n = ndimage.label(g, structure=np.ones((3, 3)))
    if n == 0:
        return []
    buiten = np.pad(~gemeten[o].reshape(N_RIJ, N_KOL), 1, constant_values=True)
    rand = ndimage.binary_dilation(buiten)[1:-1, 1:-1] & g
    reden = oorzaak[o].reshape(N_RIJ, N_KOL)
    gaten = []

    def voeg_toe(rij, kol, opgeknipt):
        """Beschrijf één gat (of stuk) met de pixels (rij, kol)."""
        r0, k0 = rij.min(), kol.min()
        eigen = np.zeros((rij.max() - r0 + 1, kol.max() - k0 + 1), bool)
        eigen[rij - r0, kol - k0] = True
        A = int(eigen.sum())
        dmax = float(ndimage.distance_transform_edt(np.pad(eigen, 1)).max())  # afstand tot dichtstbijzijnde niet-gat
        gaten.append(dict(
            bron=o, rij=rij, kol=kol, A=A, dmax=dmax,
            oorzaak=OORZAKEN[np.bincount(reden[rij, kol], minlength=6)[1:].argmax() + 1],
            opgeknipt=opgeknipt))

    def rand_aandeel(rij, kol):
        """Welk deel van de omtrek van het gat (pixels met een rechte buur buiten het gat) aan de
        rand ligt (rechte buur niet gemeten of buiten de kaart)."""
        r0, k0 = rij.min(), kol.min()
        eigen = np.zeros((rij.max() - r0 + 3, kol.max() - k0 + 3), bool)
        eigen[rij - r0 + 1, kol - k0 + 1] = True
        omtrek = eigen & ~ndimage.binary_erosion(eigen)
        return rand[rij, kol].sum() / omtrek.sum()

    dat = heeft_data[o].reshape(N_RIJ, N_KOL) if o in heeft_data else np.zeros((N_RIJ, N_KOL), bool)
    gem_b = gemeten[o].reshape(N_RIJ, N_KOL)
    for nr, s in enumerate(ndimage.find_objects(lab), start=1):
        eigen = lab[s] == nr
        rij, kol = np.nonzero(eigen)
        rij, kol = rij + s[0].start, kol + s[1].start
        if not rand[rij, kol].any():                     # heel gat, raakt de rand niet: altijd houden
            voeg_toe(rij, kol, False)
            continue
        if rand_aandeel(rij, kol) <= MAX_RAND_AANDEEL:   # raakt de rand maar een klein beetje: houden
            voeg_toe(rij, kol, False)
            continue
        # Gat raakt de rand: eerst splitsen op smalle verbindingen (bv. een wolk boven land die
        # via een smalle strook vastzit aan de witte zee). Kernen = wat overblijft na NEK_KM km
        # erosie. Een deel = de pixels binnen NEK_KM + 1 km van een kern (bij twee kernen: de
        # dichtstbijzijnde). Delen die de rand (bijna) niet raken worden bewaard; de rest (ook dunne
        # verbindingen) gaat door naar de knipregel hieronder.
        kern = ndimage.binary_erosion(np.pad(eigen, 1), np.ones((3, 3)), iterations=NEK_KM)[1:-1, 1:-1]
        klab, nk = ndimage.label(kern, structure=np.ones((3, 3)))
        if nk >= 2:
            afst_k, (ir, ik) = ndimage.distance_transform_edt(klab == 0, return_indices=True)
            # kern-nummer per pixel; alleen pixels binnen NEK_KM + 1 van hun kern horen bij een deel
            # (morfologische opening), zodat de rand de echte vorm volgt en niet een rechte lijn
            deel = np.where(afst_k <= NEK_KM + 1, klab[ir, ik], 0)[eigen]
            rest = deel == 0                                 # dunne delen en verbindingen
            for d_nr in range(1, nk + 1):
                x = deel == d_nr
                if x.sum() >= MIN_A_DEEL and rand_aandeel(rij[x], kol[x]) <= MAX_RAND_AANDEEL:
                    voeg_toe(rij[x], kol[x], True)
                else:
                    rest |= x
            rij, kol = rij[rest], kol[rest]
            if len(rij) == 0:
                continue
            if rij.max() - rij.min() < KNIP_KM and kol.max() - kol.min() < KNIP_KM:
                continue
        elif eigen.shape[0] <= KNIP_KM and eigen.shape[1] <= KNIP_KM:
            continue                                     # klein gat aan de rand: vorm onbekend
        # Groot gat aan de rand: knippen, maar alleen vakken met data ertussen bewaren
        # (zones met stippen en blokken). Massieve wolkvakken vallen af.
        vak_r, vak_k = rij // KNIP_KM, kol // KNIP_KM
        vak = vak_r * 1000 + vak_k
        for v in np.unique(vak):
            x = vak == v
            if rand[rij[x], kol[x]].any():
                continue
            vr, vk = v // 1000, v % 1000
            sl = (slice(vr * KNIP_KM, (vr + 1) * KNIP_KM), slice(vk * KNIP_KM, (vk + 1) * KNIP_KM))
            n_gem = gem_b[sl].sum()
            if n_gem and dat[sl].sum() / n_gem >= MIN_DATA_IN_VAK:
                voeg_toe(rij[x], kol[x], True)
                if gaten[-1]["dmax"] > MAX_DMAX_KNIP:      # massief stuk wolk, geen gespikkelde zone
                    gaten.pop()
    return gaten

print("Bibliotheek van echte gaten maken...")
bibliotheek = [gat for o in sorted(oorzaak) for gat in gaten_van(o)]

# Dubbele gaten eruit: orbits van dezelfde dag zien vaak dezelfde wolk. Overlapt een gat
# (vanaf MIN_A_DUBBEL km²) voor >= MAX_OVERLAP_DUBBEL (IoU) met een gat uit een eerdere orbit
# van dezelfde dag, dan telt het als hetzelfde gat en valt het af.
houden, eigenaar, huidige_dag = [], None, None
for gat in bibliotheek:                                  # bibliotheek staat op tijd gesorteerd
    if gat["bron"].normalize() != huidige_dag:
        huidige_dag = gat["bron"].normalize()
        eigenaar = np.full(N_RIJ * N_KOL, -1)
        eerder_A = {}
    if gat["A"] < MIN_A_DUBBEL:
        houden.append(gat)
        continue
    c = gat["rij"] * N_KOL + gat["kol"]
    e = eigenaar[c]
    e = e[e >= 0]
    if len(e):
        ids, n = np.unique(e, return_counts=True)
        i = n.argmax()
        iou = n[i] / (gat["A"] + eerder_A[ids[i]] - n[i])
        if iou >= MAX_OVERLAP_DUBBEL:
            continue
    nr = len(eerder_A)
    eerder_A[nr] = gat["A"]
    eigenaar[c] = nr
    houden.append(gat)
print(f"{len(bibliotheek) - len(houden):,} dubbele gaten verwijderd (zelfde wolk in een andere orbit van die dag)")
bibliotheek = houden
kenmerken = pd.DataFrame([{k: v for k, v in gat.items() if k not in ("rij", "kol")}
                          for gat in bibliotheek])
kenmerken["klasse"] = pd.cut(kenmerken["dmax"], [0] + KLASSE_GRENZEN + [np.inf],
                             labels=KLASSE_NAMEN, include_lowest=True).astype(str)
print(f"{len(bibliotheek):,} gaten uit {kenmerken['bron'].nunique()} overvluchten\n")
print("Bibliotheek per klasse (aantal gaten, mediaan van de kenmerken):")
print(kenmerken.groupby("klasse").agg(
    aantal=("A", "size"), A_km2=("A", "median"), dmax_km=("dmax", "median")).round(2).to_string())
# Budget per klasse: welk deel van een echte orbit wordt door gaten van die klasse bedekt?
# Per orbit: aandeel = (gatpixels van klasse k) / (gemeten pixels). Budget = percentiel daarvan.
# Orbits zonder gemeten pixels tellen niet mee (anders 0 / 0 = NaN).
n_gemeten = pd.Series({o: gemeten[o].sum() for o in gemeten})
n_gemeten = n_gemeten[n_gemeten > 0]
aandeel = (kenmerken.groupby(["bron", "klasse"])["A"].sum().unstack(fill_value=0)
           .reindex(index=n_gemeten.index, columns=KLASSE_NAMEN, fill_value=0)
           .div(n_gemeten, axis=0))
MAX_VERBORGEN = {k: float(min(np.percentile(aandeel[k], BUDGET_PERCENTIEL), MAX_BUDGET))
                 for k in KLASSE_NAMEN}
print("\nBudget per klasse (deel van de gemeten pixels van een doel dat hoogstens verborgen wordt):")
print({k: f"{v:.1%}" for k, v in MAX_VERBORGEN.items()})
print("\nOorzaak per klasse (%):")
print((pd.crosstab(kenmerken["klasse"], kenmerken["oorzaak"], normalize="index") * 100).round(0).to_string())

# =========================================================
# 4. PER DOEL ALLE KLASSEN: VOOR ELKE KLASSE EEN EIGEN VERSIE VAN HET DOEL
#    Elk doel krijgt per klasse los een set gaten (de versies staan los van elkaar).
#    Zo worden alle klassen op precies dezelfde orbits getest.
# =========================================================
def set_van(o):
    d = o.normalize()
    return "train" if d <= pd.Timestamp(TRAIN_TOT) else ("val" if d <= pd.Timestamp(VAL_TOT) else "test")

doelen = sorted(o for o in orbits if n_data[o] >= MIN_DATA * max(n_data.values()))
# Masker-donors: orbits die geen doel zijn (weinig data) maar ook niet helemaal leeg. Ze worden om de
# beurt gebruikt, in een willekeurige volgorde, zodat elk doel een ander patroon krijgt.
masker_donors = [o for o in orbits if o not in set(doelen) and n_data[o] >= MIN_DATA_MASKER * max(n_data.values())]
masker_volgorde = [masker_donors[i] for i in rng.permutation(len(masker_donors))]
VERSIES = KLASSE_NAMEN + (["6_masker"] if MASKER and masker_donors else [])
per_klasse = {k: np.flatnonzero(kenmerken["klasse"].values == k) for k in KLASSE_NAMEN}
gebruikt = np.zeros(len(bibliotheek), int)          # hoe vaak elk gat al geplakt is

def plaats(doel, klasse):
    """Zet gaten uit één klasse in het doel. Alle gaten van die klasse uit alle andere orbits
    zijn kandidaat. Kleine gaten: willekeurige plekken proberen. Grote gaten: met een
    convolutie alle plekken uitrekenen waar het gat voor >= MIN_OP_DATA op data valt en niet
    binnen AFSTAND_KM van een eerder geplakt gat ligt, en daar willekeurig één van kiezen.
    Geeft (weg, gat_nr, aantal) terug."""
    hd = heeft_data[doel].reshape(N_RIJ, N_KOL)
    hd_f = hd.astype(float)
    data_cellen = np.argwhere(hd)
    # Zelfde noemer als bij het meten van het aandeel (gemeten pixels), en nooit meer dan
    # MAX_BUDGET van de data van het doel.
    max_px = min(MAX_VERBORGEN[klasse] * gemeten[doel].sum(), MAX_BUDGET * n_data[doel])
    weg = np.zeros((N_RIJ, N_KOL), bool)
    bezet = np.zeros((N_RIJ, N_KOL), bool)        # geplakte gaten + AFSTAND_KM eromheen
    rondom = ndimage.generate_binary_structure(2, 2)
    gat_nr = np.full((N_RIJ, N_KOL), -1)
    # Minst gebruikte gaten eerst (bij gelijk gebruik: willekeurige volgorde)
    kandidaten = [g for g in rng.permutation(per_klasse[klasse])
                  if bibliotheek[g]["bron"] != doel and gebruikt[g] < MAX_GEBRUIK]
    kandidaten.sort(key=lambda g: gebruikt[g])
    geplaatst, mislukt = 0, 0
    for g in kandidaten[:MAX_GATEN_PROBEREN]:
        if weg.sum() >= max_px or mislukt >= MAX_MISLUKT:
            break
        gat = bibliotheek[g]
        rij, kol = gat["rij"], gat["kol"]
        if DRAAIEN:                                   # willekeurig één van de 8 standen
            rij, kol = rij - rij.min(), kol - kol.min()
            stand = rng.integers(8)
            if stand & 1:
                rij, kol = kol, rij                   # spiegelen in de diagonaal
            if stand & 2:
                rij = rij.max() - rij                 # boven <-> onder
            if stand & 4:
                kol = kol.max() - kol                 # links <-> rechts
        # Budget: het eerste gat mag altijd (tot MAX_BUDGET), zodat ook een groot gat kan
        # passen in een klasse met een klein budget; daarna moet het binnen het budget blijven.
        grens = MAX_BUDGET * n_data[doel] if geplaatst == 0 else max_px - weg.sum()
        if gat["A"] > grens:
            continue
        r2 = None
        if gat["A"] >= GERICHT_KM2:
            r0, k0 = rij.min(), kol.min()
            m = np.zeros((rij.max() - r0 + 1, kol.max() - k0 + 1))
            m[rij - r0, kol - k0] = 1
            if m.shape[0] <= N_RIJ and m.shape[1] <= N_KOL:
                op_data = fftconvolve(hd_f, m[::-1, ::-1], mode="valid")
                overlap = fftconvolve(bezet.astype(float), m[::-1, ::-1], mode="valid") if bezet.any() else 0
                past = np.argwhere((op_data >= MIN_OP_DATA * gat["A"] - 0.5) & (overlap < 0.5))
                if len(past):
                    pr, pk = past[rng.integers(len(past))]
                    r2, k2 = rij - r0 + pr, kol - k0 + pk
        else:
            mr, mk = int(rij.mean()), int(kol.mean())
            for _ in range(POGINGEN):
                ar, ak = data_cellen[rng.integers(len(data_cellen))]   # nieuw midden op data
                a2, b2 = rij + (ar - mr), kol + (ak - mk)
                if a2.min() < 0 or b2.min() < 0 or a2.max() >= N_RIJ or b2.max() >= N_KOL:
                    continue
                if hd[a2, b2].mean() >= MIN_OP_DATA and not bezet[a2, b2].any():
                    r2, k2 = a2, b2
                    break
        if r2 is None:
            mislukt += 1
            continue
        op = hd[r2, k2]
        weg[r2[op], k2[op]] = True
        b0, b1 = max(r2.min() - AFSTAND_KM, 0), max(k2.min() - AFSTAND_KM, 0)
        stuk = np.zeros((r2.max() + AFSTAND_KM + 1 - b0, k2.max() + AFSTAND_KM + 1 - b1), bool)
        stuk[r2 - b0, k2 - b1] = True
        stuk = ndimage.binary_dilation(stuk, rondom, iterations=AFSTAND_KM)
        h_, w_ = min(stuk.shape[0], N_RIJ - b0), min(stuk.shape[1], N_KOL - b1)
        bezet[b0:b0 + h_, b1:b1 + w_] |= stuk[:h_, :w_]
        gat_nr[r2[op], k2[op]] = g
        gebruikt[g] += 1
        geplaatst += 1
        mislukt = 0
    return weg, gat_nr, geplaatst

def teken(doel, versies):
    """Origineel + per klasse de versie met gaten (rood)."""
    d = data.iloc[orbit_rijen[doel]]
    vmin, vmax = np.nanpercentile(d["optical_depth_055"], [1, 99])
    kleur = dict(cmap="viridis", vmin=vmin, vmax=vmax, marker="s", s=1, linewidths=0)
    fig, axes = plt.subplots(2, 4, figsize=(26, 12), sharex=True, sharey=True, layout="constrained")
    axes = axes.ravel()
    for ax in axes[1 + len(VERSIES):]:
        ax.set_visible(False)
    sc = axes[0].scatter(d["idx_lon"], d["idx_lat"], c=d["optical_depth_055"], **kleur)
    axes[0].set_title("Origineel")
    for ax, klasse in zip(axes[1:], VERSIES):
        j = versies.get(klasse, np.array([], int))
        z = d.drop(index=j)
        ax.scatter(z["idx_lon"], z["idx_lat"], c=z["optical_depth_055"], **kleur)
        ax.scatter(data.loc[j, "idx_lon"], data.loc[j, "idx_lat"], c="#d62728", marker="s", s=1,
                   linewidths=0)
        ax.set_title(f"{klasse}: {len(j):,} px ({len(j) / len(d):.0%})" if len(j) else f"{klasse}: paste niet")
    for ax in axes[:1 + len(VERSIES)]:
        ax.set_xlim(0, 10); ax.set_ylim(50, 55)
    fig.colorbar(sc, ax=axes, label="AOD 0,55 µm", shrink=0.6)
    fig.suptitle(f"Doel {doel:%Y-%m-%d %H:%M} UTC  ·  set: {set_van(doel)}", fontsize=14)
    plt.show()

# Per klasse eigen kolommen: verborgen (ja/nee), kenmerken van het originele gat, afstand tot data
kol_k = {k: dict(verborgen=np.zeros(len(data), bool),
                 donor=np.full(len(data), np.datetime64("NaT", "ns")),
                 oorzaak=np.full(len(data), "", dtype=object),
                 **{f: np.full(len(data), np.nan) for f in ["A", "dmax", "afstand"]})
         for k in VERSIES}
overzicht = []
masker_beurt = 0

print("\nGaten plaatsen (per doel alle klassen)...")
# Doelen in willekeurige volgorde, zodat train, val en test eerlijk delen in de gaten
# (anders zouden de eerste dagen de beschikbare gaten opmaken).
for doel in [doelen[i] for i in rng.permutation(len(doelen))]:
    hd = heeft_data[doel].reshape(N_RIJ, N_KOL)
    i = orbit_rijen[doel][binnen[orbit_rijen[doel]]]
    versies, regel = {}, []
    for klasse in KLASSE_NAMEN:
        weg, gat_nr, geplaatst = plaats(doel, klasse)
        overzicht.append(dict(doel=doel, set=set_van(doel), klasse=klasse, gaten=geplaatst,
                              pixels=int(weg.sum()), deel_data=weg.sum() / n_data[doel]))
        if not weg.any():
            regel.append(f"{klasse[2:]} -")
            continue
        afstand = ndimage.distance_transform_edt(~(hd & ~weg))
        raak = weg.ravel()[cellen[i]]
        j = i[raak]
        r, k = np.divmod(cellen[j], N_KOL)
        nrs = gat_nr[r, k]
        c = kol_k[klasse]
        c["verborgen"][j] = True
        c["donor"][j] = [np.datetime64(bibliotheek[n]["bron"], "ns") for n in nrs]
        c["oorzaak"][j] = [bibliotheek[n]["oorzaak"] for n in nrs]
        for f in ["A", "dmax"]:
            c[f][j] = kenmerken[f].values[nrs]
        c["afstand"][j] = afstand[r, k].round(1)
        versies[klasse] = j
        regel.append(f"{klasse[2:]} {len(j) / n_data[doel]:.0%}")
    if "6_masker" in VERSIES:
        # Masker: verberg alle data van het doel waar de donor geen data had (zelfde plek, niet verschoven)
        donor = masker_volgorde[masker_beurt % len(masker_volgorde)]
        masker_beurt += 1
        weg = hd & ~heeft_data[donor].reshape(N_RIJ, N_KOL)
        afstand = ndimage.distance_transform_edt(~(hd & ~weg))
        j = i[weg.ravel()[cellen[i]]]
        r, k = np.divmod(cellen[j], N_KOL)
        c = kol_k["6_masker"]
        c["verborgen"][j] = True
        c["donor"][j] = np.datetime64(donor, "ns")
        c["afstand"][j] = afstand[r, k].round(1)
        overzicht.append(dict(doel=doel, set=set_van(doel), klasse="6_masker", gaten=1,
                              pixels=int(weg.sum()), deel_data=weg.sum() / n_data[doel]))
        versies["6_masker"] = j
        regel.append(f"masker {len(j) / n_data[doel]:.0%} (donor {donor:%m-%d %H:%M})")
    print(f"  {doel:%Y-%m-%d %H:%M}: " + " | ".join(regel))
    if PLOT_PER_ORBIT:
        teken(doel, versies)

# =========================================================
# 5. KOLOMMEN, TRAIN/VAL/TEST EN OPSLAAN (data zelf blijft ongewijzigd)
#    Per klasse k:  verborgen_k (True = in versie k verborgen), donor_k, oorzaak_k,
#                   A_k, dmax_k (kenmerken van het originele gat), afstand_k
#    Input voor een model in versie k: optical_depth_055_original met NaN waar verborgen_k True is.
#    Versie masker: verborgen_masker, donor_masker (de bijna lege orbit), afstand_masker.
# =========================================================
resultaat = data.copy()
resultaat["set"] = [set_van(t) for t in resultaat["idx_utc"]]
resultaat["optical_depth_055_original"] = resultaat["optical_depth_055"]
for klasse in VERSIES:
    k = klasse.split("_", 1)[1]
    for naam, waarden in kol_k[klasse].items():
        if klasse == "6_masker" and naam in ["oorzaak", "A", "dmax"]:
            continue                                  # masker: geen losse gaten, dus geen gatkenmerken
        resultaat[f"{naam}_{k}"] = waarden
resultaat = resultaat.drop(columns=["optical_depth_055"])

print("\nOpslaan...")
resultaat.to_parquet("MODIS_Juli_Gatklassen.parquet", index=False)
print(f"Opgeslagen: {OUTPUT_CSV} ({len(resultaat):,} rijen)")

# =========================================================
# 6. OVERZICHT PER KLASSE
# =========================================================
# ov = pd.DataFrame(overzicht)
# tabel = ov.groupby("klasse").agg(doelen_met_gaten=("pixels", lambda x: int((x > 0).sum())),
#                                  gaten=("gaten", "sum"),
#                                  pixels=("pixels", "sum"),
#                                  deel_data_mediaan=("deel_data", lambda x: x[x > 0].median()),
#                                  deel_data_max=("deel_data", "max"))
# tabel["afstand_mediaan_km"] = [np.nanmedian(kol_k[k]["afstand"]) if kol_k[k]["verborgen"].any() else np.nan
#                                for k in tabel.index]
# tabel["afstand_max_km"] = [np.nanmax(kol_k[k]["afstand"]) if kol_k[k]["verborgen"].any() else np.nan
#                            for k in tabel.index]
# print(f"\n{len(doelen)} doelen, per klasse:")
# print(tabel.reindex(VERSIES).to_string())
# print("(deel_data = deel van de data van een doel dat in die versie verborgen is)")
# gebruik = pd.DataFrame({"klasse": kenmerken["klasse"], "keer": gebruikt})
# print("\nGebruik van de bibliotheek per klasse:")
# print(gebruik.groupby("klasse")["keer"].agg(
#     in_bibliotheek="size", minstens_1x_gebruikt=lambda x: int((x > 0).sum()),
#     nooit_gebruikt=lambda x: int((x == 0).sum()), max_keer="max").reindex(KLASSE_NAMEN).to_string())
# print("\nVerborgen pixels per klasse en set:")
# print(ov.pivot_table(index="klasse", columns="set", values="pixels", aggfunc="sum")
#       .reindex(VERSIES).to_string())
