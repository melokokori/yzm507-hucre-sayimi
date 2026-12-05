"""Geliştirme kümesinde (01, 10 kare) kontrollü deneyler (ödev Bölüm 5-10).

Her aşamada bir önceki aşamanın sabit tuttuğu ayardan yalnız bir adım
değiştirilir. Sonuç: experiments.csv
"""
import csv
import json

from .secim import csv_oku
from .veri import KOK, referans_say
from .yontemler import metrikler, say_ve_olc, tamamla

DENEY_CSV = KOK / "experiments.csv"

# Baseline: gri -> Otsu -> bağlı bileşen -> say; min. alan geliştirmede seçilir
BASELINE_MIN_ALAN_ADAYLARI = [0, 50, 100, 200, 300]

G5_OTSU = {"yumusatma": ["gauss", 5], "segment": ["otsu"], "min_alan": 300}
ORJ_G5 = {"yumusatma": ["gauss", 5], "min_alan": 300}
ADAPTIF = {"segment": ["adaptif", 101, 2], "min_alan": 300}
ADAPTIF_G3 = {**ADAPTIF, "yumusatma": ["gauss", 3]}

# (id, aşama, aile, değişen şey, ayar)
DENEYLER = [
    # --- Yoğunluk dönüşümleri (sabit: Gauss 5x5 + Otsu + min alan 300)
    ("E01", "yogunluk", "otsu", "orijinal görüntü", {**G5_OTSU}),
    ("E02", "yogunluk", "otsu", "contrast stretching %1-%99.5", {**G5_OTSU, "yogunluk": ["germe", 1, 99.5]}),
    ("E03", "yogunluk", "histeq", "histogram eşitleme", {**G5_OTSU, "yogunluk": ["histeq"]}),
    ("E04", "yogunluk", "otsu", "CLAHE clip=2 tile=8", {**G5_OTSU, "yogunluk": ["clahe", 2, 8]}),
    ("E05", "yogunluk", "otsu", "histogram eşleme (ref. gelişt. t031)", {**G5_OTSU, "yogunluk": ["eslesme", 31]}),
    ("E06", "yogunluk", "otsu", "gamma 0.3", {**G5_OTSU, "yogunluk": ["gamma", 0.3]}),
    # --- Segmentasyon (sabit: orijinal + Gauss 5x5 + min alan 300)
    ("E07", "segmentasyon", "sabit", "sabit eşik T=5", {**ORJ_G5, "segment": ["sabit", 5]}),
    ("E08", "segmentasyon", "sabit", "sabit eşik T=10", {**ORJ_G5, "segment": ["sabit", 10]}),
    ("E09", "segmentasyon", "otsu", "triangle eşik", {**ORJ_G5, "segment": ["triangle"]}),
    ("E10", "segmentasyon", "adaptif", "adaptif ortalama blok=101 C=2", {**ORJ_G5, "segment": ["adaptif", 101, 2]}),
    ("E11", "segmentasyon", "adaptif", "adaptif ortalama blok=201 C=5", {**ORJ_G5, "segment": ["adaptif", 201, 5]}),
    # --- Filtreler (sabit: orijinal + adaptif 101/2 + min alan 300)
    ("E12", "filtre", "adaptif", "filtre yok", {**ADAPTIF}),
    ("E13", "filtre", "adaptif", "Gauss 3x3", {**ADAPTIF, "yumusatma": ["gauss", 3]}),
    ("E14", "filtre", "adaptif", "Gauss 9x9", {**ADAPTIF, "yumusatma": ["gauss", 9]}),
    ("E15", "filtre", "adaptif", "median 5x5", {**ADAPTIF, "yumusatma": ["median", 5]}),
    ("E16", "filtre", "adaptif", "Gauss 3x3 + unsharp (sigma=2, k=1)", {**ADAPTIF_G3, "keskin": ["unsharp", 2, 1]}),
    ("E17", "filtre", "adaptif", "Gauss 3x3 + Laplace keskinleştirme a=0.5", {**ADAPTIF_G3, "keskin": ["laplace", 0.5]}),
    # --- Morfoloji (sabit: orijinal + Gauss 3x3 + adaptif 101/2 + min alan 300)
    ("E18", "morfoloji", "adaptif", "opening r=2", {**ADAPTIF_G3, "morfoloji": [["open", 2]]}),
    ("E19", "morfoloji", "adaptif", "opening r=4", {**ADAPTIF_G3, "morfoloji": [["open", 4]]}),
    ("E20", "morfoloji", "adaptif", "closing r=2", {**ADAPTIF_G3, "morfoloji": [["close", 2]]}),
    ("E21", "morfoloji", "adaptif", "closing r=4", {**ADAPTIF_G3, "morfoloji": [["close", 4]]}),
    ("E22", "morfoloji", "adaptif", "opening r=2 -> closing r=2", {**ADAPTIF_G3, "morfoloji": [["open", 2], ["close", 2]]}),
    ("E23", "morfoloji", "adaptif", "closing r=2 -> opening r=2", {**ADAPTIF_G3, "morfoloji": [["close", 2], ["open", 2]]}),
    ("E24", "morfoloji", "adaptif", "erosion r=3", {**ADAPTIF_G3, "morfoloji": [["erode", 3]]}),
    ("E25", "morfoloji", "adaptif", "erosion r=3 -> dilation r=3", {**ADAPTIF_G3, "morfoloji": [["erode", 3], ["dilate", 3]]}),
    ("E26", "morfoloji", "adaptif", "closing r=2 -> delik doldurma", {**ADAPTIF_G3, "morfoloji": [["close", 2], ["doldur"]]}),
    # --- Değen hücreleri ayırma (sabit: E26)
    ("E27", "ayirma", "adaptif", "E26 + distance transform watershed md=20",
     {**ADAPTIF_G3, "morfoloji": [["close", 2], ["doldur"]], "ayirma": ["watershed", 20]}),
    ("E28", "ayirma", "adaptif", "E26 + distance transform watershed md=30",
     {**ADAPTIF_G3, "morfoloji": [["close", 2], ["doldur"]], "ayirma": ["watershed", 30]}),
    # --- Minimum nesne alanı (sabit: E26)
    ("E29", "min_alan", "adaptif", "E26, min alan 100", {**ADAPTIF_G3, "morfoloji": [["close", 2], ["doldur"]], "min_alan": 100}),
    ("E30", "min_alan", "adaptif", "E26, min alan 600", {**ADAPTIF_G3, "morfoloji": [["close", 2], ["doldur"]], "min_alan": 600}),
    # --- Diğer ailelerin tam pipeline denemeleri
    ("E31", "tam_pipeline", "sabit", "E07 + closing r=2 -> delik doldurma",
     {**ORJ_G5, "segment": ["sabit", 5], "morfoloji": [["close", 2], ["doldur"]]}),
    ("E32", "tam_pipeline", "sabit", "E31 + watershed md=20",
     {**ORJ_G5, "segment": ["sabit", 5], "morfoloji": [["close", 2], ["doldur"]], "ayirma": ["watershed", 20]}),
    ("E33", "tam_pipeline", "histeq", "E03 + opening r=2 -> doldur + watershed md=20",
     {**G5_OTSU, "yogunluk": ["histeq"], "morfoloji": [["open", 2], ["doldur"]], "ayirma": ["watershed", 20]}),
    ("E34", "tam_pipeline", "histeq", "E03 + closing r=2 -> doldur",
     {**G5_OTSU, "yogunluk": ["histeq"], "morfoloji": [["close", 2], ["doldur"]]}),
    # --- Çok pencereli eşik (hocanın H10 önerisi: her yoğunluk penceresinde ayrı Otsu, birleşim)
    ("E35", "segmentasyon", "pencere", "2 pencere [0,30],[30,255]", {**ORJ_G5, "segment": ["pencere", [0, 30, 255]]}),
    ("E36", "segmentasyon", "pencere", "2 pencere [0,20],[20,255]", {**ORJ_G5, "segment": ["pencere", [0, 20, 255]]}),
    ("E37", "segmentasyon", "pencere", "3 pencere [0,15],[15,60],[60,255]", {**ORJ_G5, "segment": ["pencere", [0, 15, 60, 255]]}),
    ("E38", "segmentasyon", "pencere", "3 pencere [0,10],[10,40],[40,255]", {**ORJ_G5, "segment": ["pencere", [0, 10, 40, 255]]}),
    ("E39", "tam_pipeline", "pencere", "E37 + erosion r=2 -> dilation r=2",
     {**ORJ_G5, "segment": ["pencere", [0, 15, 60, 255]], "morfoloji": [["erode", 2], ["dilate", 2]]}),
]


def _ozet(ayar):
    p = tamamla(ayar)
    f = lambda x: " ".join(str(v) for v in x)
    return {
        "yogunluk": f(p["yogunluk"]),
        "filtre": f(p["yumusatma"]) + ("" if p["keskin"][0] == "yok" else " + " + f(p["keskin"])),
        "segmentasyon": f(p["segment"]),
        "morfoloji": " -> ".join(f(m) for m in p["morfoloji"]) or "yok",
        "ayirma": f(p["ayirma"]),
        "min_alan": p["min_alan"],
    }


def gelistirme_verisi():
    kareler = [(s, k) for s, k, _ in csv_oku()["gelistirme"]]
    return kareler, [referans_say(s, k) for s, k in kareler]


def degerlendir(kareler, referans, ayar):
    r = say_ve_olc(kareler, ayar)
    m = metrikler(referans, [x["tahmin"] for x in r], [x["sure_sn"] for x in r])
    return m, [x["tahmin"] for x in r]


def baseline_sec(kareler, referans):
    """Baseline'ın tek serbest parametresi: min. alan (geliştirmede MAE'ye göre)."""
    satirlar = []
    for a in BASELINE_MIN_ALAN_ADAYLARI:
        m, t = degerlendir(kareler, referans, {"min_alan": a})
        satirlar.append((a, m, t))
    en_iyi = min(satirlar, key=lambda x: (x[1]["MAE"], x[1]["RMSE"]))
    return {"min_alan": en_iyi[0]}, satirlar


def calistir_hepsi(yaz=True):
    """yaz=False: hesaplar ama experiments.csv'nin üzerine yazmaz (kilit sonrası tekrar kontrolü)."""
    kareler, referans = gelistirme_verisi()
    baseline, b_satirlar = baseline_sec(kareler, referans)
    kayitlar = []
    for a, m, t in b_satirlar:
        kayitlar.append({"deney_id": f"B_min{a}", "asama": "baseline", "aile": "baseline",
                         "degisen": f"Otsu + min alan {a}", **_ozet({"min_alan": a}), **m,
                         "tahminler": " ".join(map(str, t)), "ayar_json": json.dumps({"min_alan": a})})
    for did, asama, aile, degisen, ayar in DENEYLER:
        m, t = degerlendir(kareler, referans, ayar)
        kayitlar.append({"deney_id": did, "asama": asama, "aile": aile, "degisen": degisen,
                         **_ozet(ayar), **m, "tahminler": " ".join(map(str, t)),
                         "ayar_json": json.dumps(ayar, ensure_ascii=False)})
    if yaz:
        alanlar = list(kayitlar[0].keys())
        with open(DENEY_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=alanlar)
            w.writeheader()
            for k in kayitlar:
                w.writerow({a: (round(v, 4) if isinstance(v, float) else v) for a, v in k.items()})
    return baseline, referans, kayitlar


def kayitla_ayni_mi(kayitlar):
    """Yeniden hesaplanan sayımlar experiments.csv'deki sayımlarla birebir aynı mı?"""
    with open(DENEY_CSV, encoding="utf-8") as f:
        eski = {r["deney_id"]: r["tahminler"] for r in csv.DictReader(f)}
    return all(eski.get(k["deney_id"]) == k["tahminler"] for k in kayitlar) and len(eski) == len(kayitlar)


def adaylari_sec(kayitlar):
    """Her segmentasyon ailesinin (sabit / adaptif / histeq+Otsu / çok pencere) geliştirmedeki en iyisi."""
    adaylar = {}
    for aile, ad in (("sabit", "Pipeline A"), ("adaptif", "Pipeline B"), ("histeq", "Pipeline C"),
                     ("pencere", "Pipeline D")):
        aday = [k for k in kayitlar if k["aile"] == aile]
        en = min(aday, key=lambda k: (k["MAE"], k["RMSE"], k["Ort_sure_sn"]))
        adaylar[ad] = {"kaynak_deney": en["deney_id"], "ayar": json.loads(en["ayar_json"])}
    return adaylar


if __name__ == "__main__":
    b, ref, kay = calistir_hepsi()
    print("referans", ref, "baseline", b)
    for k in kay:
        print(f"{k['deney_id']:8s} {k['degisen'][:45]:45s} MAE {k['MAE']:.2f} RMSE {k['RMSE']:.2f} "
              f"Bias {k['Bias']:+.2f} {k['Ort_sure_sn']*1000:.0f} ms")
    print(json.dumps(adaylari_sec(kay), ensure_ascii=False, indent=1))
