"""Rapor şekilleri.

Veri setinden görüntü içeren şekiller `rapor_gorseller/` altına yazılır (repoya
konmaz, Bölüm 18.5); yalnız sayısal grafikler `sonuclar/grafikler/` altına.
Görüntüler çok karanlık olduğundan YALNIZ GÖSTERİM için %0,5-%99,8 aralığı
gerilir; işlemler ham görüntü üzerinde yapılır.
"""
import csv
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from skimage import measure, segmentation

from .veri import KOK, VERI, goruntu_oku
from .yontemler import calistir, esikle, morfoloji_uygula, ayir_ve_etiketle, yogunluk_donustur, yumusat

RAPOR = KOK / "rapor_gorseller"
GRAFIK = KOK / "sonuclar" / "grafikler"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 110})


def goster(img):
    a, b = np.percentile(img, (0.5, 99.8))
    return np.clip((img.astype(float) - a) / max(b - a, 1), 0, 1)


def tra_noktalari(sekans, kare):
    """Referans hücrelerin merkezleri (TRA işaretleri) -> [(y, x), ...]."""
    etiket = cv2.imread(str(VERI / f"{sekans}_GT" / "TRA" / f"man_track{kare:03d}.tif"), cv2.IMREAD_UNCHANGED)
    return [r.centroid for r in measure.regionprops(etiket)]


def kaplama(ax, img, etiket, baslik, noktalar=None):
    ax.imshow(goster(img), cmap="gray")
    sinir = segmentation.find_boundaries(etiket, mode="outer")
    renkli = np.zeros((*etiket.shape, 4))
    renkli[sinir] = (1, 0.75, 0, 1)
    ax.imshow(renkli)
    if noktalar:
        ys, xs = zip(*noktalar)
        ax.plot(xs, ys, "+", color="#00e5ff", ms=7, mew=1.4)
    ax.set_title(baslik)
    ax.axis("off")


def _kaydet(fig, yol):
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return yol


# ---------------------------------------------------------------- Şekil 1


def sekil1_akis(nihai):
    p = nihai["nihai_pipeline"]["ayar"]
    adimlar = [
        "Ham gri görüntü\n(8 bit, 1024x1024)",
        f"Yoğunluk dönüşümü\n{' '.join(map(str, p['yogunluk']))}",
        f"Yumuşatma\n{' '.join(map(str, p['yumusatma']))}",
        f"Segmentasyon\n{' '.join(map(str, p['segment']))}",
        "Morfoloji\n" + (" -> ".join(" ".join(map(str, m)) for m in p["morfoloji"]) or "yok"),
        f"Küçük nesne eleme\nalan < {p['min_alan']} px",
        "Bağlı bileşen\netiketleme (8-komşu)",
        "Hücre sayısı",
    ]
    fig, ax = plt.subplots(figsize=(14, 1.9))
    ax.set_xlim(0, len(adimlar) * 1.8)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, a in enumerate(adimlar):
        x = i * 1.8 + 0.1
        ax.add_patch(FancyBboxPatch((x, 0.18), 1.45, 0.64, boxstyle="round,pad=0.03",
                                    fc="#eef3f8", ec="#33658a", lw=1.2))
        ax.text(x + 0.725, 0.5, a, ha="center", va="center", fontsize=8.5)
        if i < len(adimlar) - 1:
            ax.annotate("", (x + 1.75, 0.5), (x + 1.5, 0.5), arrowprops=dict(arrowstyle="->", lw=1.3))
    ax.set_title(f"Şekil 1. Nihai pipeline ({nihai['nihai_pipeline']['ad']}, kaynak deney "
                 f"{nihai['nihai_pipeline']['kaynak_deney']})", fontsize=10)
    return _kaydet(fig, GRAFIK / "sekil1_akis.png")


# ---------------------------------------------------------------- Şekil 2


def sekil2_yogunluk(kare=31):
    img = goruntu_oku("01", kare)
    donusumler = [("Orijinal", ["orijinal"]), ("Contrast stretching %1-%99,5", ["germe", 1, 99.5]),
                  ("Histogram eşitleme", ["histeq"]), ("CLAHE (clip 2, tile 8)", ["clahe", 2, 8]),
                  ("Histogram eşleme (ref. t031)", ["eslesme", 31]), ("Gamma 0,3", ["gamma", 0.3])]
    fig, ax = plt.subplots(2, len(donusumler), figsize=(3.1 * len(donusumler), 6.2))
    for j, (ad, ayar) in enumerate(donusumler):
        d = yogunluk_donustur(img, ayar)
        ax[0, j].imshow(d, cmap="gray", vmin=0, vmax=255)  # dönüşüm sonucunu gerdirmeden göster
        ax[0, j].set_title(ad)
        ax[0, j].axis("off")
        ax[1, j].hist(d.ravel(), bins=256, range=(0, 256), color="#33658a", log=True)
        ax[1, j].set_xlim(0, 255)
        ax[1, j].set_xlabel("yoğunluk")
    ax[1, 0].set_ylabel("piksel sayısı (log)")
    fig.suptitle(f"Şekil 2. Yoğunluk dönüşümleri ve histogramları (geliştirme karesi 01/t{kare:03d}; "
                 "üst satır gerdirmeden 0-255 gösterim)", fontsize=10)
    return _kaydet(fig, RAPOR / "sekil2_yogunluk.png")


def histogram_grafigi(kare=31):
    """Şekil 2'nin yalnız histogram kısmı: veri görüntüsü içermez, repoya girebilir."""
    img = goruntu_oku("01", kare)
    fig, ax = plt.subplots(figsize=(7, 3))
    for ad, ayar in [("orijinal", ["orijinal"]), ("histeq", ["histeq"]), ("CLAHE", ["clahe", 2, 8]),
                     ("gamma 0,3", ["gamma", 0.3])]:
        h = np.bincount(yogunluk_donustur(img, ayar).ravel(), minlength=256)
        ax.semilogy(h + 1, label=ad, lw=1)
    ax.set_xlabel("yoğunluk")
    ax.set_ylabel("piksel sayısı + 1 (log)")
    ax.legend()
    ax.set_title(f"Yoğunluk histogramları, 01/t{kare:03d}")
    return _kaydet(fig, GRAFIK / "histogramlar.png")


# ---------------------------------------------------------------- Şekil 3


def sekil3_segment_morf(kare=31):
    img = goruntu_oku("01", kare)
    g5 = yumusat(img, ["gauss", 5])
    g3 = yumusat(img, ["gauss", 3])
    noktalar = tra_noktalari("01", kare)
    durumlar = [
        ("Otsu (Gauss 5)", esikle(g5, ["otsu"]), [], 300),
        ("Sabit T=5 (Gauss 5)", esikle(g5, ["sabit", 5]), [], 300),
        ("Adaptif 101/2 (Gauss 3)", esikle(g3, ["adaptif", 101, 2]), [], 300),
        ("Adaptif + opening r=4", esikle(g3, ["adaptif", 101, 2]), [["open", 4]], 300),
        ("Adaptif + closing r=4", esikle(g3, ["adaptif", 101, 2]), [["close", 4]], 300),
        ("Adaptif + erosion r=3", esikle(g3, ["adaptif", 101, 2]), [["erode", 3]], 300),
    ]
    fig, ax = plt.subplots(2, 3, figsize=(12, 8.4))
    for a, (ad, ikili, morf, alan) in zip(ax.ravel(), durumlar):
        et = ayir_ve_etiketle(morfoloji_uygula(ikili, morf), ["yok"], alan)
        kaplama(a, img, et, f"{ad}\nsayı={et.max()}  (referans {len(noktalar)})", noktalar)
    fig.suptitle(f"Şekil 3. Segmentasyon ve morfoloji çıktıları, 01/t{kare:03d} "
                 "(turuncu: bulunan bölge sınırı, mavi +: referans hücre işareti)", fontsize=10)
    return _kaydet(fig, RAPOR / "sekil3_segment_morfoloji.png")


# ---------------------------------------------------------------- Şekil 4


def sekil4_asamalar(nihai, sekans="01", kare=31):
    img = goruntu_oku(sekans, kare)
    sayi, et, ara = calistir(img, nihai["nihai_pipeline"]["ayar"], ara_ciktilar=True)
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.9))
    ax[0].imshow(goster(img), cmap="gray"); ax[0].set_title("1. Ham (gösterim için gerilmiş)")
    ax[1].imshow(goster(ara["yumusatma"]), cmap="gray"); ax[1].set_title("2. Yumuşatma sonrası")
    ax[2].imshow(ara["esik"], cmap="gray"); ax[2].set_title("3. Adaptif eşik (ikili)")
    ax[3].imshow(et > 0, cmap="gray"); ax[3].set_title("4. Küçük nesneler elendi")
    for a in ax[:4]:
        a.axis("off")
    kaplama(ax[4], img, et, f"5. Etiketler: {sayi} hücre", tra_noktalari(sekans, kare) if sekans == "01" else None)
    fig.suptitle(f"Şekil 4. Nihai pipeline'ın aşama aşama çıktıları ({sekans}/t{kare:03d})", fontsize=10)
    return _kaydet(fig, RAPOR / "sekil4_asamalar.png")


# ---------------------------------------------------------------- deney grafiği


def deney_grafigi():
    with open(KOK / "experiments.csv", encoding="utf-8") as f:
        sat = [r for r in csv.DictReader(f) if r["deney_id"] != "B_min0"]
    renk = {"baseline": "#999999", "yogunluk": "#33658a", "segmentasyon": "#86bbd8", "filtre": "#758e4f",
            "morfoloji": "#f6ae2d", "ayirma": "#f26419", "min_alan": "#9b5de5", "tam_pipeline": "#2f4858"}
    fig, ax = plt.subplots(figsize=(13, 3.6))
    x = np.arange(len(sat))
    ax.bar(x, [float(r["MAE"]) for r in sat], color=[renk[r["asama"]] for r in sat])
    ax.set_xticks(x, [r["deney_id"] for r in sat], rotation=90, fontsize=7.5)
    ax.set_ylabel("Geliştirme MAE (hücre)")
    ax.set_yscale("log")
    for a, c in renk.items():
        ax.bar(0, 0, color=c, label=a)
    ax.legend(ncol=8, fontsize=7.5, loc="upper right")
    ax.set_title("Kontrollü deneylerin geliştirme kümesindeki MAE değerleri (log ölçek; B_min0 = 921,9 dışarıda)")
    return _kaydet(fig, GRAFIK / "deneyler_mae.png")


# ---------------------------------------------------------------- Şekil 5, 6 (test sonrası)


def sekil5_zamansal():
    with open(KOK / "test_results.csv", encoding="utf-8") as f:
        sat = list(csv.DictReader(f))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for b in (1, 2, 3):
        r = [s for s in sat if int(s["test_blogu"]) == b]
        k = [int(s["kare"]) for s in r]
        ax[b - 1].plot(k, [int(s["gercek"]) for s in r], "o-", color="black", label="gerçek")
        ax[b - 1].plot(k, [int(s["baseline_tahmin"]) for s in r], "s--", color="#999999", label="baseline")
        ax[b - 1].plot(k, [int(s["nihai_tahmin"]) for s in r], "^-", color="#f26419", label="nihai")
        ax[b - 1].set_title(f"Test bloğu {b}: 02/t{k[0]:03d}-t{k[-1]:03d}")
        ax[b - 1].set_xlabel("kare no")
        ax[b - 1].set_xticks(k)
    ax[0].set_ylabel("hücre sayısı")
    ax[0].legend()
    fig.suptitle("Şekil 5. Test bloklarında gerçek ve tahmin edilen hücre sayılarının zamansal değişimi", fontsize=10)
    return _kaydet(fig, GRAFIK / "sekil5_zamansal.png")


def sekil6_ornekler(nihai):
    with open(KOK / "test_results.csv", encoding="utf-8") as f:
        sat = list(csv.DictReader(f))
    sat.sort(key=lambda s: int(s["nihai_mutlak_hata"]))
    secim = [("Başarılı", sat[0]), ("Ortanca", sat[len(sat) // 2]), ("En hatalı", sat[-1])]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.8))
    for a, (ad, s) in zip(ax, secim):
        k = int(s["kare"])
        img = goruntu_oku("02", k)
        _, et = calistir(img, nihai["nihai_pipeline"]["ayar"])
        kaplama(a, img, et, f"{ad}: 02/t{k:03d}  gerçek {s['gercek']}, tahmin {s['nihai_tahmin']}",
                tra_noktalari("02", k))
    fig.suptitle("Şekil 6. Başarılı, ortanca ve hatalı sayım örnekleri (turuncu: bulunan bölge, mavi +: referans)",
                 fontsize=10)
    return _kaydet(fig, RAPOR / "sekil6_ornekler.png")


def nihai_oku():
    return json.loads((KOK / "final_pipeline.json").read_text(encoding="utf-8"))
