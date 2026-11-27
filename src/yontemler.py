"""Klasik görüntü işleme adımları ve yapılandırılabilir sayım pipeline'ı.

Bir pipeline bir sözlükle tanımlanır (JSON'a yazılabilir):

    {
      "yogunluk":  ["orijinal"] | ["germe", p_alt, p_ust] | ["histeq"]
                   | ["clahe", clip, tile] | ["eslesme", referans_kare]
                   | ["gamma", g],
      "yumusatma": ["yok"] | ["gauss", k] | ["median", k],
      "keskin":    ["yok"] | ["unsharp", sigma, miktar] | ["laplace", alfa],
      "segment":   ["sabit", T] | ["otsu"] | ["adaptif", blok, C] | ["triangle"]
                   | ["pencere", [s0, s1, ..., sn]],
      "morfoloji": [["open", r], ["close", r], ["erode", r], ["dilate", r], ["doldur"]],
      "ayirma":    ["yok"] | ["watershed", min_mesafe],
      "min_alan":  piksel
    }

Sayım, son ikili/etiket görüntüsündeki bağlı bölge (8-komşuluk) sayısıdır.
"""
import time

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, feature, filters, measure, morphology, segmentation

from .veri import goruntu_oku

# ---------------------------------------------------------------- yoğunluk


def yogunluk_donustur(img, ayar):
    ad = ayar[0]
    if ad == "orijinal":
        return img
    if ad == "germe":  # yüzdelik tabanlı contrast stretching
        alt, ust = np.percentile(img, (ayar[1], ayar[2]))
        return exposure.rescale_intensity(img, in_range=(alt, ust), out_range=(0, 255)).astype(np.uint8)
    if ad == "histeq":
        return cv2.equalizeHist(img)
    if ad == "clahe":
        clahe = cv2.createCLAHE(clipLimit=float(ayar[1]), tileGridSize=(int(ayar[2]), int(ayar[2])))
        return clahe.apply(img)
    if ad == "eslesme":  # histogram matching; referans yalnız geliştirme kümesinden
        ref = goruntu_oku("01", int(ayar[1]))
        return exposure.match_histograms(img, ref).astype(np.uint8)
    if ad == "gamma":  # s = 255 * (r/255)^g ; g < 1 koyu bölgeleri açar
        lut = (255.0 * (np.arange(256) / 255.0) ** float(ayar[1])).clip(0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)
    raise ValueError(ayar)


# ---------------------------------------------------------------- filtreler


def yumusat(img, ayar):
    ad = ayar[0]
    if ad == "yok":
        return img
    if ad == "gauss":
        k = int(ayar[1])
        return cv2.GaussianBlur(img, (k, k), 0)
    if ad == "median":
        return cv2.medianBlur(img, int(ayar[1]))
    raise ValueError(ayar)


def keskinlestir(img, ayar):
    ad = ayar[0]
    if ad == "yok":
        return img
    f = img.astype(np.float32)
    if ad == "unsharp":  # g = f + miktar * (f - G_sigma * f)
        bulanik = cv2.GaussianBlur(f, (0, 0), float(ayar[1]))
        g = f + float(ayar[2]) * (f - bulanik)
    elif ad == "laplace":  # g = f - alfa * Laplacian(f)  (3x3 konvolüsyon çekirdeği)
        cekirdek = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
        g = f - float(ayar[1]) * cv2.filter2D(f, -1, cekirdek)
    else:
        raise ValueError(ayar)
    return np.clip(g, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- segmentasyon


def esikle(img, ayar):
    ad = ayar[0]
    if ad == "sabit":
        return img > float(ayar[1])
    if ad == "otsu":
        return img > filters.threshold_otsu(img)
    if ad == "triangle":
        return img > filters.threshold_triangle(img)
    if ad == "adaptif":  # yerel ortalama - C ; blok tek sayı olmalı
        maske = cv2.adaptiveThreshold(
            img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, int(ayar[1]), -float(ayar[2])
        )
        return maske > 0
    if ad == "pencere":  # çok pencereli eşik: her yoğunluk penceresinde ayrı Otsu, sonuçlar birleşir
        sinirlar = ayar[1]  # ör. [0, 30, 255] -> pencereler [0,30] ve [30,255]
        maske = np.zeros(img.shape, bool)
        for alt, ust in zip(sinirlar[:-1], sinirlar[1:]):
            degerler = img[(img >= alt) & (img <= ust)]
            if degerler.size == 0 or degerler.min() == degerler.max():
                continue
            esik = filters.threshold_otsu(degerler)
            maske |= (img > esik) & (img >= alt)
        return maske
    raise ValueError(ayar)


# ---------------------------------------------------------------- morfoloji


def morfoloji_uygula(ikili, adimlar):
    for adim in adimlar:
        ad = adim[0]
        if ad == "doldur":
            ikili = ndi.binary_fill_holes(ikili)
            continue
        se = morphology.disk(int(adim[1]))
        if ad == "erode":
            ikili = morphology.erosion(ikili, se)
        elif ad == "dilate":
            ikili = morphology.dilation(ikili, se)
        elif ad == "open":
            ikili = morphology.opening(ikili, se)
        elif ad == "close":
            ikili = morphology.closing(ikili, se)
        else:
            raise ValueError(adim)
    return ikili


def ayir_ve_etiketle(ikili, ayar, min_alan):
    ikili = morphology.remove_small_objects(ikili, max_size=max(int(min_alan) - 1, 0)) if min_alan else ikili
    if ayar[0] == "yok":
        return measure.label(ikili, connectivity=2)
    if ayar[0] == "watershed":  # distance transform tepeleri = tohumlar
        mesafe = ndi.distance_transform_edt(ikili)
        etiket0 = measure.label(ikili, connectivity=2)
        tepeler = feature.peak_local_max(
            mesafe, min_distance=int(ayar[1]), labels=etiket0, exclude_border=False
        )
        isaret = np.zeros_like(etiket0)
        isaret[tuple(tepeler.T)] = np.arange(1, len(tepeler) + 1)
        etiket = segmentation.watershed(-mesafe, isaret, mask=ikili)
        if min_alan:  # bölünmeden doğan küçük parçaları at
            etiket = morphology.remove_small_objects(etiket, max_size=int(min_alan) - 1)
        return measure.label(etiket > 0, connectivity=2) if etiket.max() == 0 else _yeniden_numarala(etiket)
    raise ValueError(ayar)


def _yeniden_numarala(etiket):
    etiket, _, _ = segmentation.relabel_sequential(etiket)
    return etiket


# ---------------------------------------------------------------- pipeline

VARSAYILAN = {
    "yogunluk": ["orijinal"],
    "yumusatma": ["yok"],
    "keskin": ["yok"],
    "segment": ["otsu"],
    "morfoloji": [],
    "ayirma": ["yok"],
    "min_alan": 0,
}


def tamamla(ayar):
    p = dict(VARSAYILAN)
    p.update(ayar)
    return p


def calistir(img, ayar, ara_ciktilar=False):
    """Pipeline'ı bir görüntüye uygular -> (sayı, etiket, [ara çıktılar])."""
    p = tamamla(ayar)
    a1 = yogunluk_donustur(img, p["yogunluk"])
    a2 = yumusat(a1, p["yumusatma"])
    a3 = keskinlestir(a2, p["keskin"])
    a4 = esikle(a3, p["segment"])
    a5 = morfoloji_uygula(a4, p["morfoloji"])
    etiket = ayir_ve_etiketle(a5, p["ayirma"], p["min_alan"])
    sayi = int(etiket.max())
    if ara_ciktilar:
        return sayi, etiket, {"yogunluk": a1, "yumusatma": a2, "keskin": a3, "esik": a4, "morfoloji": a5}
    return sayi, etiket


def say_ve_olc(kareler, ayar):
    """[(sekans, kare), ...] üzerinde sayım + görüntü başına süre (sn)."""
    sonuc = []
    for sekans, kare in kareler:
        img = goruntu_oku(sekans, kare)
        t0 = time.perf_counter()
        sayi, _ = calistir(img, ayar)
        sure = time.perf_counter() - t0
        sonuc.append({"sekans": sekans, "kare": kare, "tahmin": sayi, "sure_sn": sure})
    return sonuc


# ---------------------------------------------------------------- metrikler


def metrikler(gercek, tahmin, sureler=None):
    g = np.asarray(gercek, float)
    t = np.asarray(tahmin, float)
    hata = t - g
    m = {
        "MAE": float(np.mean(np.abs(hata))),
        "RMSE": float(np.sqrt(np.mean(hata**2))),
        "Bias": float(np.mean(hata)),
        "Tam_dogru_orani": float(np.mean(hata == 0)),
    }
    if sureler is not None:
        m["Ort_sure_sn"] = float(np.mean(sureler))
    return m
