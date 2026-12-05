"""Hata ayrıştırma (Bölüm 13-15; pipeline'ı DEĞİŞTİRMEZ, yalnız sonuçları açıklar).

Her referans hücre işareti (TRA etiketi), bulunan bölgelerden en çok örtüştüğü
bölgeye atanır. Sayım hatası tam olarak dört parçaya ayrılır:

    tahmin - gercek = yanlis_alarm + bolunme - kacirilan - birlesme_kaybi

    yanlis_alarm   : hiçbir referans hücreyle örtüşmeyen bulunan bölge sayısı
    bolunme        : bir hücreyle örtüşen ama o hücre başka (daha büyük) bir
                     bölgeye atandığı için fazladan sayılan parça sayısı
    kacirilan      : hiçbir bölgeye düşmeyen referans hücre sayısı
    birlesme_kaybi : birden çok hücre içeren bölgelerde fazladan hücreler
                     (bir bölge k hücre içeriyorsa k-1 hücre eksik sayılır)

Test sekansının referansları kilit dosyası olmadan okunamaz (veri.py).
"""
import csv
import json

import cv2
import numpy as np

from .secim import csv_oku
from .veri import KILIT_DOSYASI, KOK, VERI, goruntu_oku
from .yontemler import calistir

ANALIZ_CSV = KOK / "sonuclar" / "hata_analizi.csv"
ANALIZ_OZET_CSV = KOK / "sonuclar" / "hata_analizi_ozet.csv"
SONUK_ESIGI = 5  # ortalama yoğunluğu (0-255) bunun altında kalan referans hücre "sönük" sayılır


def tra_etiketi(sekans, kare):
    if sekans == "02" and not KILIT_DOSYASI.exists():
        raise PermissionError("Test referansları kilitli.")
    return cv2.imread(str(VERI / f"{sekans}_GT" / "TRA" / f"man_track{kare:03d}.tif"), cv2.IMREAD_UNCHANGED)


def atama(etiket, tra):
    """-> (hücre->bölge sözlüğü [0 = kaçırıldı], bölge başına hücre sayısı, boş bölgeler, bölünme parçaları)"""
    hucre_bolge = {}
    for h in np.unique(tra):
        if h == 0:
            continue
        altta = etiket[tra == h]
        altta = altta[altta > 0]
        hucre_bolge[int(h)] = int(np.bincount(altta).argmax()) if altta.size else 0
    bolgede = np.bincount([b for b in hucre_bolge.values() if b > 0], minlength=int(etiket.max()) + 1)[1:]
    sahipsiz = [int(i) + 1 for i in np.flatnonzero(bolgede == 0)]  # hiçbir hücre atanmamış bölgeler
    bolunme = [b for b in sahipsiz if np.any(tra[etiket == b] > 0)]  # bir hücrenin küçük parçası
    bos = [b for b in sahipsiz if b not in bolunme]  # hiçbir hücreyle örtüşmeyen bölge
    return hucre_bolge, bolgede, bos, bolunme


def ayristir(etiket, tra, img):
    """etiket: pipeline çıktısı, tra: referans işaretleri, img: ham görüntü -> sözlük."""
    hucre_bolge, bolgede, bos, bolunme = atama(etiket, tra)
    yogunluk = {h: float(img[tra == h].mean()) for h in hucre_bolge}
    kenar = set(np.unique(np.concatenate([etiket[0], etiket[-1], etiket[:, 0], etiket[:, -1]]))) - {0}
    bulunan = [yogunluk[h] for h, b in hucre_bolge.items() if b > 0]
    kacan = [yogunluk[h] for h, b in hucre_bolge.items() if b == 0]
    sonuc = {
        "gercek": len(hucre_bolge),
        "tahmin": int(etiket.max()),
        "yanlis_alarm": len(bos),
        "yanlis_alarm_kenarda": sum(1 for b in bos if b in kenar),
        "bolunme": len(bolunme),
        "kacirilan": len(kacan),
        "birlesme_kaybi": int(np.sum(np.maximum(bolgede - 1, 0))),
        "birlesik_bolge": int(np.sum(bolgede >= 2)),
        "sonuk_hucre": sum(1 for v in yogunluk.values() if v < SONUK_ESIGI),
        "bulunan_hucre_ort_yogunluk": round(float(np.mean(bulunan)), 2) if bulunan else "",
        "kacan_hucre_ort_yogunluk": round(float(np.mean(kacan)), 2) if kacan else "",
    }
    assert sonuc["tahmin"] - sonuc["gercek"] == (
        sonuc["yanlis_alarm"] + sonuc["bolunme"] - sonuc["kacirilan"] - sonuc["birlesme_kaybi"])
    return sonuc


def calistir_hepsi():
    nihai = json.loads((KOK / "final_pipeline.json").read_text(encoding="utf-8"))
    yontemler = {"Baseline": nihai["baseline"]["ayar"], "Nihai pipeline": nihai["nihai_pipeline"]["ayar"]}
    gruplar = csv_oku()
    satirlar = []
    for grup in ("gelistirme", "dogrulama", "test"):
        for sekans, kare, blok in gruplar[grup]:
            img = goruntu_oku(sekans, kare)
            tra = tra_etiketi(sekans, kare)
            for ad, ayar in yontemler.items():
                _, et = calistir(img, ayar)
                satirlar.append({"grup": grup, "yontem": ad, "sekans": sekans, "kare": kare,
                                 "test_blogu": blok or "", **ayristir(et, tra, img)})
    ANALIZ_CSV.parent.mkdir(exist_ok=True)
    with open(ANALIZ_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)
    ozet = []
    for grup in ("gelistirme", "dogrulama", "test"):
        for ad in yontemler:
            s = [r for r in satirlar if r["grup"] == grup and r["yontem"] == ad]
            ozet.append({"grup": grup, "yontem": ad, "kare_sayisi": len(s),
                         **{a: round(float(np.mean([r[a] for r in s])), 2)
                            for a in ("gercek", "tahmin", "yanlis_alarm", "yanlis_alarm_kenarda", "bolunme",
                                      "kacirilan",
                                      "birlesme_kaybi", "birlesik_bolge", "sonuk_hucre")},
                         **{a: round(float(np.mean([r[a] for r in s if r[a] != ""])), 2)
                            if any(r[a] != "" for r in s) else ""
                            for a in ("bulunan_hucre_ort_yogunluk", "kacan_hucre_ort_yogunluk")}})
    with open(ANALIZ_OZET_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ozet[0].keys()))
        w.writeheader()
        w.writerows(ozet)
    return satirlar, ozet


if __name__ == "__main__":
    s, o = calistir_hepsi()
    for r in o:
        print(r)
    for r in s:
        if r["grup"] == "test" and r["yontem"] == "Nihai pipeline":
            print(r["kare"], r["gercek"], r["tahmin"], "YA", r["yanlis_alarm"], "(kenar", r["yanlis_alarm_kenarda"],
                  ") BOL", r["bolunme"], "KAC", r["kacirilan"], "BIR", r["birlesme_kaybi"], "sonuk", r["sonuk_hucre"])
