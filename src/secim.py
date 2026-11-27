"""Seed ile tekrarlanabilir kare seçimi (ödev Bölüm 3).

Seed = öğrenci numarasının son 5 hanesi + 2026 = 09019 + 2026 = 11045.

Kurallar:
  * 01'den 5 doğrulama, sonra 10 geliştirme karesi (ödevdeki sırayla).
  * Geliştirme ve doğrulama çakışmaz; iki grup arasındaki her kare çifti
    arasında en az 5 kare boşluk olur: |g - d| >= 6.
  * 02'den 3 başlangıç noktası, her birinden ardışık 5 kare. Bloklar
    çakışmaz ve aralarında en az 5 kare boşluk olur.
  * Koşul sağlanamazsa aynı üreteçle yeniden çekilir (deterministik); kaçıncı
    denemede kabul edildiği CSV'ye yazılır.
"""
import csv

import numpy as np

from .veri import KOK, SEKANS_UZUNLUGU, goruntu_yolu

OGRENCI_SON5 = 9019  # 244309019 -> "09019"
SEED = OGRENCI_SON5 + 2026  # 11045
BOSLUK = 5  # iki grup / iki blok arasında en az bu kadar kare
BLOK = 5
CSV_YOLU = KOK / "selected_frames.csv"


def _bosluk_tamam(a, b):
    return all(abs(x - y) > BOSLUK for x in a for y in b)


def kareleri_sec(seed: int = SEED, en_fazla_deneme: int = 1000):
    rng = np.random.default_rng(seed)
    n01, n02 = SEKANS_UZUNLUGU["01"], SEKANS_UZUNLUGU["02"]

    # 01: önce 5 doğrulama, sonra 10 geliştirme
    for deneme_01 in range(1, en_fazla_deneme + 1):
        dogrulama = sorted(int(x) for x in rng.choice(n01, 5, replace=False))
        adaylar = [t for t in range(n01) if _bosluk_tamam([t], dogrulama)]
        if len(adaylar) < 10:
            continue
        gelistirme = sorted(int(x) for x in rng.choice(adaylar, 10, replace=False))
        break
    else:
        raise RuntimeError("01 için uygun seçim bulunamadı")

    # 02: 3 blok x 5 ardışık kare
    for deneme_02 in range(1, en_fazla_deneme + 1):
        baslangiclar = sorted(int(x) for x in rng.choice(n02 - BLOK + 1, 3, replace=False))
        bloklar = [list(range(s, s + BLOK)) for s in baslangiclar]
        if all(_bosluk_tamam(bloklar[i], bloklar[j]) for i in range(3) for j in range(i + 1, 3)):
            break
    else:
        raise RuntimeError("02 için uygun seçim bulunamadı")

    satirlar = []
    for t in gelistirme:
        satirlar.append(("gelistirme", "01", t, "", deneme_01))
    for t in dogrulama:
        satirlar.append(("dogrulama", "01", t, "", deneme_01))
    for b, blok in enumerate(bloklar, 1):
        for t in blok:
            satirlar.append(("test", "02", t, b, deneme_02))
    return satirlar


def csv_yaz(satirlar, yol=CSV_YOLU, seed: int = SEED):
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["grup", "sekans", "kare", "dosya", "test_blogu", "seed", "kabul_denemesi"])
        for grup, sekans, kare, blok, deneme in satirlar:
            dosya = goruntu_yolu(sekans, kare).relative_to(KOK / "veri").as_posix()
            w.writerow([grup, sekans, kare, dosya, blok, seed, deneme])


def csv_oku(yol=CSV_YOLU):
    """{'gelistirme': [(sekans, kare, blok), ...], 'dogrulama': [...], 'test': [...]}"""
    gruplar = {"gelistirme": [], "dogrulama": [], "test": []}
    with open(yol, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            blok = int(r["test_blogu"]) if r["test_blogu"] else None
            gruplar[r["grup"]].append((r["sekans"], int(r["kare"]), blok))
    return gruplar


if __name__ == "__main__":
    s = kareleri_sec()
    csv_yaz(s)
    for grup in ("gelistirme", "dogrulama", "test"):
        print(grup, [k for g, _, k, _, _ in s if g == grup])
