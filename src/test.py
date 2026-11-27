"""Test aşaması (Bölüm 12-14).

Adım 1 - kilitle(): final_pipeline.json'daki nihai pipeline ve baseline ile
    15 test karesinde (02) tahmin yapılır; referanslar OKUNMADAN
    test_predictions_locked.csv yazılır. Bu dosya ayrı bir commit'le kaydedilir.
Adım 2 - degerlendir(): kilit dosyası varken 02_GT/TRA referansları okunur,
    test_results.csv ve özet metrikler üretilir. Tahminler yeniden hesaplanmaz,
    kilit dosyasından okunur.
"""
import csv
import json

from .secim import csv_oku
from .veri import KILIT_DOSYASI, KOK, referans_say
from .yontemler import metrikler, say_ve_olc

NIHAI_JSON = KOK / "final_pipeline.json"
TEST_CSV = KOK / "test_results.csv"
TEST_OZET_CSV = KOK / "sonuclar" / "test_summary.csv"


def kilitle():
    if KILIT_DOSYASI.exists():
        raise FileExistsError("Tahminler zaten kilitli; yeniden üretilmez.")
    nihai = json.loads(NIHAI_JSON.read_text(encoding="utf-8"))
    test = csv_oku()["test"]
    kareler = [(s, k) for s, k, _ in test]
    tb = say_ve_olc(kareler, nihai["baseline"]["ayar"])
    tn = say_ve_olc(kareler, nihai["nihai_pipeline"]["ayar"])
    with open(KILIT_DOSYASI, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sekans", "kare", "test_blogu", "baseline_tahmin", "nihai_tahmin",
                    "baseline_sure_sn", "nihai_sure_sn"])
        for (s, k, b), xb, xn in zip(test, tb, tn):
            w.writerow([s, k, b, xb["tahmin"], xn["tahmin"], round(xb["sure_sn"], 4), round(xn["sure_sn"], 4)])
    return KILIT_DOSYASI


def kilitli_tahminler():
    with open(KILIT_DOSYASI, encoding="utf-8") as f:
        return [{**r, "kare": int(r["kare"]), "test_blogu": int(r["test_blogu"]),
                 "baseline_tahmin": int(r["baseline_tahmin"]), "nihai_tahmin": int(r["nihai_tahmin"]),
                 "baseline_sure_sn": float(r["baseline_sure_sn"]), "nihai_sure_sn": float(r["nihai_sure_sn"])}
                for r in csv.DictReader(f)]


def degerlendir():
    satirlar = kilitli_tahminler()
    for r in satirlar:
        r["gercek"] = referans_say(r["sekans"], r["kare"])  # kilit yoksa PermissionError
        r["baseline_mutlak_hata"] = abs(r["baseline_tahmin"] - r["gercek"])
        r["nihai_mutlak_hata"] = abs(r["nihai_tahmin"] - r["gercek"])
    alan = ["sekans", "kare", "test_blogu", "gercek", "baseline_tahmin", "nihai_tahmin",
            "baseline_mutlak_hata", "nihai_mutlak_hata"]
    with open(TEST_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alan, extrasaction="ignore")
        w.writeheader()
        w.writerows(satirlar)
    g = [r["gercek"] for r in satirlar]
    ozet = {
        "Baseline": metrikler(g, [r["baseline_tahmin"] for r in satirlar], [r["baseline_sure_sn"] for r in satirlar]),
        "Nihai pipeline": metrikler(g, [r["nihai_tahmin"] for r in satirlar], [r["nihai_sure_sn"] for r in satirlar]),
    }
    TEST_OZET_CSV.parent.mkdir(exist_ok=True)
    with open(TEST_OZET_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["yontem", "MAE", "RMSE", "Bias", "Tam_dogru_orani", "Ort_sure_sn"])
        for ad, m in ozet.items():
            w.writerow([ad] + [round(m[k], 4) for k in ("MAE", "RMSE", "Bias", "Tam_dogru_orani", "Ort_sure_sn")])
    return satirlar, ozet


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["kilitle"]:
        print("yazildi:", kilitle())
    elif sys.argv[1:] == ["degerlendir"]:
        s, o = degerlendir()
        for r in s:
            print(r["test_blogu"], r["kare"], r["gercek"], r["baseline_tahmin"], r["nihai_tahmin"])
        print(json.dumps(o, indent=1))
    else:
        print("kullanim: python -m src.test kilitle | degerlendir")
