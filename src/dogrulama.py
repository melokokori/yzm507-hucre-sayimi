"""aday pipeline'ın 5 doğrulama karesinde karşılaştırılması ve nihai seçim (Bölüm 11).

Seçim kuralı: en düşük doğrulama MAE; eşitlikte RMSE, sonra ortalama süre,
sonra adım sayısı (sadelik). Sonuç: validation_results.csv, final_pipeline.json
"""
import csv
import json

from .deneyler import adaylari_sec, baseline_sec, calistir_hepsi, gelistirme_verisi
from .secim import SEED, csv_oku
from .veri import KOK, referans_say
from .yontemler import metrikler, say_ve_olc, tamamla

DOGRULAMA_CSV = KOK / "validation_results.csv"
DOGRULAMA_KARE_CSV = KOK / "sonuclar" / "validation_per_frame.csv"
NIHAI_JSON = KOK / "final_pipeline.json"


def adim_sayisi(ayar):
    p = tamamla(ayar)
    n = len(p["morfoloji"]) + 1  # segmentasyon
    n += p["yogunluk"][0] != "orijinal"
    n += p["yumusatma"][0] != "yok"
    n += p["keskin"][0] != "yok"
    n += p["ayirma"][0] != "yok"
    n += bool(p["min_alan"])
    return n


def dogrula(adaylar, baseline):
    kareler = [(s, k) for s, k, _ in csv_oku()["dogrulama"]]
    referans = [referans_say(s, k) for s, k in kareler]
    satirlar, kare_satirlari = [], []
    for ad, aday in [("Baseline", {"kaynak_deney": "baseline", "ayar": baseline})] + list(adaylar.items()):
        r = say_ve_olc(kareler, aday["ayar"])
        t = [x["tahmin"] for x in r]
        m = metrikler(referans, t, [x["sure_sn"] for x in r])
        satirlar.append({"pipeline": ad, "kaynak_deney": aday["kaynak_deney"], **m,
                         "adim_sayisi": adim_sayisi(aday["ayar"]), "ayar": aday["ayar"]})
        for (s, k), g, x in zip(kareler, referans, r):
            kare_satirlari.append({"pipeline": ad, "kare": f"{s}/t{k:03d}", "gercek": g,
                                   "tahmin": x["tahmin"], "hata": x["tahmin"] - g,
                                   "sure_sn": round(x["sure_sn"], 4)})
    adaylar_satir = [s for s in satirlar if s["pipeline"] != "Baseline"]
    secilen = min(adaylar_satir, key=lambda s: (round(s["MAE"], 6), round(s["RMSE"], 6),
                                                 s["Ort_sure_sn"], s["adim_sayisi"]))
    for s in satirlar:
        s["secim"] = "SEÇİLDİ" if s is secilen else ("referans" if s["pipeline"] == "Baseline" else "")
    return referans, satirlar, kare_satirlari, secilen


def yaz(satirlar, kare_satirlari, secilen, baseline, adaylar):
    alan = ["pipeline", "kaynak_deney", "MAE", "RMSE", "Bias", "Tam_dogru_orani", "Ort_sure_sn",
            "adim_sayisi", "secim", "ayar"]
    with open(DOGRULAMA_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alan)
        w.writeheader()
        for s in satirlar:
            w.writerow({a: (round(s[a], 4) if isinstance(s[a], float) else
                            json.dumps(s[a], ensure_ascii=False) if a == "ayar" else s[a]) for a in alan})
    DOGRULAMA_KARE_CSV.parent.mkdir(exist_ok=True)
    with open(DOGRULAMA_KARE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(kare_satirlari[0].keys()))
        w.writeheader()
        w.writerows(kare_satirlari)
    nihai = {
        "seed": SEED,
        "secim_kurali": "en dusuk dogrulama MAE; esitlikte RMSE, ortalama sure, adim sayisi",
        "nihai_pipeline": {"ad": secilen["pipeline"], "kaynak_deney": secilen["kaynak_deney"],
                           "ayar": tamamla(secilen["ayar"])},
        "baseline": {"ayar": tamamla(baseline)},
        "adaylar": {ad: {"kaynak_deney": a["kaynak_deney"], "ayar": tamamla(a["ayar"])}
                    for ad, a in adaylar.items()},
    }
    NIHAI_JSON.write_text(json.dumps(nihai, ensure_ascii=False, indent=2), encoding="utf-8")
    return nihai


def calistir(dosyaya_yaz=True):
    """dosyaya_yaz=False (kilit sonrası): seçim yeniden yapılır, kayıtlı final_pipeline.json ile
    karşılaştırılır; dosyaların üzerine yazılmaz."""
    baseline, _, kayitlar = calistir_hepsi(yaz=dosyaya_yaz)
    adaylar = adaylari_sec(kayitlar)
    referans, satirlar, kare_satirlari, secilen = dogrula(adaylar, baseline)
    if dosyaya_yaz:
        nihai = yaz(satirlar, kare_satirlari, secilen, baseline, adaylar)
    else:
        nihai = json.loads(NIHAI_JSON.read_text(encoding="utf-8"))
        assert nihai["nihai_pipeline"]["ayar"] == tamamla(secilen["ayar"]), "seçim kayıttan farklı!"
    return referans, satirlar, nihai


if __name__ == "__main__":
    ref, sat, nihai = calistir()
    print("dogrulama referans", ref)
    for s in sat:
        print(f"{s['pipeline']:11s} {s['kaynak_deney']:9s} MAE {s['MAE']:.2f} RMSE {s['RMSE']:.2f} "
              f"Bias {s['Bias']:+.2f} tam {s['Tam_dogru_orani']:.0%} {s['Ort_sure_sn']*1000:.0f} ms "
              f"adim {s['adim_sayisi']} {s['secim']}")
    print("NIHAI:", nihai["nihai_pipeline"]["ad"], nihai["nihai_pipeline"]["kaynak_deney"])
