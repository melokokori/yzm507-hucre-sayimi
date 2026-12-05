"""Teknik raporu (Bölüm 16-17) üretir: rapor/rapor.html -> rapor/*.pdf (Edge headless).

Tablolar CSV'lerden otomatik doldurulur (kod-rapor tutarlılığı, Bölüm 20.10).
Metin rapor/metin.html'dedir; {{TABLO_n}} yer tutucuları burada doldurulur.
Rapor veri seti görüntüleri içerdiğinden repoya konmaz (rapor/ .gitignore'da).

Kullanım:  python araclar/rapor_olustur.py
"""
import csv
import json
import subprocess
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
RAPOR = KOK / "rapor"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
PDF_ADI = "YZM507_Vize_Raporu_Melih_Turgut_244309019.pdf"
GITHUB = "https://github.com/melokokori/yzm507-hucre-sayimi (özel depo; öğretim üyesine erişim verildi)"


def oku(yol):
    with open(KOK / yol, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sayi(x, n=2):
    return f"{float(x):.{n}f}".replace(".", ",")


def tablo(baslik, kolonlar, satirlar, sinif=""):
    h = "".join(f"<th>{k}</th>" for k in kolonlar)
    b = "".join("<tr" + (f' class="{s[0]}"' if isinstance(s, tuple) else "") + ">"
                + "".join(f"<td>{v}</td>" for v in (s[1] if isinstance(s, tuple) else s)) + "</tr>"
                for s in satirlar)
    return f'<table class="{sinif}"><caption>{baslik}</caption><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def tablo1():
    sf = oku("selected_frames.csv")
    ref = {}
    for r in oku("sonuclar/hata_analizi.csv"):
        if r["yontem"] == "Baseline":
            ref[(r["sekans"], int(r["kare"]))] = r["gercek"]
    satir = []
    amac = {"gelistirme": "yöntem ve parametre deneyleri (Tablo 2)",
            "dogrulama": "aday pipeline karşılaştırması ve nihai seçim (Tablo 3)",
            "test": "kilitli pipeline'ın bağımsız ölçümü (Tablo 4-5)"}
    ad = {"gelistirme": "Geliştirme", "dogrulama": "Doğrulama", "test": "Test"}
    for g in ("gelistirme", "dogrulama"):
        s = [r for r in sf if r["grup"] == g]
        satir.append([ad[g], f"01 ({len(s)})", ", ".join(f"t{int(r['kare']):03d}" for r in s),
                      ", ".join(ref[("01", int(r["kare"]))] for r in s), amac[g]])
    for b in ("1", "2", "3"):
        s = [r for r in sf if r["grup"] == "test" and r["test_blogu"] == b]
        satir.append([f"Test bloğu {b}", "02 (5)", ", ".join(f"t{int(r['kare']):03d}" for r in s),
                      ", ".join(ref[("02", int(r["kare"]))] for r in s), amac["test"] if b == "1" else "〃"])
    return tablo("Tablo 1. Rastgele seçilen görüntüler ve veri grupları (seed = 11045; dosya adı "
                 "<code>Fluo-N2DH-GOWT1/&lt;sekans&gt;/tNNN.tif</code>; seçim 1. denemede kabul edildi)",
                 ["Grup", "Sekans (adet)", "Kareler", "Referans hücre sayıları", "Kullanım amacı"], satir, "t1")


def tablo2():
    aday = {"E07": "A", "E13": "B", "E33": "C", "E37": "D"}
    satir = []
    for r in oku("experiments.csv"):
        mae = sayi(r["MAE"], 1)
        did = r["deney_id"]
        etiket = did + (f" <b>({aday[did]})</b>" if did in aday else "")
        sinif = "secili" if did == "E13" else ("baseline" if did == "B_min50" else "")
        morf = r["morfoloji"].replace(" -> ", "→").replace("open", "aç").replace("close", "kapa") \
            .replace("erode", "aşın").replace("dilate", "genişlet").replace("doldur", "doldur")
        ayir = "" if r["ayirma"] == "yok" else r["ayirma"].replace("watershed ", "WS md=")
        satir.append((sinif, [etiket, r["yogunluk"].replace("orijinal", "orj.").replace("germe 1 99.5", "germe 1–99,5")
                              .replace("clahe 2 8", "CLAHE 2/8").replace("eslesme 31", "eşleme t031")
                              .replace("histeq", "hist. eşitl."),
                              r["filtre"].replace("gauss", "G").replace("median", "M").replace("unsharp 2 1", "unsharp σ2 k1")
                              .replace("laplace 0.5", "Laplace 0,5").replace("yok", "–"),
                              r["segmentasyon"].replace("adaptif", "adapt.").replace("pencere", "pencere")
                              .replace("sabit", "sabit T=").replace("T= ", "T="),
                              (morf if morf != "yok" else "–") + (f"; {ayir}" if ayir else ""),
                              r["min_alan"], mae, sayi(r["RMSE"]), sayi(r["Bias"], 1),
                              f"{float(r['Ort_sure_sn']) * 1000:.0f}"]))
    return tablo("Tablo 2. Geliştirme kümesinde (10 kare) 44 kontrollü konfigürasyon. B_minX: baseline "
                 "(Otsu + bağlı bileşen) min. alan taraması; (A)–(D): doğrulamaya giden adaylar; yeşil satır: "
                 "nihai pipeline; G: Gauss, M: median, k: çekirdek kenarı (px), r: disk yarıçapı (px), "
                 "WS: distance-transform watershed (md = tepe arası min. mesafe); süre = görüntü başına ms",
                 ["Deney", "Yoğunluk", "Filtre", "Segment.", "Morfoloji / ayırma", "Min alan", "MAE", "RMSE",
                  "Bias", "ms"], satir, "t2")


def tablo3():
    satir = []
    for r in oku("validation_results.csv"):
        ayar = json.loads(r["ayar"])
        kisa = ", ".join(f"{k}: {' '.join(map(str, v)) if isinstance(v, list) else v}" for k, v in ayar.items())
        kisa = kisa.replace("], [", " → ").replace("[", "").replace("]", "").replace("'", "")
        sinif = "secili" if r["secim"] == "SEÇİLDİ" else ""
        satir.append((sinif, [r["pipeline"], r["kaynak_deney"], kisa, sayi(r["MAE"]), sayi(r["RMSE"]),
                              sayi(r["Bias"], 1), sayi(float(r["Ort_sure_sn"]) * 1000, 1), r["adim_sayisi"],
                              r["secim"]]))
    return tablo("Tablo 3. Aday pipeline'ların 5 doğrulama karesindeki performansı (seçim kuralı: en düşük MAE; "
                 "eşitlikte RMSE, sonra ortalama süre, sonra adım sayısı)",
                 ["Pipeline", "Kaynak", "Ayar", "MAE", "RMSE", "Bias", "Ort. süre (ms)", "Adım", "Seçim"],
                 satir, "t3")


def tablo4():
    satir = []
    for i, r in enumerate(oku("test_results.csv"), 1):
        satir.append([f"Frame {i}", f"02/t{int(r['kare']):03d}", r["test_blogu"], r["gercek"],
                      r["baseline_tahmin"], r["nihai_tahmin"], r["baseline_mutlak_hata"], r["nihai_mutlak_hata"]])
    return tablo("Tablo 4. On beş test karesinde gerçek ve tahmin edilen hücre sayıları "
                 "(tahminler <code>test_predictions_locked.csv</code>'den, referanslar kilitten sonra okundu)",
                 ["Kare", "Dosya", "Blok", "Gerçek sayı", "Baseline tahmini", "Nihai tahmin",
                  "Baseline mutlak hata", "Nihai mutlak hata"], satir, "t4")


def tablo5():
    satir = []
    for r in oku("sonuclar/test_summary.csv"):
        satir.append(("secili" if r["yontem"] != "Baseline" else "",
                      [r["yontem"], sayi(r["MAE"]), sayi(r["RMSE"]), sayi(r["Bias"]),
                       f"%{float(r['Tam_dogru_orani']) * 100:.1f}".replace(".", ","),
                       f"{float(r['Ort_sure_sn']) * 1000:.1f} ms".replace(".", ",")]))
    return tablo("Tablo 5. Baseline ve nihai pipeline'ın test performans metrikleri (15 kare)",
                 ["Yöntem", "MAE", "RMSE", "Bias", "Exact-count Accuracy", "Ortalama süre"], satir, "t5")


def tablo6():
    ad = {"gelistirme": "Geliştirme", "dogrulama": "Doğrulama", "test": "Test"}
    satir = []
    for r in oku("sonuclar/hata_analizi_ozet.csv"):
        satir.append(("secili" if r["yontem"] != "Baseline" else "",
                      [ad[r["grup"]], r["yontem"], sayi(r["gercek"]), sayi(r["tahmin"]),
                       f"{sayi(r['yanlis_alarm'])} ({sayi(r['yanlis_alarm_kenarda'])})", sayi(r["bolunme"]),
                       sayi(r["kacirilan"]), sayi(r["birlesme_kaybi"]), sayi(r["sonuk_hucre"]),
                       f"{sayi(r['bulunan_hucre_ort_yogunluk'], 1)} / {sayi(r['kacan_hucre_ort_yogunluk'], 1)}"]))
    return tablo("Tablo 6. Hata ayrıştırması, kare başına ortalama "
                 "(tahmin − gerçek = yanlış alarm + bölünme − kaçırılan − birleşme kaybı). Parantez: görüntü "
                 "kenarına değen yanlış alarm. Sönük: ortalama yoğunluğu &lt; 5 olan referans hücre. "
                 "Son sütun: bulunan / kaçırılan hücrelerin ortalama yoğunluğu (0–255)",
                 ["Grup", "Yöntem", "Gerçek", "Tahmin", "Yanlış alarm (kenar)", "Bölünme", "Kaçırılan",
                  "Birleşme", "Sönük hücre", "Yoğunluk bulunan / kaçan"], satir, "t6")


def main():
    metin = (RAPOR / "metin.html").read_text(encoding="utf-8").replace("[[GITHUB]]", GITHUB)
    for n, f in enumerate((tablo1, tablo2, tablo3, tablo4, tablo5, tablo6), 1):
        metin = metin.replace(f"{{{{TABLO_{n}}}}}", f())
    assert "{{" not in metin, "doldurulmamış yer tutucu var"
    html = RAPOR / "rapor.html"
    html.write_text(metin, encoding="utf-8")
    pdf = RAPOR / PDF_ADI
    subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, timeout=180)
    print("yazildi", pdf)


if __name__ == "__main__":
    main()
