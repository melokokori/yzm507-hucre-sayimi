"""main.ipynb'yi üretir (hücreler burada tanımlı; defter elle düzenlenmez)."""
from pathlib import Path

import nbformat as nbf

KOK = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    M("# Klasik Görüntü İşleme ile Mikroskobik Hücre Sayımı\n"
      "YZM507 Sayısal Görüntü İşleme, ara sınav projesi. Veri seti: Cell Tracking Challenge "
      "Fluo-N2DH-GOWT1 (eğitim arşivi). Seed = 09019 + 2026 = **11045**.\n\n"
      "Defter baştan sona çalıştırıldığında aynı veri bölünmesini, deneyleri, doğrulama seçimini ve "
      "test sonuçlarını üretir. Kod `src/` modüllerindedir; bu defter onları sırayla çağırır.\n\n"
      "**Veri:** `veri/Fluo-N2DH-GOWT1/` altına açılmış olmalı (README). Colab'da ilk hücre arşivi indirir."),
    C("import sys, os, pathlib, json, warnings\n"
      "warnings.filterwarnings('ignore')\n"
      "KOK = pathlib.Path.cwd()\n"
      "# Colab: depoyu klonladıktan sonra veri yoksa resmî adresten indir\n"
      "if not (KOK / 'veri' / 'Fluo-N2DH-GOWT1').exists():\n"
      "    import urllib.request, zipfile\n"
      "    (KOK / 'veri').mkdir(exist_ok=True)\n"
      "    z = KOK / 'veri' / 'Fluo-N2DH-GOWT1.zip'\n"
      "    urllib.request.urlretrieve('https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip', z)\n"
      "    zipfile.ZipFile(z).extractall(KOK / 'veri')\n"
      "sys.path.insert(0, str(KOK))\n"
      "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
      "from IPython.display import Image, display\n"
      "from src import veri, secim, yontemler, deneyler, dogrulama, test, gorsel\n"
      "pd.set_option('display.max_colwidth', 60)"),
    M("## 1. Veri setinin ön incelemesi (yalnız 01 sekansı)\n"
      "Test sekansı 02'ye pipeline kilitlenene kadar bakılmaz."),
    C("satir = []\n"
      "for k in range(0, 92, 10):\n"
      "    im = veri.goruntu_oku('01', k)\n"
      "    p = np.percentile(im, [1, 50, 90, 99, 99.9])\n"
      "    satir.append({'kare': k, 'boyut': im.shape, 'tip': str(im.dtype), 'min': int(im.min()), 'max': int(im.max()),\n"
      "                  'p50': p[1], 'p90': p[2], 'p99': p[3], 'p99.9': p[4], 'referans': veri.referans_say('01', k)})\n"
      "pd.DataFrame(satir)"),
    M("Görüntüler 8 bit, 1024×1024; piksellerin %90'ı 6'nın altında (çok karanlık arka plan). Hücre "
      "parlaklıkları çok farklı: birkaç parlak çekirdek ve çok sayıda sönük çekirdek var. Global eşiklerin "
      "sönük hücreleri kaçırması bu yüzden beklenen ana güçlük."),
    C("display(Image(str(gorsel.histogram_grafigi())))"),
    M("## 2. Geliştirme / doğrulama / test seçimi (Bölüm 3)"),
    C("secilen = secim.kareleri_sec()\n"
      "secim.csv_yaz(secilen)   # aynı seed -> aynı dosya (git'te değişiklik görünmez)\n"
      "sf = pd.read_csv('selected_frames.csv')\n"
      "display(sf.groupby('grup')['kare'].apply(list).to_frame())\n"
      "sf"),
    M("## 3. Baseline ve kontrollü deneyler (Bölüm 5-10)\n"
      "Baseline: gri → Otsu → bağlı bileşen (8-komşu) → say. Tek serbest parametresi olan minimum alan, "
      "geliştirme kümesindeki MAE'ye göre {0, 50, 100, 200, 300} içinden seçilir. Diğer deneylerde her aşamada "
      "bir önceki aşamanın ayarı sabit tutulup tek adım değiştirilir."),
    C("baseline, ref_gel, kayitlar = deneyler.calistir_hepsi()\n"
      "print('geliştirme referansları:', ref_gel, '| baseline:', baseline)\n"
      "ex = pd.read_csv('experiments.csv')\n"
      "ex[['deney_id','asama','degisen','yogunluk','filtre','segmentasyon','morfoloji','ayirma','min_alan',\n"
      "    'MAE','RMSE','Bias','Ort_sure_sn']]"),
    C("display(Image(str(gorsel.deney_grafigi())))"),
    M("## 4. Doğrulama ve nihai pipeline seçimi (Bölüm 11)"),
    C("ref_dog, sat, nihai = dogrulama.calistir()\n"
      "print('doğrulama referansları:', ref_dog)\n"
      "display(pd.read_csv('validation_results.csv'))\n"
      "display(pd.read_csv('sonuclar/validation_per_frame.csv').pivot(index='kare', columns='pipeline', values='hata'))\n"
      "print(json.dumps(nihai['nihai_pipeline'], ensure_ascii=False, indent=1))"),
    M("## 5. Görsel karşılaştırmalar (geliştirme karesi 01/t031)\n"
      "Veri seti görüntüsü içeren şekiller `rapor_gorseller/` altına yazılır ve repoya konmaz."),
    C("for f in [gorsel.sekil1_akis(nihai), gorsel.sekil2_yogunluk(), gorsel.sekil3_segment_morf(),\n"
      "          gorsel.sekil4_asamalar(nihai)]:\n"
      "    display(Image(str(f)))"),
    M("## 6. Kilitleme: test tahminleri referans okunmadan kaydedilir (Bölüm 12)\n"
      "`test_predictions_locked.csv` ilk kez üretildiğinde ayrı bir commit ile kaydedildi. Dosya zaten varsa "
      "yeniden üretilmez; bunun yerine tahminlerin aynı kodla yeniden üretilebildiği kontrol edilir."),
    C("if not veri.KILIT_DOSYASI.exists():\n"
      "    test.kilitle()\n"
      "kilit = pd.read_csv(veri.KILIT_DOSYASI)\n"
      "yeniden = yontemler.say_ve_olc([('02', k) for k in kilit.kare], nihai['nihai_pipeline']['ayar'])\n"
      "print('kilitli tahminler yeniden üretilebiliyor mu?', [x['tahmin'] for x in yeniden] == list(kilit.nihai_tahmin))\n"
      "kilit"),
    M("## 7. Bağımsız test performansı (Bölüm 13)"),
    C("ts, ozet = test.degerlendir()\n"
      "display(pd.read_csv('test_results.csv'))\n"
      "pd.read_csv('sonuclar/test_summary.csv')"),
    M("## 8. Zamansal analiz ve örnekler (Bölüm 14)"),
    C("display(Image(str(gorsel.sekil5_zamansal())))\n"
      "display(Image(str(gorsel.sekil6_ornekler(nihai))))"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, KOK / "main.ipynb")
print("yazildi", KOK / "main.ipynb")
