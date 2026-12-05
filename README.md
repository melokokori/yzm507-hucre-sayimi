# Klasik Görüntü İşleme ile Mikroskobik Hücre Sayımı

YZM507 Sayısal Görüntü İşleme, yüksek lisans ara sınav projesi. Melih Turgut (244309019).

Ardışık floresan mikroskopi görüntülerinde hücre çekirdeklerini **yalnız klasik yöntemlerle** (yoğunluk
dönüşümü, uzamsal filtre, eşikleme, morfoloji, bağlı bileşen, distance transform + watershed) segmente edip
sayan bir sistem. 44 kontrollü deney yapılır, 4 aday pipeline doğrulamada karşılaştırılır, nihai pipeline test
verisine dokunmadan kilitlenir ve 15 bağımsız test karesinde ölçülür. Derin öğrenme kullanılmaz.

## Veri seti

Cell Tracking Challenge, **Fluo-N2DH-GOWT1** eğitim arşivi (01 ve 02 sekansları, referans `*_GT/TRA`):

- Sayfa: https://celltrackingchallenge.net/2d-datasets/
- İndirme: https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip

Lisans gereği veri seti ve ondan üretilen görüntüler **depoya konmaz** (`.gitignore`). Arşiv `veri/` altına
açılmalıdır:

```
veri/Fluo-N2DH-GOWT1/01/t000.tif ... t091.tif
veri/Fluo-N2DH-GOWT1/01_GT/TRA/man_track000.tif ...
veri/Fluo-N2DH-GOWT1/02/...   veri/Fluo-N2DH-GOWT1/02_GT/TRA/...
```

`main.ipynb`'nin ilk kod hücresi, `veri/Fluo-N2DH-GOWT1/` yoksa arşivi resmî adresten indirip açar.

## Random seed

Öğrenci numarasının son 5 hanesi + 2026 = 09019 + 2026 = **11045** (`src/secim.py`, `numpy.random.default_rng`).

## Gereksinimler

Python **≥ 3.12** ve `requirements.txt` (numpy 2.5.5, scipy 1.18.1, scikit-image 0.26.0, opencv-python-headless
5.1.0.95, matplotlib 3.11.2, pandas 3.1.1, jupyter). Geliştirme Python 3.14.5 ile yapıldı. scikit-image ≥ 0.26
gereklidir (`remove_small_objects(max_size=...)`).

## Çalıştırma

**Jupyter (yerel):**

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook main.ipynb       # Kernel > Restart & Run All
```

**Google Colab:** yeni bir defterde depoyu klonlayıp defteri çalıştırın (özel depo için kişisel erişim
belirteci gerekir):

```python
!git clone https://<KULLANICI>:<TOKEN>@github.com/<KULLANICI>/<DEPO>.git
%cd <DEPO>
!pip install -q -r requirements.txt
!jupyter nbconvert --to notebook --execute main.ipynb --output main_ciktili.ipynb
```

Ya da klonladıktan sonra `main.ipynb`'yi Colab'da açıp hücreleri sırayla çalıştırın. Çalışma dizini depo kökü
olmalıdır. Veri yoksa ilk hücre indirir.

### Çalıştırma sırası

`main.ipynb` modülleri şu sırayla çağırır. Modüller tek başına da çalışır (`python -m src.<modül>`):

| Adım | Modül | Ne yapar | Ödev bölümü |
|---|---|---|---|
| 1 | `src/veri.py` | yollar, TIFF okuma, TRA'dan referans sayısı (test referansı kilitten önce okunamaz) | 2, 4 |
| 2 | `src/secim.py` | seed ile 10 geliştirme / 5 doğrulama / 3×5 test karesi → `selected_frames.csv` | 3 |
| 3 | `src/deneyler.py` | baseline min. alan seçimi + 39 kontrollü deney → `experiments.csv` | 5–10 |
| 4 | `src/dogrulama.py` | her ailenin en iyisi = aday A–D, doğrulama, seçim → `validation_results.csv`, `final_pipeline.json` | 11 |
| 5 | `src/test.py kilitle` | referans okumadan test tahminleri → `test_predictions_locked.csv` (**ayrı commit**) | 12 |
| 6 | `src/test.py degerlendir` | kilitli tahminler + referanslar → `test_results.csv`, `sonuclar/test_summary.csv` | 13 |
| 7 | `src/analiz.py` | hata ayrıştırması (yanlış alarm / bölünme / kaçırma / birleşme) → `sonuclar/hata_analizi*.csv` | 13–15 |
| 8 | `src/gorsel.py` | Şekil 1–7 ve deney grafiği | 14, 17 |

Kilit dosyası varken defter deney ve doğrulama tablolarını yeniden hesaplar ama **üzerine yazmaz**. Bunun yerine
sayımların kayıtla, seçimin `final_pipeline.json` ile ve test tahminlerinin kilit dosyasıyla birebir aynı olduğunu
kontrol eder. Kilit dosyası silinip yeniden üretilmemelidir.

## Nihai pipeline (Pipeline B, deney E13)

```
gri görüntü → Gauss 3×3 → adaptif ortalama eşik (blok 101, C = 2) → alanı < 300 px bileşenleri sil
            → 8-komşu bağlı bileşen etiketleme → hücre sayısı
```

Baseline: Otsu → alanı < 50 px bileşenleri sil → 8-komşu bağlı bileşen → sayım.

| | MAE | RMSE | Bias | Tam doğru | Süre |
|---|---|---|---|---|---|
| Doğrulama, nihai (5 kare) | 1,00 | 1,00 | +1,00 | %0 | 23,6 ms |
| Test, baseline (15 kare) | 8,93 | 9,49 | −8,93 | %0 | 37,9 ms |
| **Test, nihai (15 kare)** | **2,47** | **2,86** | **−2,20** | **%13,3** | **20,7 ms** |

Testteki eksik sayımın tamamı test sekansındaki sönük çekirdeklerin kaçırılmasından gelir. Ayrıntı teknik
raporda.

## Üretilen dosyalar

| Dosya | İçerik |
|---|---|
| `selected_frames.csv` | grup, sekans, kare, dosya, test bloğu, seed, kabul denemesi |
| `experiments.csv` | 44 konfigürasyon: aşama, değişen adım, yöntem/parametreler, MAE, RMSE, Bias, tam doğru oranı, süre, kare başına tahminler, ayar JSON |
| `validation_results.csv` | baseline + 4 aday: doğrulama MAE, RMSE, Bias, süre, adım sayısı, seçim |
| `sonuclar/validation_per_frame.csv` | doğrulama karesi başına gerçek, tahmin, hata |
| `final_pipeline.json` | seed, seçim kuralı, nihai pipeline, baseline ve aday ayarları |
| `test_predictions_locked.csv` | test referansları okunmadan kaydedilen baseline ve nihai tahminler |
| `test_results.csv` | 15 test karesi: gerçek, tahminler, mutlak hatalar |
| `sonuclar/test_summary.csv` | testte MAE, RMSE, Bias, exact-count accuracy, ortalama süre |
| `sonuclar/hata_analizi.csv`, `hata_analizi_ozet.csv` | kare ve grup başına hata bileşenleri, sönük hücre sayısı |
| `sonuclar/grafikler/` | Şekil 1 (akış), 5 (zamansal), 7 (hata ayrıştırması), deney MAE grafiği, histogramlar (veri görüntüsü içermez) |
| `rapor_gorseller/` | Şekil 2, 3, 4, 6 (veri görüntüsü içerir, **depoda yok**, yalnız raporda) |

`araclar/defter_olustur.py` `main.ipynb`'yi, `araclar/rapor_olustur.py` teknik raporu üretir. Depodaki defterde
gömülü çıktı yoktur.
