"""Veri seti yolları, görüntü okuma ve referans hücre sayıları.

Veri seti (Cell Tracking Challenge, Fluo-N2DH-GOWT1 eğitim arşivi) repoya
konmaz; README'deki bağlantıdan indirilip `veri/` altına açılır:

    veri/Fluo-N2DH-GOWT1/01/t000.tif ...
    veri/Fluo-N2DH-GOWT1/01_GT/TRA/man_track000.tif ...
"""
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "Fluo-N2DH-GOWT1"
KILIT_DOSYASI = KOK / "test_predictions_locked.csv"

SEKANS_UZUNLUGU = {"01": 92, "02": 92}  # t000 ... t091


def goruntu_yolu(sekans: str, kare: int) -> Path:
    return VERI / sekans / f"t{kare:03d}.tif"


def goruntu_oku(sekans: str, kare: int) -> np.ndarray:
    """8 bit gri seviye ham görüntü (1024x1024, uint8).

    TIFF'ler LZW sıkıştırmalı; OpenCV bunu ek paket gerektirmeden okur.
    """
    yol = goruntu_yolu(sekans, kare)
    img = cv2.imread(str(yol), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(yol)
    return img


def referans_say(sekans: str, kare: int) -> int:
    """Referans hücre sayısı: TRA etiket görüntüsündeki sıfır dışı farklı kimlikler.

    Test sekansının (02) referansları, tahminler kilitlenmeden okunamaz:
    test_predictions_locked.csv yoksa hata verir (test sızıntısını önler).
    """
    if sekans == "02" and not KILIT_DOSYASI.exists():
        raise PermissionError(
            "Test referansları kilitli: önce test_predictions_locked.csv kaydedilmeli."
        )
    yol = VERI / f"{sekans}_GT" / "TRA" / f"man_track{kare:03d}.tif"
    etiket = cv2.imread(str(yol), cv2.IMREAD_UNCHANGED)
    if etiket is None:
        raise FileNotFoundError(yol)
    kimlikler = np.unique(etiket)
    return int(np.count_nonzero(kimlikler))
