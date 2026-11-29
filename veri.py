import os

import numpy as np
import pandas as pd

HAM = os.environ.get("ENERJI_VERI", "data/household_power_consumption.txt")
DOGRULAMA_BAS, TEST_BAS, TEST_SON = "2010-01-01", "2010-07-01", "2010-11-25"


def saatlik():
    df = pd.read_csv(HAM, sep=";", na_values="?", usecols=["Date", "Time", "Global_active_power"], low_memory=False)
    df.index = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    g = df["Global_active_power"].astype(float)
    saat = g.resample("h").mean()
    dolu = g.resample("h").count()
    # bir saatin yarisindan azi olculmusse o saati eksik sayiyorum
    saat[dolu < 30] = np.nan
    saat = saat["2006-12-17":TEST_SON + " 23:00"]
    olculen = saat.notna()
    # egitimde kullanabilmek icin bosluklari dolduruyorum, ama skoru sadece olculen saatlerde hesapliyorum
    dolu_seri = saat.interpolate(limit_direction="both")
    return pd.DataFrame({"kw": dolu_seri, "olculen": olculen})


def gun_matrisi(df):
    # her satir bir gun, 24 sutun saat
    gunler = df.index.normalize().unique()
    kw = df["kw"].values.reshape(len(gunler), 24)
    olc = df["olculen"].values.reshape(len(gunler), 24)
    return gunler, kw, olc


def bolum(gunler):
    d = gunler < pd.Timestamp(DOGRULAMA_BAS)
    t = gunler >= pd.Timestamp(TEST_BAS)
    return d, ~d & ~t, t


def skor(tahmin, gercek, olculen):
    h = (tahmin - gercek)[olculen]
    return {"mae": round(float(np.abs(h).mean()), 4), "rmse": round(float(np.sqrt((h ** 2).mean())), 4)}
