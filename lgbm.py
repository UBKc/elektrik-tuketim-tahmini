import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from veri import bolum, gun_matrisi, saatlik, skor


def ozellikler(gunler, kw):
    # gece 00:00 da ertesi 24 saati tahmin ediyorum, sadece bir onceki gune kadarki veriyi kullaniyorum
    satir = []
    for d in range(14, len(gunler)):
        dun = kw[d - 1]
        son7 = kw[d - 7:d]
        for h in range(24):
            satir.append({
                "gun": d, "saat": h, "haftanin_gunu": gunler[d].dayofweek, "ay": gunler[d].month,
                "yilin_gunu": gunler[d].dayofyear,
                "dun_ayni_saat": dun[h], "iki_gun_once": kw[d - 2, h], "hafta_once": kw[d - 7, h], "iki_hafta_once": kw[d - 14, h],
                "dun_ort": dun.mean(), "dun_son_saat": dun[23], "dun_max": dun.max(),
                "son7_ayni_saat_ort": son7[:, h].mean(), "son7_ort": son7.mean(),
                "hedef": kw[d, h],
            })
    return pd.DataFrame(satir)


if __name__ == "__main__":
    df = saatlik()
    gunler, kw, olc = gun_matrisi(df)
    X = ozellikler(gunler, kw)
    e, d, t = bolum(gunler)
    sutun = [c for c in X.columns if c not in ("gun", "hedef")]
    me, md, mt = e[X["gun"]], d[X["gun"]], t[X["gun"]]
    t0 = time.time()
    model = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.02, num_leaves=31, min_child_samples=40,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
    model.fit(X.loc[me, sutun], X.loc[me, "hedef"], eval_set=[(X.loc[md, sutun], X.loc[md, "hedef"])],
              eval_metric="l1", callbacks=[lgb.early_stopping(200, verbose=False)])
    sure = time.time() - t0
    tahmin = np.full(kw.shape, np.nan)
    tahmin[X.loc[mt, "gun"].values, X.loc[mt, "saat"].values] = model.predict(X.loc[mt, sutun])
    tahmin_d = np.full(kw.shape, np.nan)
    tahmin_d[X.loc[md, "gun"].values, X.loc[md, "saat"].values] = model.predict(X.loc[md, sutun])
    onem = sorted(zip(sutun, model.booster_.feature_importance("gain")), key=lambda k: -k[1])
    sonuc = {"test": skor(tahmin[t], kw[t], olc[t]), "dogrulama": skor(tahmin_d[d], kw[d], olc[d]),
             "agac": int(model.best_iteration_), "egitim_sn": round(sure, 1),
             "onem": {k: round(float(v) / sum(x for _, x in onem), 4) for k, v in onem}}
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/lgbm.json").write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    np.save("sonuclar/tahmin_lgbm.npy", tahmin[t])
    print(json.dumps(sonuc), flush=True)
