import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from veri import bolum, gun_matrisi, saatlik, skor

if __name__ == "__main__":
    df = saatlik()
    gunler, kw, olc = gun_matrisi(df)
    _, _, t = bolum(gunler)
    ti = np.where(t)[0]
    gercek, o = kw[t], olc[t]
    yontem = {
        "dun_ayni_saat": kw[ti - 1],
        "gecen_hafta_ayni_saat": kw[ti - 7],
        "son7_gun_ortalama": np.stack([kw[k - 7:k].mean(0) for k in ti]),
        "lightgbm": np.load("sonuclar/tahmin_lgbm.npy"),
        "lstm": np.load("sonuclar/tahmin_lstm.npy"),
    }
    sonuc = {ad: skor(p, gercek, o) for ad, p in yontem.items()}
    for ad, p in yontem.items():
        sonuc[ad]["saat_mae"] = [round(float(np.abs(p[:, h] - gercek[:, h])[o[:, h]].mean()), 3) for h in range(24)]
    eksik = int((~df["olculen"]).sum())
    # bosluk onceki gunden sarkiyorsa doldurma bu gunun olcumunu de kullaniyor, o gunler olmadan da bakiyorum
    sarkan = ~o[:, 0] & ~olc[ti - 1, 23] & o.any(1)
    bilgi = {"yontemler": sonuc, "test_gun": int(t.sum()), "test_olculen_saat": int(o.sum()),
             "test_ortalama_kw": round(float(gercek[o].mean()), 4), "toplam_saat": len(df), "eksik_saat": eksik,
             "sarkan_bosluk": {"gun": int(sarkan.sum()), "olculen_saat": int(o[sarkan].sum()),
                               **{ad: skor(yontem[ad][~sarkan], gercek[~sarkan], o[~sarkan]) for ad in ("lightgbm", "lstm")}},
             "ilk_gun": str(gunler[0].date()), "son_gun": str(gunler[-1].date())}
    Path("sonuclar/karsilastirma.json").write_text(json.dumps(bilgi, indent=2), encoding="utf-8")
    print(json.dumps({k: {"mae": v["mae"], "rmse": v["rmse"]} for k, v in sonuc.items()}), bilgi["test_gun"], eksik)

    fig, ax = plt.subplots(figsize=(7, 4))
    for ad in ("dun_ayni_saat", "son7_gun_ortalama", "lightgbm", "lstm"):
        ax.plot(range(24), sonuc[ad]["saat_mae"], "o-", ms=3, label=ad)
    ax.set_xlabel("saat")
    ax.set_ylabel("ortalama mutlak hata (kW)")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(fontsize=8)
    ax.set_title("test seti, saate göre hata")
    plt.tight_layout()
    plt.savefig("sonuclar/saate_gore_hata.png", dpi=140)
    plt.close()

    # test setinin ilk tam haftasi (pazartesiden baslayarak)
    bas = next(k for k in range(len(ti)) if gunler[ti[k]].dayofweek == 0)
    sec = slice(bas, bas + 7)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(gercek[sec].ravel(), "k", lw=1.5, label="gerçek")
    for ad in ("son7_gun_ortalama", "lightgbm", "lstm"):
        ax.plot(yontem[ad][sec].ravel(), lw=1, label=ad)
    ax.set_xticks(range(0, 168, 24), [str(gunler[ti[k]].date()) for k in range(bas, bas + 7)], fontsize=8)
    ax.set_ylabel("kW (saatlik ortalama)")
    ax.legend(fontsize=8, ncol=4)
    plt.tight_layout()
    plt.savefig("sonuclar/ornek_hafta.png", dpi=140)
    plt.close()
