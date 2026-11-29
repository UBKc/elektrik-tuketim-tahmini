import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from veri import bolum, gun_matrisi, saatlik, skor

GECMIS = 168


class Tahminci(nn.Module):
    def __init__(self, gizli=64):
        super().__init__()
        self.lstm = nn.LSTM(5, gizli, num_layers=2, batch_first=True, dropout=0.1)
        self.cikis = nn.Linear(gizli, 24)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.cikis(o[:, -1])


def girdi(seri, zaman, bitis):
    # bitis: tahmin baslangic saati; son 168 saati ve saat/gun icin sin-cos kullaniyorum
    idx = np.arange(bitis - GECMIS, bitis)
    return np.c_[seri[idx], zaman[idx]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ek", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    df = saatlik()
    gunler, kw, olc = gun_matrisi(df)
    e, d, t = bolum(gunler)
    seri = df["kw"].values
    ort, std = seri[:e.sum() * 24].mean(), seri[:e.sum() * 24].std()
    seri_n = (seri - ort) / std
    s, g = df.index.hour.values, df.index.dayofweek.values
    zaman = np.c_[np.sin(2 * np.pi * s / 24), np.cos(2 * np.pi * s / 24), np.sin(2 * np.pi * g / 7), np.cos(2 * np.pi * g / 7)]

    # egitimde her saati baslangic olarak aliyorum, degerlendirmede sadece gece yarisini
    son_egitim = e.sum() * 24
    bas = np.arange(GECMIS, son_egitim - 24)
    Xe = np.stack([girdi(seri_n, zaman, b) for b in bas]).astype(np.float32)
    Ye = np.stack([seri_n[b:b + 24] for b in bas]).astype(np.float32)
    gun_idx = lambda m: np.where(m)[0]
    Xd = np.stack([girdi(seri_n, zaman, k * 24) for k in gun_idx(d)]).astype(np.float32)
    Xt = np.stack([girdi(seri_n, zaman, k * 24) for k in gun_idx(t)]).astype(np.float32)

    cihaz = "cuda"
    model = Tahminci().to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epoch)
    Xe_t, Ye_t = torch.from_numpy(Xe).to(cihaz), torch.from_numpy(Ye).to(cihaz)

    def tahmin(X):
        model.eval()
        with torch.no_grad():
            return model(torch.from_numpy(X).to(cihaz)).cpu().numpy() * std + ort

    en_iyi, gecmis = None, []
    t0 = time.time()
    for ep in range(a.epoch):
        model.train()
        sira = torch.randperm(len(Xe_t), device=cihaz)
        for i in range(0, len(sira), 256):
            b = sira[i:i + 256]
            kayip = nn.functional.l1_loss(model(Xe_t[b]), Ye_t[b])
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        plan.step()
        sd = skor(tahmin(Xd), kw[d], olc[d])
        gecmis.append({"epoch": ep + 1, **sd})
        print(gecmis[-1], round(time.time() - t0), "sn", flush=True)
        if en_iyi is None or sd["mae"] < en_iyi[0]:
            en_iyi = (sd["mae"], ep + 1, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(en_iyi[2])
    pt = tahmin(Xt)
    sonuc = {"test": skor(pt, kw[t], olc[t]), "dogrulama_mae": en_iyi[0], "en_iyi_epoch": en_iyi[1],
             "egitim_dk": round((time.time() - t0) / 60, 1), "seed": a.seed, "gecmis": gecmis,
             "parametre": sum(p.numel() for p in model.parameters())}
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/lstm%s.json" % a.ek).write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    np.save("sonuclar/tahmin_lstm%s.npy" % a.ek, pt)
    print(json.dumps({k: v for k, v in sonuc.items() if k != "gecmis"}), flush=True)
