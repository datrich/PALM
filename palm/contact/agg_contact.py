"""Tong hop giai doan 2 (palm.contact.run_contact): theo to hop x nhom doan x nhom vung tay.
M1 phat hien cham theo vung tay (p >= 0.5): precision / recall / F1. M2 sai so tam (mm, he vat) tren cap bat dung: trung vi,
p90, ti le <= 10 mm. M3 tren diem mau luoi GT: soft-IoU (trung binh khung co cham GT), AUROC cua heat du doan voi nhan
"heat GT >= 0.5" va ECE 10 o (chi tren vung quan tam: heat GT hoac du doan > 0.01). Do phu: ti le vung cham GT co diem
point cloud do (cung phia, <= 5 mm).
Dung: python -m palm.contact.agg_contact --data <palm_sim> --name dev_v1 [--out <json>]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from palm.contact.run_contact import NBIN, combo_names, main_key, read_partial

THIN = {"bowl", "mug_white", "mug_patterned", "vase", "plate_bamboo", "coffee_pot"}
CH = {"ngon": slice(0, 5), "long": slice(5, 6), "tat_ca": slice(0, 6)}


def auroc(pos, neg):
    if pos.sum() == 0 or neg.sum() == 0:
        return None
    tp = np.r_[0, np.cumsum(pos[::-1])] / pos.sum()
    fp = np.r_[0, np.cumsum(neg[::-1])] / neg.sum()
    return float(np.sum((fp[1:] - fp[:-1]) * (tp[1:] + tp[:-1]) / 2))


def ece(pos, neg, nb=10):
    tot = pos + neg
    if tot.sum() == 0:
        return None
    ctr = (np.arange(NBIN) + 0.5) / NBIN
    e = 0.0
    for b in range(nb):
        s = slice(b * NBIN // nb, (b + 1) * NBIN // nb)
        nb_ = tot[s].sum()
        if nb_ == 0:
            continue
        conf = (ctr[s] * tot[s]).sum() / nb_
        e += nb_ / tot.sum() * abs(pos[s].sum() / nb_ - conf)
    return float(e)


def ece_conf(conf, pos, neg, nb=10):
    """ECE voi do tin cay rieng cho moi o min (conf, pos, neg cung do dai): gom theo floor(conf * nb)."""
    tot = pos + neg
    if tot.sum() == 0:
        return None
    b = np.minimum((np.asarray(conf) * nb).astype(int), nb - 1)
    e = 0.0
    for k in range(nb):
        m = b == k
        n_ = tot[m].sum()
        if n_:
            e += n_ / tot.sum() * abs(pos[m].sum() / n_ - (conf[m] * tot[m]).sum() / n_)
    return float(e)


def platt_fit(pos, neg, it: int = 50):
    """Hieu chinh Platt tren histogram heat (NBIN o): H' = sigmoid(a logit(H) + b), cuc tieu NLL (Newton). -> (a, b)."""
    x = np.log(np.clip((np.arange(NBIN) + 0.5) / NBIN, 1e-3, 1 - 1e-3))
    x = x - np.log(np.clip(1 - (np.arange(NBIN) + 0.5) / NBIN, 1e-3, 1))
    w = np.array([1.0, 0.0])
    X = np.c_[x, np.ones(NBIN)]
    lam = 1e-3 * float((pos + neg).sum())                     # dieu chuan nhe ve (a, b) = (1, 0): khong phan ky khi tach roi

    def nll(w_):
        z = X @ w_
        return float((pos * np.logaddexp(0, -z) + neg * np.logaddexp(0, z)).sum() + 0.5 * lam * ((w_ - [1, 0]) ** 2).sum())
    for _ in range(it):
        q = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (pos * (q - 1) + neg * q) + lam * (w - [1, 0])
        Hm = (X * ((pos + neg) * q * (1 - q))[:, None]).T @ X + lam * np.eye(2)
        step = np.linalg.solve(Hm, g)
        f0, s = nll(w), 1.0
        while nll(w - s * step) > f0 and s > 1e-6:          # tim buoc lui
            s *= 0.5
        w = w - s * step
        if np.abs(s * step).max() < 1e-8:
            break
    return float(w[0]), float(w[1])


def platt_apply(ab):
    x = np.log(np.clip((np.arange(NBIN) + 0.5) / NBIN, 1e-3, 1 - 1e-3)) - np.log(np.clip(1 - (np.arange(NBIN) + 0.5) / NBIN, 1e-3, 1))
    return 1 / (1 + np.exp(-(ab[0] * x + ab[1])))


def calib_report(rows, combo):
    """ECE truoc / sau Platt: tham so khop tren toan dev (de dung cho test) + ECE kiem dinh cheo 2 phan theo doan."""
    rs = sorted(rows, key=lambda r: r["meta"]["clip"])
    H = [(r["z"][f"{combo}_hpos"].astype(float), r["z"][f"{combo}_hneg"].astype(float)) for r in rs]
    P_all, N_all = sum(h[0] for h in H), sum(h[1] for h in H)
    ab = platt_fit(P_all, N_all)
    conf, pos, neg = [], [], []
    for f in (0, 1):
        tr = [h for i, h in enumerate(H) if i % 2 != f]
        te = [h for i, h in enumerate(H) if i % 2 == f]
        abf = platt_fit(sum(h[0] for h in tr), sum(h[1] for h in tr))
        cf = platt_apply(abf)
        conf.append(cf); pos.append(sum(h[0] for h in te)); neg.append(sum(h[1] for h in te))
    ctr = (np.arange(NBIN) + 0.5) / NBIN
    return dict(platt_a=round(ab[0], 4), platt_b=round(ab[1], 4), ece_raw=round(ece_conf(ctr, P_all, N_all), 3),
                ece_platt_cv=round(ece_conf(np.concatenate(conf), np.concatenate(pos), np.concatenate(neg)), 3),
                ece_platt_in=round(ece_conf(platt_apply(ab), P_all, N_all), 3))


def collect(D: Path, name: str):
    out = D / "contact" / name
    cfg, meta = read_partial(out)
    rows = []
    for clip, r in meta.items():
        z = np.load(out / f"{clip}.npz")
        rows.append(dict(meta=r, z={k: z[k] for k in z.files if not k.startswith(("heat_", "hand_", "gt_P", "gt_N", "cl_"))}))
    return cfg, rows


def summarize(rows, combo, ch):
    tp = fp = fn = 0
    err, siou, cov = [], [], []
    hpos, hneg = np.zeros(NBIN), np.zeros(NBIN)
    for r in rows:
        z = r["z"]
        hev = z["hev"][..., None] & np.ones(6, bool)
        hev = hev[..., ch]
        gp = (z["gt_p"][..., ch] >= 0.5) & hev
        pp = (z[f"{combo}_p"][..., ch] >= 0.5) & hev
        tp += int((gp & pp).sum()); fp += int((pp & ~gp).sum()); fn += int((gp & ~pp).sum())
        e = np.linalg.norm(z[f"{combo}_c"][..., ch, :] - z["gt_c"][..., ch, :], axis=-1)[gp & pp] * 1000
        err.append(e)
        gci = z["gt_ci"][..., ch][gp]
        cov.append(z["map_g2c"][gci] >= 0)
        if ch == CH["tat_ca"]:
            s = z[f"{combo}_siou"]; siou.append(s[np.isfinite(s)])
            hpos += z[f"{combo}_hpos"]; hneg += z[f"{combo}_hneg"]
    err = np.concatenate(err) if err else np.zeros(0)
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    o = dict(n_gt=tp + fn, precision=round(P * 100, 1), recall=round(R * 100, 1), f1=round(2 * P * R / max(P + R, 1e-9) * 100, 1),
             err_med=round(float(np.median(err)), 2) if len(err) else None,
             err_p90=round(float(np.percentile(err, 90)), 2) if len(err) else None,
             err_le10=round(float((err <= 10).mean()) * 100, 1) if len(err) else None)
    if ch == CH["tat_ca"]:
        s = np.concatenate(siou) if siou else np.zeros(0)
        o.update(soft_iou=round(float(s.mean()), 3) if len(s) else None, auroc=None if auroc(hpos, hneg) is None else round(auroc(hpos, hneg), 3),
                 ece=None if ece(hpos, hneg) is None else round(ece(hpos, hneg), 3))
        c = np.concatenate(cov) if cov else np.zeros(0)
        o["cloud_phu"] = round(float(c.mean()) * 100, 1) if len(c) else None
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    D = Path(a.data).resolve()
    cfg, rows = collect(D, a.name)
    names = combo_names(cfg)
    mk = main_key(names)
    groups = {"tat_ca": rows, "nhan_dung": [r for r in rows if r["meta"]["ok_id"]],
              "thanh_mong": [r for r in rows if r["meta"]["obj"] in THIN and r["meta"]["ok_id"]]}
    for sp in sorted({r["meta"]["split"] for r in rows}):
        groups[sp] = [r for r in rows if r["meta"]["split"] == sp]
    res = {"n_doan": len(rows)}
    for g, rs in groups.items():
        if not rs:
            continue
        res[g] = {}
        for combo in names:
            if combo == "gt":
                continue
            res[g][combo] = {c: summarize(rs, combo, s) for c, s in CH.items()}
            x = res[g][combo]["tat_ca"]
            print(f"{g:11s} {combo:11s} | F1 {x['f1']:5.1f} (P {x['precision']:5.1f} R {x['recall']:5.1f}, n {x['n_gt']}) |"
                  f" tam {x['err_med']} / p90 {x['err_p90']} mm, <=10 mm {x['err_le10']} % | soft-IoU {x['soft_iou']} AUROC {x['auroc']}"
                  f" ECE {x['ece']} | ngon F1 {res[g][combo]['ngon']['f1']} long F1 {res[g][combo]['long']['f1']}", flush=True)
    for g in ("nhan_dung", "thanh_mong"):
        if g in groups and groups[g]:
            res.setdefault("hieu_chinh", {})[g] = {k: calib_report(groups[g], k) for k in names if k.startswith("pipe")}
            for k, v in res["hieu_chinh"][g].items():
                print(f"hieu chinh heat {g:10s} {k:10s}: {v}", flush=True)
    per = []
    for r in rows:
        x = summarize([r], mk, CH["tat_ca"])
        per.append(dict(clip=r["meta"]["clip"], obj=r["meta"]["obj"], split=r["meta"]["split"], ok_id=r["meta"]["ok_id"], **x))
    res["per_clip_main"] = per
    res["main"] = mk
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
