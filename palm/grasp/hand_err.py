"""E1 (docs/05 muc 15): thong ke loi cua giai doan 2 (diem cham theo vung tay) va giai doan 1 (ban tay) tren clip DEV,
de mo phong loi khi huan luyen M + tay. So pipe_* (du doan, cloud + tay + chuyen dong nhan thuc) voi gt_* (dinh nghia GT
cua giai doan 2) tung (khung danh gia, tay, vung):
  - recall / bao nham theo vung (p >= 0.5);
  - DO BEN theo thoi gian: moi (clip, tay, vung) co GT bat >= 5 khung -> ti le khung bi sot (sot ca doan hay chap chon);
  - lech tam (mm) khi ca hai cung bat, ti le sigma;
  - loi ban tay: trung binh khoang cach dinh MANO du doan - GT (mm) moi khung.
Ghi <out>.json (tham so cho bo tang cuong trong m_data) va in bang.
Dung: python -m palm.grasp.hand_err --set dev_v2 --out <palm_grasp/hand_err_dev_v2.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tws import build as B

PSIM = B.ROOT.parent / "palm_sim"
REG = ("thumb", "index", "middle", "ring", "little", "palm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="pipe")
    a = ap.parse_args()
    files = sorted((PSIM / "contact" / a.set).glob("*.npz"))
    tp = np.zeros(6); fn = np.zeros(6); fp = np.zeros(6); tn = np.zeros(6)
    off = [[] for _ in range(6)]
    sig = [[] for _ in range(6)]
    pers = [[] for _ in range(6)]
    fp_pers = [[] for _ in range(6)]
    herr, n_clip = [], 0
    for f in files:
        z = np.load(f)
        if "gt_p" not in z.files or f"{a.key}_p" not in z.files:
            continue
        n_clip += 1
        hev = z["hev"].astype(bool)
        gp, pp = z["gt_p"], z[f"{a.key}_p"]
        gc, pc = z["gt_c"], z[f"{a.key}_c"]
        gs, ps = z["gt_sig"], z[f"{a.key}_sig"]
        for h in range(2):
            T = np.flatnonzero(hev[:, h])
            if not len(T):
                continue
            g_on, p_on = gp[T, h] >= 0.5, pp[T, h] >= 0.5
            tp += (g_on & p_on).sum(0); fn += (g_on & ~p_on).sum(0)
            fp += (~g_on & p_on).sum(0); tn += (~g_on & ~p_on).sum(0)
            for r in range(6):
                both = g_on[:, r] & p_on[:, r]
                if both.any():
                    off[r] += (np.linalg.norm(gc[T, h, r][both] - pc[T, h, r][both], axis=1) * 1000).tolist()
                    sig[r] += (ps[T, h, r][both] / np.maximum(gs[T, h, r][both], 1e-6)).tolist()
                if g_on[:, r].sum() >= 5:
                    pers[r].append(float((g_on[:, r] & ~p_on[:, r]).sum() / g_on[:, r].sum()))
                if (~g_on[:, r]).sum() >= 5:
                    fp_pers[r].append(float((~g_on[:, r] & p_on[:, r]).sum() / (~g_on[:, r]).sum()))
            if "hand_pr" in z.files:
                e = np.linalg.norm(z["hand_pr"][T, h].astype(np.float32) - z["hand_gt"][T, h].astype(np.float32), axis=-1)
                e = e.mean(1)
                herr += (e[np.isfinite(e)] * 1000).tolist()
                res_miss = getattr(main, "_hmiss", [0, 0])
                res_miss[0] += int((~np.isfinite(e)).sum()); res_miss[1] += len(e)
                main._hmiss = res_miss
    res = dict(set=a.set, key=a.key, n_clip=n_clip, region={})
    print(f"{n_clip} clip ({a.set}, {a.key})")
    print(f"{'vung':7s} {'recall':>6s} {'bao nham':>8s} | lech tam mm: tv  p90 | sigma du/gt | sot ca doan  sot>50%  khong sot")
    for r in range(6):
        rec = tp[r] / max(tp[r] + fn[r], 1)
        fpr = fp[r] / max(fp[r] + tn[r], 1)
        o = np.array(off[r]) if off[r] else np.array([np.nan])
        s = np.array(sig[r]) if sig[r] else np.array([np.nan])
        pr = np.array(pers[r]) if pers[r] else np.array([np.nan])
        res["region"][REG[r]] = dict(recall=float(rec), fpr=float(fpr), off_med_mm=float(np.nanmedian(o)),
                                     off_p90_mm=float(np.nanpercentile(o, 90)), off_all_mm=[float(x) for x in o[:5000]],
                                     sig_ratio_med=float(np.nanmedian(s)), miss_frac=[float(x) for x in pr],
                                     fp_frac=[float(x) for x in fp_pers[r]], n_on=int(tp[r] + fn[r]))
        print(f"{REG[r]:7s} {rec:6.2f} {fpr:8.3f} | {np.nanmedian(o):11.1f} {np.nanpercentile(o, 90):4.1f} | "
              f"{np.nanmedian(s):10.2f} | {np.mean(pr >= 0.99):11.2f} {np.mean(pr > 0.5):8.2f} {np.mean(pr <= 0.01):9.2f}"
              f"  (n doan {len(pers[r])})")
    if herr:
        he = np.array(herr)
        hm = getattr(main, "_hmiss", [0, 1])
        res["hand_vert_err_mm"] = dict(med=float(np.median(he)), p90=float(np.percentile(he, 90)),
                                       missing_frac=hm[0] / max(hm[1], 1))
        print(f"loi ban tay (dinh MANO): trung vi {np.median(he):.1f} mm, p90 {np.percentile(he, 90):.1f} mm; "
              f"khung thieu tay du doan {hm[0] / max(hm[1], 1):.1%}")
    Path(a.out).write_text(json.dumps(res), encoding="utf8")
    print("->", a.out)


if __name__ == "__main__":
    main()
