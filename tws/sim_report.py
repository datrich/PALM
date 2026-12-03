"""Bao cao thu vat ly Isaac Sim (tws.sim_isaac --mode run -> trials.csv).

1. Thanh cong mo phong theo cach x gripper x muc luc (khong co tu the = hong, nhu bo cham phan tich) + ly do hong.
2. Mo phong co dong y voi bo cham phan tich khong: phan tich "dat" = found & feas = 1 (luc khong gioi han) -> so voi
   mo phong luc manh (20 mg); voi luc vua (5 mg) them dieu kien N* <= 5. Bang 2x2, ti le dong y, P(mo phong dat | phan
   tich dat / khong dat).
3. So cap ours (pred) - cach khac tren CUNG mau (thanh cong mo phong), CI bootstrap 95% lay lai theo mau.
Dung: python -m tws.sim_report <trials.csv> [--out bao_cao.txt]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

ORDER = ("pred", "gt", "geo", "itup", "direct", "cgen", "gcn")
NAME = dict(pred="ours", gt="GT-vung", geo="hinh hoc", itup="iTuP", direct="map thang", cgen="ContactGen", gcn="GCNGrasp")
GRIPPERS = ("2f85", "hande", "2f140")
FORCE_MG = dict(manh=20.0, vua=5.0)


def boot(d: np.ndarray, groups: np.ndarray, n: int = 4000, seed: int = 0):
    _, gi = np.unique(groups, return_inverse=True)
    s, c = np.bincount(gi, weights=d), np.bincount(gi).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(s), (n, len(s)))
    m = s[pick].sum(1) / c[pick].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    v = pd.read_csv(a.csv)
    v["success"] = v["success"].fillna(0).astype(int)
    v["an_ok"] = ((v.an_found == 1) & (v.an_feas >= 1)).astype(int)
    v["an_ok_force"] = v.an_ok & (v.an_nstar.fillna(np.inf) <= v.force.map(FORCE_MG))
    lines = []
    P = lines.append
    P(f"{v.file.nunique()} mau, {len(v)} dong; gripper {sorted(v.gripper.unique())}")
    meths = [m for m in ORDER if m in set(v.method)]
    for force in ("manh", "vua"):
        P(f"\n===== luc {force} ({FORCE_MG[force]:.0f} mg moi ma, m 0.5 kg)")
        for g in GRIPPERS:
            d = v[(v.gripper == g) & (v.force == force)]
            if not len(d):
                continue
            P(f"\n-- {g}: thanh cong mo phong (/ phan tich) tren {d.file.nunique()} mau")
            base = d[d.method == "pred"].set_index("file")
            for m in meths:
                dm = d[d.method == m].set_index("file")
                if not len(dm):
                    continue
                sim, an = dm.success.mean(), dm.an_ok_force.mean()
                fails = dm.loc[dm.success == 0, "fail"].fillna("").replace("", "tws_khong_du").value_counts()
                txt = f"  {NAME[m]:17s} n={len(dm):2d}  mo phong {sim:.2f}  phan tich {an:.2f}"
                if m != "pred":
                    com = base.index.intersection(dm.index)
                    diff = (base.loc[com, "success"] - dm.loc[com, "success"]).to_numpy(float)
                    if len(diff) > 1:
                        lo, hi = boot(diff, np.asarray(com))
                        txt += f"   ours-cach {diff.mean():+.2f} [{lo:+.2f},{hi:+.2f}]"
                txt += "   hong: " + ", ".join(f"{k} {n}" for k, n in fails.items())
                P(txt)
    P("\n===== Dong y mo phong vs phan tich (moi cach gop, chi lan thu co tu the)")
    for force in ("manh", "vua"):
        for g in GRIPPERS:
            d = v[(v.gripper == g) & (v.force == force) & (v.an_found == 1)]
            if not len(d):
                continue
            t = pd.crosstab(d.an_ok_force, d.success)
            agree = (d.an_ok_force == d.success).mean()
            p1 = d.loc[d.an_ok_force == 1, "success"].mean()
            p0 = d.loc[d.an_ok_force == 0, "success"].mean()
            P(f"  {force:4s} {g:5s}: n {len(d):3d}  dong y {agree:.2f}   P(mp dat | pt dat) {p1:.2f}   "
              f"P(mp dat | pt hong) {p0:.2f}   bang [pt x mp] {t.to_numpy().tolist()}")
    P("\n===== Ly do hong (moi cach, lan thu co tu the)")
    d = v[v.an_found == 1]
    P(d.loc[d.success == 0, "fail"].fillna("").replace("", "tws_khong_du").value_counts().to_string())
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf8").write(txt + "\n")


if __name__ == "__main__":
    main()
