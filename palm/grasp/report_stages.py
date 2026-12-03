"""Muc 1 cua danh gia bo sung (docs/05 muc 15.9), Isaac, tu trials.csv san co (khong chay mo phong them):
  - tach tang nhu GraspGPT (RA-L 2023: nhan thuc -> thuc thi): co tu the -> dat duoc (khong va cham / xuyen ban / qua
    rong) -> kep duoc -> nhac len -> giu suot quy dao demo (Hold); moi tang la ti le TREN MOI LAN THU (tich luy);
  - dung vung dung rieng (nhu LERF-TOGO, CoRL 2023, bao "dung phan" tach khoi "gap duoc"): co tu the va D_h <= nguong;
  - quet nguong D_h 10 / 20 / 30 mm cho dung vung va Task (= Hold va D_h <= nguong).
Hieu ghep cap (cach tham chieu - cach khac) tren cung (canh, gripper), CI 95 % bootstrap theo canh (tws.sim_report.boot).
  python -m palm.grasp.report_stages <trials.csv> [...] --ref gwsC1w_mh --methods a,b,c [--json out.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from tws.sim_report import boot

THR = (10.0, 20.0, 30.0)


def load(paths: list) -> pd.DataFrame:
    v = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "sim_loi" in v:
        v = v[v.sim_loi != 1]
    v["success"] = v["success"].fillna(0).astype(int)
    v = v.drop_duplicates(["file", "gripper", "method"], keep="last")
    dh = v["an_dh"].astype(float)
    found = v["fail"].fillna("ok") != "khong_co_tu_the"
    v["s_found"] = found.astype(int)
    v["s_placed"] = (v["placed"] == 1).astype(int)
    v["s_grip"] = ((v["placed"] == 1) & (v["fail"].fillna("ok") != "khong_kep")).astype(int)
    v["s_lift"] = (v["lifted"] == 1).astype(int)
    v["s_hold"] = v["success"]
    for t in THR:
        v[f"region{int(t)}"] = (found & (dh <= t)).astype(int)
        v[f"task{int(t)}"] = ((v.success == 1) & (dh <= t)).astype(int)
    return v


COLS = ["s_found", "s_placed", "s_grip", "s_lift", "s_hold"] + [f"region{int(t)}" for t in THR] + \
       [f"task{int(t)}" for t in THR]


def diff(a: pd.Series, b: pd.Series) -> dict:
    com = a.index.intersection(b.index)
    d = (a.loc[com] - b.loc[com]).to_numpy(float)
    lo, hi = boot(d, np.array([k[0] for k in com]))
    return dict(d=float(d.mean()), lo=float(lo), hi=float(hi), n=int(len(com)), sig=bool(lo > 0 or hi < 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    v = load(a.paths)
    key = ["file", "gripper"]
    ms = a.methods.split(",")
    R = v[v.method == a.ref].set_index(key)
    out = dict(n_scene=int(v.file.nunique()), ref=a.ref, rows={})
    print(f"{v.file.nunique()} canh; ti le tren moi lan thu; hieu = {a.ref} - cach (CI theo canh)")
    print(f"  {'cach':14s} {'n':>4s} " + " ".join(f"{c:>9s}" for c in COLS))
    for m in ms:
        x = v[v.method == m].set_index(key)
        if not len(x):
            print(f"  {m:14s} (khong co)")
            continue
        r = dict(n=int(len(x)), rate={c: float(x[c].mean()) for c in COLS}, diff={})
        print(f"  {m:14s} {len(x):4d} " + " ".join(f"{x[c].mean():9.3f}" for c in COLS))
        if m != a.ref:
            r["diff"] = {c: diff(R[c], x[c]) for c in COLS}
            print(f"  {'  ' + a.ref + ' -':14s}      " + " ".join(
                f"{r['diff'][c]['d']:+8.3f}{'*' if r['diff'][c]['sig'] else ' '}" for c in COLS))
        out["rows"][m] = r
    if a.json:
        with open(a.json, "w", encoding="utf8") as fo:
            json.dump(out, fo, indent=1)


if __name__ == "__main__":
    main()
