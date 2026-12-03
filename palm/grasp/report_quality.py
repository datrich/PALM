"""Bao cao muc 2 (docs/05 muc 15.9) tu ket qua eval_quality (quality.jsonl): cung tu the da chon, cham lai theo cac metric
da cong bo, test fold 0-2, CI 95 % bootstrap theo VAT, hieu ghep cap M + tay C1 - cach khac tren cung doan.
  - thanh cong(mu) = co tu the va kha thi TWS >= 0.999 (nhu bo cham chinh), mu in {0.2, ..., 1.2} (GraspNet-1Billion);
  - khep luc (eps > 0), eps Ferrari-Canny (trung vi tren tu the tim duoc), q_tws = 1 / N*_L1 (Li & Sastry; Borst 2004);
  - kiem dung lai o mu = 0.5: feas / N* / D_h phai trung voi so da luu.
  python -m palm.grasp.report_quality <quality.jsonl> [--json out.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from palm.grasp import gt_source as S
from tws.sim_report import boot

GR = ("2f85", "hande", "2f140")
MUS = (0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2)
OURS = ("mhC1", "mhC0", "dgtC0")
BASES = ("openad", "affnet", "affnetl")
NAME = {"mhC1": "M + tay C1", "mhC0": "M + tay C0", "dgtC0": "D-GT C0 (tham chieu)", "openad": "OpenAD + cau noi",
        "affnet": "3D AffordanceNet + cau noi", "affnetl": "3D AffordanceNet (nhan cua ta) + cau noi"}


def load(path: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    for ln in open(path, encoding="utf8"):
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    err = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    out, chk = [], dict(n_err=len(err), checked=0, bad=0, bad_found=0)
    for r in rows:
        for m in OURS + BASES:
            for g in GR:
                k = f"{m}_{g}"
                if f"{k}_found" not in r:
                    continue
                found = r[f"{k}_found"]
                ref = r.get(f"{k}_ref")
                if ref is not None and ref[0] == ref[0]:              # so da luu (kiem dung lai)
                    if found is None or (found == found and int(found) != int(ref[0])):
                        chk["bad_found"] += 1
                    elif found == 1 and ref[0] == 1:
                        chk["checked"] += 1
                        fe, ns = r.get(f"{k}_feas@0.5"), r.get(f"{k}_nstar@0.5")
                        ok = abs(fe - ref[1]) < 1e-9 and ((not np.isfinite(ref[2]) and not np.isfinite(ns))
                                                          or abs(ns - ref[2]) < 1e-6)
                        chk["bad"] += int(not ok)
                if found is None or found != found:
                    continue
                d = dict(fold=r["fold"], file=r["file"], method=m, gripper=g, found=float(found))
                for mu in MUS:
                    for x in ("feas", "nstar", "q_tws", "eps"):
                        d[f"{x}@{mu}"] = r.get(f"{k}_{x}@{mu}", np.nan) if found == 1 else np.nan
                rows_d = d
                out.append(rows_d)
    v = pd.DataFrame(out)
    for mu in MUS:
        v[f"succ@{mu}"] = ((v.found == 1) & (v[f"feas@{mu}"].fillna(0) >= 0.999)).astype(float)
        v[f"fc@{mu}"] = ((v.found == 1) & (v[f"eps@{mu}"].fillna(0) > 0)).astype(float)
    return v, chk


def paired(v, a, b, g, col, grp):
    A = v[(v.method == a) & (v.gripper == g)].set_index(["fold", "file"])[col]
    Bv = v[(v.method == b) & (v.gripper == g)].set_index(["fold", "file"])[col]
    com = A.dropna().index.intersection(Bv.dropna().index)
    if len(com) < 2:
        return None
    d = (A.loc[com] - Bv.loc[com]).to_numpy(float)
    lo, hi = boot(d, grp.reindex([f for _, f in com]).fillna("?").to_numpy())
    return dict(d=float(d.mean()), lo=float(lo), hi=float(hi), sig=bool(lo > 0 or hi < 0), n=int(len(com)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    v, chk = load(a.path)
    grp = S.episodes().set_index("file")["group"]
    print(f"kiem dung lai o mu 0.5: {chk['checked']} tu the so voi so da luu, lech {chk['bad']}; lech 'co tu the' "
          f"{chk['bad_found']}; loi {chk['n_err']}")
    print(f"{v.file.nunique()} doan; so dong theo cach: {v.groupby('method').size().to_dict()}")
    rep = dict(check=chk, succ={}, quality={})
    for g in GR:
        print(f"\n== {g}: thanh cong(mu) = co tu the va kha thi TWS (hieu M + tay C1 - cach, CI theo vat)")
        print("  " + f"{'cach':42s}" + "".join(f"{'mu ' + str(mu):>14s}" for mu in MUS))
        for m in OURS + BASES:
            x = v[(v.method == m) & (v.gripper == g)]
            if not len(x):
                continue
            line = f"  {NAME[m]:42s}" + "".join(f"{x[f'succ@{mu}'].mean():14.3f}" for mu in MUS)
            rep["succ"].setdefault(g, {})[m] = {str(mu): float(x[f"succ@{mu}"].mean()) for mu in MUS}
            print(line + f"   (n {len(x)})")
            if m != "mhC1":
                ds = [paired(v, "mhC1", m, g, f"succ@{mu}", grp) for mu in MUS]
                rep["succ"][g][m + "_diff"] = {str(mu): d for mu, d in zip(MUS, ds)}
                print("  " + f"{'   C1 - cach':42s}" + "".join(
                    f"{d['d']:+13.3f}{'*' if d['sig'] else ' '}" if d else f"{'':14s}" for d in ds))
        print(f"  -- mu 0.5: khep luc (eps > 0, tren moi doan) | eps trung vi | q_tws trung vi | N* trung vi (tren tu the tim duoc)")
        for m in OURS + BASES:
            x = v[(v.method == m) & (v.gripper == g)]
            if not len(x):
                continue
            f = x[x.found == 1]
            q = dict(found=float(x.found.mean()), fc=float(x["fc@0.5"].mean()), eps=float(f["eps@0.5"].median()),
                     q_tws=float(f["q_tws@0.5"].median()), nstar=float(f["nstar@0.5"].replace(np.inf, np.nan).median()))
            line = (f"  {NAME[m]:42s} co tu the {q['found']:.3f}  khep luc {q['fc']:.3f}  eps {q['eps']:.4f}  "
                    f"q_tws {q['q_tws']:.3f}  N* {q['nstar']:.2f}")
            if m != "mhC1":
                for col, lab in (("fc@0.5", "khep luc"), ("eps@0.5", "eps"), ("q_tws@0.5", "q_tws")):
                    d = paired(v, "mhC1", m, g, col, grp)
                    q[col + "_diff"] = d
                    if d:
                        line += f" | C1-cach {lab} {d['d']:+.3f}{'*' if d['sig'] else ''}"
            rep["quality"].setdefault(g, {})[m] = q
            print(line)
    if a.json:
        with open(a.json, "w", encoding="utf8") as fo:
            json.dump(rep, fo, indent=1)


if __name__ == "__main__":
    main()
