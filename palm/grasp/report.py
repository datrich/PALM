"""Tong hop ket qua giai doan 3 (docs/05 muc 7): giai tich (rows.jsonl cua eval_analytic) va Isaac (trials.csv cua
sim_replay), hieu ghep cap so voi mot cach tham chieu, CI 95 % bootstrap (giai tich: theo VAT; Isaac: theo CANH, nhu
tws.replay_report). Task = Hold va D_h <= 20 mm (giong Bang 6).
  python -m palm.grasp.report analytic <rows.jsonl> [--ref gt]
  python -m palm.grasp.report isaac <trials.csv> [<trials.csv> ...] --ref gtw2 [--methods a,b,c]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from palm.grasp import gt_source as S
from tws.sim_report import boot

GR = ("2f85", "hande", "2f140")


def diff(a: pd.Series, b: pd.Series, groups: pd.Series) -> str:
    com = a.index.intersection(b.index)
    if len(com) < 2:
        return ""
    d = (b.loc[com] - a.loc[com]).to_numpy(float)
    lo, hi = boot(d, groups.loc[com].to_numpy())
    return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}"


def analytic(paths, ref: str, only_valid: bool):
    paths = [paths] if isinstance(paths, str) else paths
    d = pd.concat([pd.DataFrame([json.loads(ln) for ln in open(p, encoding="utf8") if ln.strip()]) for p in paths],
                  ignore_index=True)
    if "error" in d:
        print("loi:", int(d["error"].notna().sum()))
        d = d[d["error"].isna()]
    ep = S.episodes().set_index("file")
    d = d.set_index("file")
    grp = ep.loc[d.index, "group"]
    if only_valid:
        d = d[d.gt_valid == 1]
        grp = grp.loc[d.index]
    meths = sorted({c.split("_")[0] for c in d.columns if c.endswith("_found")})
    print(f"{len(d)} item, {grp.nunique()} vat; tam quan trong gan vung GT (<= 10 mm): {d.ctr_near_gt.mean():.2f}, "
          f"tam dau -> GT trung vi {d.ctr1_gt_mm.median():.1f} mm")
    for g in GR:
        print(f"\n== {g}")
        for m in meths:
            f = d[f"{m}_{g}_found"].astype(float)
            s = ((f == 1) & (d[f"{m}_{g}_feas"].astype(float) >= 0.999)).astype(float)
            ns = d.loc[s == 1, f"{m}_{g}_nstar"].astype(float)
            dh = d.loc[f == 1, f"{m}_{g}_dh"].astype(float)
            line = (f"  {m:8s} found {f.mean():.3f}  thanh cong {s.mean():.3f}  N* trung vi {ns.median():5.2f}  "
                    f"D_h trung vi {dh.median():5.1f} mm")
            if m != ref:
                fr = d[f"{ref}_{g}_found"].astype(float)
                sr = ((fr == 1) & (d[f"{ref}_{g}_feas"].astype(float) >= 0.999)).astype(float)
                line += f" | thanh cong - {ref}: {diff(sr, s, grp)}"
            print(line)


def isaac(paths: list, ref: str, methods: str | None):
    v = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if "sim_loi" in v:
        v = v[v.sim_loi != 1]
    v["success"] = v["success"].fillna(0).astype(int)
    v["task"] = ((v.success == 1) & (v.an_dh.fillna(np.inf) <= 20.0)).astype(int)
    v = v.drop_duplicates(["file", "gripper", "method"], keep="last")
    ms = methods.split(",") if methods else sorted(v.method.unique())
    key = ["file", "gripper"]
    print(f"{v.file.nunique()} canh, {len(v)} lan thu")
    a = v[v.method == ref].set_index(key)
    for m in ms:
        x = v[v.method == m].set_index(key)
        if not len(x):
            continue
        grp = pd.Series([k[0] for k in x.index], index=x.index)
        dh = x.loc[x.success == 1, "an_dh"].median()
        line = f"  {m:14s} Hold {x.success.mean():.3f}  Task {x.task.mean():.3f}  D_h {dh:5.1f} mm  (n {len(x)})"
        if m != ref and len(a):
            line += f" | Hold - {ref}: {diff(a.success, x.success, grp)} | Task - {ref}: {diff(a.task, x.task, grp)}"
        print(line)
    for g in GR:
        xs = v[v.gripper == g]
        print(f"  {g}: " + ", ".join(f"{m} {xs[xs.method == m].success.mean():.2f}/{xs[xs.method == m].task.mean():.2f}"
                                     for m in ms if (xs.method == m).any()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["analytic", "isaac"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--methods", default=None)
    ap.add_argument("--valid", action="store_true", help="giai tich: chi item co vung GT ca ngon cai va ngon khac")
    a = ap.parse_args()
    if a.kind == "analytic":
        analytic(a.paths, a.ref or "gt", a.valid)
    else:
        isaac(a.paths, a.ref or "gtw2", a.methods)


if __name__ == "__main__":
    main()
