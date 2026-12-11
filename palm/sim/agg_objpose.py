"""Tong hop ket qua pose vat (palm.sim.eval_objpose) theo muc tieu G1 / G2 (docs/02_kiem_chung_sim_6dof.md).

Gop moi khung "trong rig" cua moi doan (khung mat dau = hong). G1: tren mot lan chay. G2: so cap B voi A tren CUNG cac khung
(khung trong rig cua luot A, khong tay) -> hieu trung vi theo doan (B - A), CI 95 % bootstrap (theo doan, 10000 lan).
Dung: python -m palm.sim.agg_objpose --data ~/palm_ws/data --runs A_gt_d435_coupled [--pair A_x:B_x]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

G1 = dict(et_med=3.0, eR_med=2.0, adds_med=4.0, et_p95=8.0, eR_p95=5.0, fail=0.02)
G2 = dict(d_et=1.0, d_eR=0.5, fail=0.03)


def load(run: Path):
    out = {}
    for p in sorted(run.glob("*.npz")):
        z = np.load(p)
        d = {k: z[k] for k in ("eR", "et", "adds", "dR_rel", "dt_rel", "inrig", "used", "t_track", "mpx")}
        d["infull"] = z["infull"] if "infull" in z else z["inrig"]
        d["speed"] = z["speed"] if "speed" in z else np.zeros(len(z["inrig"]))
        if "eR_sym2" in z:                                   # cham lai doi xung day du (palm.sim.rescore_objpose)
            d["eR"], d["et"] = z["eR_sym2"], z["et_sym2"]
        d["eR_raw"] = z["eR_raw"] if "eR_raw" in z else z["eR"]
        out[p.stem] = d
    return out


def pooled(res: dict, frames: dict | None = None, key: str = "inrig"):
    eR, et, ad, fail, ms, dsets = [], [], [], [], [], {}
    for c, r in res.items():
        ev = frames[c] if frames is not None else r[key]
        if not ev.any():
            continue
        ok = ev & np.isfinite(r["et"])
        bad = ev & (~np.isfinite(r["et"]) | (np.nan_to_num(r["et"], nan=1e9) > 20) | (np.nan_to_num(r["eR"], nan=1e9) > 15))
        eR.append(r["eR"][ok]); et.append(r["et"][ok]); ad.append(r["adds"][ok]); fail.append(bad[ev])
        ms.append(r["t_track"])
    eR, et, ad, fail = map(np.concatenate, (eR, et, ad, fail))
    ms = np.concatenate(ms) * 1000 if ms else np.array([np.nan])
    s = dict(n_clips=len(res), n_frames=int(len(fail)), eR_med=np.median(eR), et_med=np.median(et), adds_med=np.median(ad),
             eR_p95=np.percentile(eR, 95), et_p95=np.percentile(et, 95), fail=fail.mean(), ms_track_med=np.median(ms))
    return {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in s.items()}


def check_g1(s):
    return {k: (s[k] <= v) for k, v in G1.items()}


def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pair(A: dict, B: dict):
    common = sorted(set(A) & set(B))
    frames = {c: A[c]["infull"] for c in common}
    dt, dr = [], []
    for c in common:
        ev = frames[c]
        a_et, b_et = A[c]["et"][ev], B[c]["et"][ev]
        a_eR, b_eR = A[c]["eR"][ev], B[c]["eR"][ev]
        if not ev.any():
            continue
        big = 1e3                                                   # khung mat dau -> sai so lon (bao thu)
        dt.append(np.median(np.nan_to_num(b_et, nan=big)) - np.median(np.nan_to_num(a_et, nan=big)))
        dr.append(np.median(np.nan_to_num(b_eR, nan=180)) - np.median(np.nan_to_num(a_eR, nan=180)))
    sB = pooled({c: B[c] for c in common}, frames)
    sA = pooled({c: A[c] for c in common}, frames)
    ct, cr = boot_ci(dt), boot_ci(dr)
    return dict(n_clips=len(dt), A=sA, B=sB, d_et=ct, d_eR=cr,
                pass_=dict(d_et=ct[2] <= G2["d_et"], d_eR=cr[2] <= G2["d_eR"], fail=sB["fail"] <= G2["fail"],
                           g1_on_B=all(check_g1(sB).values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", default="")
    ap.add_argument("--pair", default="", help="A_run:B_run")
    a = ap.parse_args()
    base = Path(a.data).expanduser() / "eval_obj"
    rep = {}
    for r in [x for x in a.runs.split(",") if x]:
        res = load(base / r)
        s = pooled(res, key="infull")                         # chinh: >= 2 camera thay TRON vat
        s_loose = pooled(res, key="inrig")                    # rong: >= 2 camera thay vat (ke ca bi cat)
        slow = {c: dict(v, infull=v["infull"] & (v["speed"] <= 1.0)) for c, v in res.items()}
        s_slow = pooled(slow, key="infull")                   # chinh + toc do vat <= 1 m/s
        by = {}
        for ds in ("hot3d", "arctic"):
            sub = {c: v for c, v in res.items() if c.startswith(ds)}
            if sub:
                by[ds] = pooled(sub, key="infull")
        rep[r] = dict(all=s, g1=check_g1(s), loose=s_loose, g1_loose=check_g1(s_loose), slow=s_slow,
                      g1_slow=check_g1(s_slow), by_dataset=by)
    if a.pair:
        ra, rb = a.pair.split(":")
        rep["pair"] = pair(load(base / ra), load(base / rb))
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
