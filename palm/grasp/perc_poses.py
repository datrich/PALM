"""Tu the kep cho canh tu clip nhan thuc (docs/05 muc 7.4), DUONG NHAN THUC: tam quan trong, point cloud, TWS va co tay
deu tu nhan thuc (perc_source); GT chi dung de (1) dat vao he canh Isaac va (2) do D_h (so voi diem cham GT cua nguoi).

He: the gioi mo phong (clip) -> the gioi bo du lieu: X^-1, X = obj_T_clip[0] PT[fr0]^-1 (hang so, kiem 1e-8);
-> he canh: B (traj); dua ve vat luc t0 cua canh (tu the trong poses = he vat luc t0, nhu tws.replay_wrist).
Co tay = khop 0 cua tay MANO du doan (giai doan 1) luc t_g, nhu co tay GT trong replay_wrist.
Ghi <sim>/poses_wrist_gws_<tag>.json: gwsC0w_<tag>, gwsC1w_<tag>.
Dung (PC): python -m palm.grasp.perc_poses --sim <palm_grasp/sim/perc_test> --perc <imp_perc/test_v2m> --tag p0
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from palm.grasp import select as SL
from palm.grasp.perc_source import all_clips
from palm.grasp.replay_poses import KEYS, clean
from palm.grasp.replay_scenes import contact_set
from tws import build as B
from tws import contact_physics as PH
from tws import gripper_bridge as GB
from tws import sim_export as SE
from tws import wrench as W

PSIM = B.ROOT.parent / "palm_sim"


def xf(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def sel_cloud(zp, mls_r: float = 0.0):
    """Cloud dung de CHON ma kep (he f0). mls_r > 0: lam min MLS ben vung (palm.contact.geom.mls, docs/05 muc 15.5):
    cloud rig co ~20 % diem nho ra > 2 mm va phap tuyen lech ~18 do -> vat 'phinh', Hand-E mat ung vien."""
    P = zp["pts"].astype(np.float64)
    N = zp["nrm"].astype(np.float64)
    if mls_r > 0:
        from palm.contact.geom import mls
        N = N / np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9)
        P, N = mls(P, N, mls_r)
    return P, N


def held_tws(zp, static: bool = False) -> np.ndarray:
    """TWS nhan thuc (he f0). static: khong co khung nang tin cay nao -> gia su nang tinh: [0, 0, G, 0, 0, 0]
    (= tws.wrench.task_wrench voi chuyen dong dung yen; C0 / cau noi khong bo canh chi vi thieu TWS)."""
    w = zp["w_held"].astype(np.float64)
    if not len(w) and static:
        w = np.array([[0.0, 0.0, W.G, 0.0, 0.0, 0.0]])
    return w


def one(name: str, clip: str, sim: Path, perc: Path, ds_, pos: dict, mls_r: float = 0.0, static: bool = False) -> dict:
    zp = np.load(perc / f"{clip}.npz")
    m = json.loads(str(zp["meta"]))
    Cz = np.load(PSIM / "clips" / f"{clip}.npz")
    fr = Cz["frames"]
    zs_meta = json.loads(str(np.load(B.DATA / m["dataset"] / f"{m['seq']}.npz")["meta"]))
    zs = np.load(B.DATA / m["dataset"] / f"{m['seq']}.npz")
    c = next(x for x in all_clips() if x["clip"] == clip)
    base = zs_meta["objects"][int(c["obj_idx"])]["base"]
    PT = zs["part_T"][:, base].astype(np.float64)
    X = Cz["obj_T"][0].astype(np.float64) @ np.linalg.inv(PT[fr[0]])
    tr = np.load(sim / "traj" / f"{name}.npz", allow_pickle=False)
    Bm = tr["B"].astype(np.float64)
    t0 = int(tr["frames"][0])
    Ts = Bm @ np.linalg.inv(X)                                         # the gioi mo phong -> he canh
    f0 = int(zp["f0"])
    s0 = int(fr[f0])
    Dsc = Bm @ PT[s0] @ np.linalg.inv(PT[t0]) @ np.linalg.inv(Bm)      # vat tu t0 toi khung f0 cua clip (he canh)
    Tf = np.linalg.inv(Dsc) @ Ts                                       # he f0 cua nhan thuc -> he vat luc t0 cua canh
    P0, N0 = sel_cloud(zp, mls_r)
    pts = xf(Tf, P0)
    nrm = N0 @ Tf[:3, :3].T
    cen = SL.kept(zp["centers"]).copy()
    cen["mu"] = xf(Tf, cen["mu"].astype(np.float64))
    cen["n"] = cen["n"].astype(np.float64) @ Tf[:3, :3].T
    R = Tf[:3, :3]
    w = held_tws(zp, static)
    tws = np.c_[w[:, :3] @ R.T, w[:, 3:] @ R.T] if len(w) else np.zeros((0, 6))
    if len(tws):
        tws = tws[PH.extreme_samples(tws, PH.MAX_TWS)]
    L = float(zp["L"])
    ig = int(tr["i_g"])
    Dg = tr["obj_T"][ig].astype(np.float64) @ np.linalg.inv(tr["obj_T"][0].astype(np.float64))
    J = np.load(PSIM / "fit_mano/rig2_v1/fit" / f"{clip}__pc.npz")["J"]
    tg = t0 + ig - int(fr[0])                                         # chi so khung clip luc t_g
    h = int(m["hand"])
    pw = None
    if 0 <= tg < len(J) and np.isfinite(J[tg, h, 0]).all():
        pw = xf(np.linalg.inv(Dg), xf(Ts, J[tg, h, 0][None]))[0]
    it, _ = SE.rebuild(ds_, pos[name])                                 # chi de do D_h so voi diem cham GT
    gt = it["pts"].astype(np.float64)[(it["y"] >= PH.THR).any(1)]
    gtree = cKDTree(gt) if len(gt) else None
    P = {}
    for g, gg in GB.GRIPPERS.items():
        r = SL.select(pts, nrm, cen, tws, L, gg, wrist=pw) if len(cen) and len(tws) else {"C0": None, "C1": None}
        for v in ("C0", "C1"):
            s = SL.summarize(r[v], np.zeros((len(pts), 3)), pts)
            if r[v] is not None and gtree is not None:
                s["dh"] = float(gtree.query(np.r_[r[v]["Pp"], r[v]["Pm"]])[0].mean() * 1000)
            P.setdefault(f"gwsC{v[1]}w_TAG", {})[g] = clean({k: s.get(k) for k in KEYS})
    return dict(name=name, poses=P, wrist_ok=pw is not None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--perc", required=True)
    ap.add_argument("--tag", default="p0")
    ap.add_argument("--mls", type=float, default=0.0, help="lam min cloud truoc khi chon (m, vd 0.006); 0 = tat (nhu cu)")
    ap.add_argument("--tws-static", action="store_true", help="TWS rong -> TWS nang tinh (chi trong luc)")
    a = ap.parse_args()
    sim, perc = Path(a.sim), Path(a.perc)
    sel = pd.read_csv(sim / "select.csv").set_index("file")
    names = (sim / "names.txt").read_text(encoding="utf8").split()
    ds_, paths = contact_set(1, "files", names)
    pos = {Path(p).stem: i for i, p in enumerate(paths)}
    pf = sim / f"poses_wrist_gws_{a.tag}.json"
    out = json.loads(pf.read_text(encoding="utf8")) if pf.exists() else {}
    for k, n in enumerate(names):
        if n in out:
            continue
        try:
            r = one(n, sel.loc[n, "clip"], sim, perc, ds_, pos, a.mls, a.tws_static)
        except Exception as e:  # noqa: BLE001
            print(f"  LOI {n}: {e!r}"[:300], flush=True)
            continue
        out[n] = {m.replace("TAG", a.tag): d for m, d in r["poses"].items()}
        tmp = pf.with_suffix(".tmp")
        tmp.write_text(json.dumps(out), encoding="utf8")
        os.replace(tmp, pf)
        fnd = {m: sum(int(d[g]["found"] or 0) for g in GB.GRIPPERS) for m, d in out[n].items()}
        print(f"  {k + 1}/{len(names)} {n}: {fnd}{'' if r['wrist_ok'] else ' (khong co co tay)'}", flush=True)
    print("XONG", len(out), "/", len(names), flush=True)


if __name__ == "__main__":
    main()
