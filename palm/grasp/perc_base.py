"""BASELINE tren DUONG NHAN THUC (docs/05 muc 15.4, ban hoi 02/12/2026): cung dau vao giai doan 1-2 nhu D-perc / M + tay
(point cloud tich luy cua rig, khoi tam bao loi, TWS tu chuyen dong 'fused', co tay MANO du doan), thay cho item lay mau
tu luoi vat. GT chi dung de dat canh Isaac va do D_h (nhu perc_poses).
  pack  : moi canh -> item nhan thuc (perc_m.item_from_perc, rng 0: DUNG 2048 diem nhu M + tay) -> goi <out>/0000.npz
          (names, hashes, pts he f0 - khoi tam, z len) cho tws/ext_affordance.py (OpenAD / AffNet, venv aff).
  m1    : truong cham M1 (luot tham chieu eval_analytic.REF_RUN cua FOLD ma vat thuoc tap test; chi 5 kenh dau vao:
          phap tuyen, do cao, vung tac dong = 0) -> <out>/pred_test/0000.npz.
  poses : moi truong (N, 3) tren 2048 diem item, dua ve he canh (nhu perc_poses):
            <b>w2p   = cau noi gripper_bridge.bridge_wrist2 (vung >= 0.5 max, chon phia theo co tay) nhu predw2 / <b>w2;
            m1 them gwsC0w_m1p / gwsC1w_m1p = tam tu heat (m_data.centers_from_heat) -> chon GWS tren cloud day du.
          y (cho D_h cua cau noi) = nhan GT cua item luoi o diem gan nhat (<= 5 mm), chi de cham diem.
          -> <sim>/poses_wrist_pbase.json (Isaac doc poses_wrist*.json).
Dung (PC, venv tws, trong task_grasp_data):
  python -m palm.grasp.perc_base pack  --sim <sim/perc_test> --perc <imp_perc/test_p1> --out <pbase/test/items>
  python -m palm.grasp.perc_base m1    --sim <sim/perc_test> --perc <imp_perc/test_p1> --out <pbase/test/m1>
  python -m palm.grasp.perc_base poses --sim <sim/perc_test> --perc <imp_perc/test_p1> --pack <pbase/test/items>
                                       --preds m1:<pbase/test/m1>,openad:<...>,affnet:<...>
"""
from __future__ import annotations

import argparse
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from palm.grasp import perc_m as PM
from palm.grasp import select as SL
from palm.grasp.eval_analytic import REF_RUN
from palm.grasp.m_data import centers_from_heat
from palm.grasp.perc_poses import PSIM, held_tws, sel_cloud, xf
from palm.grasp.perc_source import all_clips
from palm.grasp.replay_poses import KEYS, clean
from palm.grasp.replay_scenes import contact_set
from tws import build as B
from tws import contact_data as D
from tws import contact_physics as PH
from tws import gripper_bridge as GB
from tws import sim_export as SE
from tws import train_contact as T

Y_NN = 0.005


def scenes(sim: Path):
    sel = pd.read_csv(sim / "select.csv").set_index("file")
    names = (sim / "names.txt").read_text(encoding="utf8").split()
    return names, sel


def perc_item(perc: Path, clip: str):
    zp = np.load(perc / f"{clip}.npz")
    it, com = PM.item_from_perc(zp, np.random.default_rng(0), None)
    it["feat"] = it["feat"][:, :5].copy()                 # bo luong 3D: M1 / affordance chi thay hinh hoc + do cao
    return zp, it, com


def cmd_pack(a):
    sim, perc, out = Path(a.sim), Path(a.perc), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names, sel = scenes(sim)
    P = [perc_item(perc, sel.loc[n, "clip"])[1]["pts"] for n in names]
    np.savez_compressed(out / "0000.npz", names=np.array(names), pts=np.stack(P).astype(np.float32),
                        hashes=np.array([zlib.crc32(n.encode()) for n in names], np.int64))
    print("XONG goi", len(names), "canh ->", out, flush=True)


@torch.no_grad()
def cmd_m1(a):
    sim, perc, out = Path(a.sim), Path(a.perc), Path(a.out)
    (out / "pred_test").mkdir(parents=True, exist_ok=True)
    names, sel = scenes(sim)
    sp = D.load_splits()
    cl = {c["clip"]: c for c in all_clips()}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, preds, used = {}, [], {}
    for n in names:
        clip = sel.loc[n, "clip"]
        fold = a.fold if a.fold >= 0 else sp["fold"].get(cl[clip]["mesh_key"])
        run = B.ROOT / REF_RUN[fold]
        if fold not in models:
            cfg, _ = T.load_run(run, None)
            m = T.make_model(cfg).to(dev)
            m.load_state_dict(torch.load(run / "ckpt_best.pt", map_location=dev, weights_only=False)["ema"])
            m.eval()
            models[fold] = m
        _, it, _ = perc_item(perc, clip)
        b = T.to_dev(D.collate([it]), dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p = models[fold].predict(b).float().clamp(0, 1).cpu().numpy()[0]
        preds.append((p if p.ndim == 3 else p[None]).astype(np.float16))
        used[n] = run.name
    np.savez_compressed(out / "pred_test" / "0000.npz", names=np.array(names), preds=np.stack(preds),
                        hashes=np.array([zlib.crc32(n.encode()) for n in names], np.int64))
    (out / "runs.json").write_text(json.dumps(used, indent=1), encoding="utf8")
    print("XONG M1", len(names), "canh; luot:", sorted(set(used.values())), flush=True)


def frame(name: str, clip: str, sim: Path, zp, ds_, pos, static: bool = False):
    """Nhu perc_poses.one: he f0 nhan thuc -> he canh (vat luc t0); TWS, L, co tay du doan; item luoi GT (do D_h).
    static: TWS rong -> TWS nang tinh (perc_poses.held_tws)."""
    m = json.loads(str(zp["meta"]))
    Cz = np.load(PSIM / "clips" / f"{clip}.npz")
    fr = Cz["frames"]
    zs = np.load(B.DATA / m["dataset"] / f"{m['seq']}.npz")
    zs_meta = json.loads(str(zs["meta"]))
    c = next(x for x in all_clips() if x["clip"] == clip)
    base = zs_meta["objects"][int(c["obj_idx"])]["base"]
    PT = zs["part_T"][:, base].astype(np.float64)
    X = Cz["obj_T"][0].astype(np.float64) @ np.linalg.inv(PT[fr[0]])
    tr = np.load(sim / "traj" / f"{name}.npz", allow_pickle=False)
    Bm = tr["B"].astype(np.float64)
    t0 = int(tr["frames"][0])
    Ts = Bm @ np.linalg.inv(X)
    s0 = int(fr[int(zp["f0"])])
    Dsc = Bm @ PT[s0] @ np.linalg.inv(PT[t0]) @ np.linalg.inv(Bm)
    Tf = np.linalg.inv(Dsc) @ Ts
    R = Tf[:3, :3]
    w = held_tws(zp, static)
    tws = np.c_[w[:, :3] @ R.T, w[:, 3:] @ R.T] if len(w) else np.zeros((0, 6))
    ig = int(tr["i_g"])
    Dg = tr["obj_T"][ig].astype(np.float64) @ np.linalg.inv(tr["obj_T"][0].astype(np.float64))
    J = np.load(PSIM / "fit_mano/rig2_v1/fit" / f"{clip}__pc.npz")["J"]
    tg = t0 + ig - int(fr[0])
    h = int(m["hand"])
    pw = None
    if 0 <= tg < len(J) and np.isfinite(J[tg, h, 0]).all():
        pw = xf(np.linalg.inv(Dg), xf(Ts, J[tg, h, 0][None]))[0]
    it, _ = SE.rebuild(ds_, pos[name])
    return Tf, tws, float(zp["L"]), pw, it


def cmd_poses(a):
    sim, perc = Path(a.sim), Path(a.perc)
    names, sel = scenes(sim)
    pk = np.load(Path(a.pack) / "0000.npz")
    pts_pack = {str(n): p for n, p in zip(pk["names"], pk["pts"])}
    preds = {}
    for spec in a.preds.split(","):
        b, d = spec.split(":", 1)
        z = np.load(Path(d) / "pred_test" / "0000.npz")
        preds[b] = {str(n): p.astype(np.float64) for n, p in zip(z["names"], z["preds"])}
    ds_, paths = contact_set(1, "files", names)
    pos = {Path(p).stem: i for i, p in enumerate(paths)}
    sx = a.suffix
    pf = sim / f"poses_wrist_pbase{sx}.json"
    out = json.loads(pf.read_text(encoding="utf8")) if pf.exists() else {}
    for k, n in enumerate(names):
        clip = sel.loc[n, "clip"]
        zp, it0, com = perc_item(perc, clip)
        assert np.allclose(it0["pts"], pts_pack[n], atol=1e-6), f"{n}: diem item khac luc dong goi"
        Tf, tws, L, pw, git = frame(n, clip, sim, zp, ds_, pos, a.tws_static)
        P0, N0 = sel_cloud(zp, a.mls)                                      # cloud chon (lam min neu --mls)
        iq = cKDTree(zp["pts"].astype(np.float64)).query(it0["pts"].astype(np.float64) + com)[1]   # item = tap con cloud
        q = xf(Tf, P0[iq])                                                 # 2048 diem item -> he canh
        nq = N0[iq] @ Tf[:3, :3].T
        full = xf(Tf, P0)
        nfull = N0 @ Tf[:3, :3].T
        d, j = cKDTree(git["pts"].astype(np.float64)).query(q)
        y = np.where((d <= Y_NN)[:, None], git["y"][j].astype(np.float64), 0.0)
        gt = git["pts"].astype(np.float64)[(git["y"] >= PH.THR).any(1)]
        gtree = cKDTree(gt) if len(gt) else None
        tws_sel = tws[PH.extreme_samples(tws, PH.MAX_TWS)] if len(tws) else tws
        P = out.get(n, {})
        for b, pr in preds.items():
            p = pr[n]
            p = p.mean(0) if p.ndim == 3 else p
            key = ("predw2p" if b == "m1" else f"{b}w2p") + sx
            if key not in P:
                if pw is not None and len(tws):
                    r = GB.bridge_wrist2(q, nq, p, y, tws, L, pw, seed=zlib.crc32(n.encode()), methods=("pred",),
                                         side=True, tag="w2")
                    P[key] = {g: clean({kk: r.get(f"br_predw2_{g}_{kk}") for kk in ("found", "feas", "nstar", "dh",
                                                                                     "wang", "pose")})
                              for g in GB.GRIPPERS}
                else:
                    P[key] = {g: dict(found=0) for g in GB.GRIPPERS}
            if b == "m1" and f"gwsC0w_m1p{sx}" not in P:
                cen = centers_from_heat(q, nq, p)
                for g, gg in GB.GRIPPERS.items():
                    r = SL.select(full, nfull, cen, tws_sel, L, gg, wrist=pw) if len(cen) and len(tws_sel) \
                        else {"C0": None, "C1": None}
                    for v in ("C0", "C1"):
                        s = SL.summarize(r[v], np.zeros((len(full), 3)), full)
                        if r[v] is not None and gtree is not None:
                            s["dh"] = float(gtree.query(np.r_[r[v]["Pp"], r[v]["Pm"]])[0].mean() * 1000)
                        P.setdefault(f"gwsC{v[1]}w_m1p{sx}", {})[g] = clean({kk: s.get(kk) for kk in KEYS})
        out[n] = P
        tmp = pf.with_suffix(".tmp")
        tmp.write_text(json.dumps(out), encoding="utf8")
        os.replace(tmp, pf)
        fnd = {m_: sum(int(dd[g].get("found") or 0) for g in GB.GRIPPERS) for m_, dd in P.items()}
        print(f"  {k + 1}/{len(names)} {n}: {fnd}{'' if pw is not None else ' (khong co co tay)'}", flush=True)
    print("XONG", len(out), "/", len(names), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "m1", "poses"])
    ap.add_argument("--sim", required=True)
    ap.add_argument("--perc", required=True, help="thu muc perc_source cua canh (cloud / TWS / khoi tam giong moi tap)")
    ap.add_argument("--out", default="")
    ap.add_argument("--pack", default="")
    ap.add_argument("--preds", default="")
    ap.add_argument("--fold", type=int, default=-1, help="m1: co dinh fold (dev); mac dinh fold cua vat")
    ap.add_argument("--mls", type=float, default=0.0, help="poses: lam min cloud truoc cau noi / chon (m); 0 = tat")
    ap.add_argument("--tws-static", action="store_true", help="poses: TWS rong -> TWS nang tinh")
    ap.add_argument("--suffix", default="", help="poses: hau to ten cach + file (vd 's'), giu ket qua cu")
    a = ap.parse_args()
    dict(pack=cmd_pack, m1=cmd_m1, poses=cmd_poses)[a.cmd](a)


if __name__ == "__main__":
    main()
