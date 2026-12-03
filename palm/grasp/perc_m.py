"""Mo hinh M tren DUONG NHAN THUC (docs/05 muc 4.2, 7.4): dau vao dung dinh dang item cua ContactSet nhung lay tu
nhan thuc (perc_source): point cloud tich luy (he f0, z = len), goc = khoi tam uoc luong (bao loi), phap tuyen theo camera,
do cao so voi mat do (= diem thap nhat cua cloud), vung tac dong = 0, TWS 64 mau + luong 3D tu chuyen dong 'fused'.
Moi clip dung mo hinh cua FOLD ma vat thuoc tap test (chua thay vat). Heat du doan -> tam (m_data.centers_from_heat) ->
ghi cung dinh dang voi perc_source (perc_poses dung lai nguyen ven).
Dung (PC, GPU): python -m palm.grasp.perc_m --perc <imp_perc/test_v2m> --runs mg2_A3f_f{fold}_s0 --out <imp_perc/test_M>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from palm.grasp import m_data as MD
from tws import inputs as I
from palm.grasp import train_m as TM
from tws import build as B
from tws import contact_data as D
from tws import train_contact as T

N_PTS, N_TWS = 2048, 64
TIPS = [744, 320, 443, 554, 671]                 # dinh dau ngon MANO (nhu palm.sim.export_clips)
JREG = B.ROOT.parent / "palm_sim" / "private_mano" / "jreg.npz"   # bo hoi quy khop MANO (rieng tu, khong chia se)


def hand_records(z, Zc, jreg: dict, com: np.ndarray, ckey: str = "pipe", hkey: str = "hand_pr"):
    """M + tay tren duong nhan thuc (docs/05 muc 15): diem cham giai doan 2 (pipe_*, p >= 0.5) va 21 diem tay (16 khop
    hoi quy MANO + 5 dau ngon tu luoi tay du doan hand_pr) o cac khung dang cam t cua perc_source, dua ve he item
    (the gioi f0 - khoi tam uoc luong). Cung dinh dang ban ghi voi bo dem GT (m_data.hand_feats).
    Chan doan: ckey='gt' (diem cham GT giai doan 2) / hkey='hand_gt' (luoi tay GT), giu cloud + chuyen dong nhan thuc."""
    meta = json.loads(str(z["meta"]))
    h = int(meta["hand"])
    t = z["t"].astype(int)
    Ai = np.linalg.inv(Zc["A0"].astype(np.float64))
    to_item = lambda x: x @ Ai[:3, :3].T + Ai[:3, 3] - com          # noqa: E731
    ct, cp, cf, cs = [], [], [], []
    for k, tt in enumerate(t):
        on = np.flatnonzero(Zc[f"{ckey}_p"][tt, h] >= 0.5)
        for r in on:
            ct.append(k); cf.append(int(r)); cs.append(float(Zc[f"{ckey}_sig"][tt, h, r]))
            cp.append(to_item(Zc[f"{ckey}_c"][tt, h, r].astype(np.float64)))
    rec = dict(ct=np.asarray(ct, int), cp=np.asarray(cp, np.float64).reshape(-1, 3), cf=np.asarray(cf, int),
               cs=np.asarray(cs, np.float64))
    V = Zc[hkey][t, h].astype(np.float64)                          # (T, 778, 3) he vat
    Jr = jreg["left" if h == 0 else "right"]
    J = np.concatenate([np.einsum("jv,tvk->tjk", Jr, np.nan_to_num(V)), V[:, TIPS]], 1)
    J[~np.isfinite(V).all((1, 2))] = np.nan
    J = to_item(J.reshape(-1, 3)).reshape(J.shape)
    return rec, J, len(t)


MLS_R = 0.006


def item_from_perc(z, rng, hand=None, keys=("pipe", "hand_pr"), table_z: float | None = None) -> tuple[dict, np.ndarray]:
    """table_z (docs/05 muc 15.7, --train-norm): chuan hoa dau vao cho GIONG PHAN BO LUC HUAN LUYEN thay cho cach cu:
    - cloud + phap tuyen qua MLS ben vung 6 mm (palm.contact.geom.mls): phap tuyen lech ~7 do, gan muc 8 do cua dau vao
      huan luyen (1 view nhieu D435 + PCA 16 diem); PCA 16 diem tren cloud rig (4 camera x 5 khung, mat day nhieu lop)
      cho ~41 do, cloud goc ~18 do;
    - goc = tws.inputs.com_estimates nhu luc huan luyen (vat tren ban: bao loi cua cloud + hinh chieu xuong mat ban);
      TWS doi mo men theo goc moi nhu inputs.shift_origin;
    - do cao so voi mat ban (table_z, biet tu hieu chinh rig) thay cho diem thap nhat cua cloud.
    Chi so diem lay mau giu nguyen (cung rng) nen so sanh duoc voi cach cu."""
    P = z["pts"].astype(np.float64)
    N = z["nrm"].astype(np.float64)
    com = z["com"].astype(np.float64)
    sel = rng.choice(len(P), N_PTS, replace=len(P) < N_PTS)
    if table_z is None:
        q = (P[sel] - com).astype(np.float32)
        nrm = N[sel].astype(np.float32)
        sup = float(P[:, 2].min() - com[2])
        dlt = np.zeros(3)
    else:
        from palm.contact.geom import mls
        N = N / np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9)
        P, N = mls(P, N, MLS_R)
        ce = I.com_estimates(P, float(table_z), True)
        org = next((ce[j] for j in (2, 1, 0) if np.isfinite(ce[j]).all()), com)
        dlt = org - com
        com = org
        q = (P[sel] - com).astype(np.float32)
        nrm = N[sel].astype(np.float32)
        sup = float(table_z - com[2])
    feat = [nrm, (q[:, 2:3] - sup).astype(np.float32), np.zeros((N_PTS, 1), np.float32)]
    w, gd = z["w_held"].astype(np.float64), z["gdir_held"].astype(np.float64)
    if len(w) and np.any(dlt):
        w = np.c_[w[:, :3], w[:, 3:] - np.cross(dlt, w[:, :3]) / float(z["L"])]
    tw = np.zeros((N_TWS, 9), np.float32)
    mk = np.zeros(N_TWS, np.float32)
    ref = np.zeros((N_TWS, 6), np.float32)
    if len(w):
        j = rng.choice(len(w), N_TWS, replace=len(w) < N_TWS)
        tw[:] = np.c_[w[j] / 9.81, gd[j]]
        mk[:] = 1.0
        ref[:] = w[j]
    mot = dict(t=np.arange(len(z["acc_g"])), acc_g=z["acc_g"], omega=z["omega"], alpha=z["alpha"], A=np.eye(3))
    feat.append(MD.flow_feats(q, mot, 0.0))
    if hand is not None:                                            # (Zc, jreg): M + tay
        rec, J, nT = hand_records(z, hand[0], hand[1], com, *keys)
        feat.append(MD.hand_feats(q.astype(np.float64), nrm.astype(np.float64), rec, J, nT))
    it = dict(pts=q, feat=np.concatenate(feat, 1).astype(np.float32), y=np.zeros((N_PTS, 3), np.float32),
              glob=np.array([1.0], np.float32), fps_idx=D.fps_levels(q), tws=tw, tws_mask=mk, tws_ref=ref,
              tws_ref_mask=np.full(N_TWS, float(len(w) > 0), np.float32), L=np.float32(z["L"]))
    return it, com


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perc", required=True)
    ap.add_argument("--runs", default="mg2_A3f_f{fold}_s0", help="mau ten luot, {fold} = fold cua vat")
    ap.add_argument("--out", required=True)
    ap.add_argument("--contact", default="test_v2", help="M + tay: thu muc giai doan 2 (dev_v2 / test_v2)")
    ap.add_argument("--fixed-run", default="", help="dung MOT luot cho moi clip (chon tren dev, vat co the da thay)")
    ap.add_argument("--contact-key", default="pipe", choices=["pipe", "gt"], help="chan doan: diem cham du doan / GT")
    ap.add_argument("--hand-key", default="hand_pr", choices=["hand_pr", "hand_gt"], help="chan doan: tay du doan / GT")
    ap.add_argument("--train-norm", action="store_true",
                    help="chuan hoa dau vao nhu luc huan luyen (phap tuyen PCA, goc com_estimates, do cao so voi mat ban)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sp = D.load_splits()
    from palm.grasp.perc_source import all_clips
    cl = {c["clip"]: c for c in all_clips()}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    n_ok = 0
    for f in sorted(Path(a.perc).glob("*.npz")):
        dst = out / f.name
        if dst.exists():
            continue
        clip = f.stem
        fold = sp["fold"].get(cl[clip]["mesh_key"])
        run = TM.RUNS / (a.fixed_run or a.runs.format(fold=fold))
        fold = a.fixed_run or fold
        if fold is None or not (run / "ckpt_best.pt").exists():
            print(f"  bo {clip}: khong co mo hinh fold {fold}", flush=True)
            continue
        if fold not in models:
            ma = json.loads((run / "m_args.json").read_text())
            cfg, _ = T.load_run(run, None)
            TM.patch_model(ma["flow"], ma.get("hand", False))
            m = T.make_model(cfg).to(dev)
            m.load_state_dict(torch.load(run / "ckpt_best.pt", map_location=dev, weights_only=False)["ema"])
            m.eval()
            models[fold] = m
        z = np.load(f)
        ma = json.loads((run / "m_args.json").read_text())
        hand = None
        if ma.get("hand", False):
            hand = (np.load(TM.B.ROOT.parent / "palm_sim" / "contact" / a.contact / f"{clip}.npz"), dict(np.load(JREG)))
        tz = float(cl[clip]["table_level_scene"]) if a.train_norm else None
        it, com = item_from_perc(z, np.random.default_rng(0), hand, (a.contact_key, a.hand_key), tz)
        b = T.to_dev(D.collate([it]), dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pr = models[fold].predict(b).float().clamp(0, 1).cpu().numpy()[0]
        pr = pr.mean(0) if pr.ndim == 3 else pr
        cen = MD.centers_from_heat(it["pts"].astype(np.float64), it["feat"][:, :3].astype(np.float64), pr)
        cen["mu"] = cen["mu"].astype(np.float64) + com
        d = {k: z[k] for k in z.files}
        d.update(centers=cen, heat_pred=pr.astype(np.float16), pred_pts=(it["pts"] + com).astype(np.float32),
                 m_run=str(run.name))
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **d)
        os.replace(tmp, dst)
        n_ok += 1
        print(f"  {clip}: fold {fold}, {len(cen)} tam", flush=True)
    print("XONG", n_ok, flush=True)


if __name__ == "__main__":
    main()
