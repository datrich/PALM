"""Phuong an D tren DUONG NHAN THUC (docs/05 muc 4.1, 7.4): truong diem cham quan trong tu dau ra giai doan 1 + 2,
KHONG dung GT (chi dung GT o buoc cuoi de dat tu the vao canh Isaac, nhu robot thao tac trong the gioi that).

He chung = THE GIOI O KHUNG f0 cua clip (he cua point cloud tich luy giai doan 2; vat dung yen luc do):
  - diem cham moi khung: giai doan 2 test_v2 (pipe_*: p, c, sigma theo (tay, vung tay)); c luu trong he vat GT bang
    A0 = G[f0]^-1 chi de cham diem -> dua ve he f0 bang A0^-1 (khong them thong tin GT);
  - chuyen dong vat: D(t) = F(t) F(f0)^-1, F = 'fused' (giai doan 1, nhan thuc);
  - khoi tam / quan tinh: mat do deu tren BAO LOI cua point cloud tich luy (physics.mass_properties);
  - khung dang cam: F hop le, health >= HMIN, tay dang cam co diem cham (p >= 0.5), vat nhac >= LIFT_M so voi f0.
Dau ra <out>/<clip>.npz: centers (he f0, tam tuyet doi), com, L, cloud (pts, nrm, he f0), G_f0 (pose GT luc f0: chi de dat
vao canh), episode (file doan mot tay khop), meta.
Dung (PC, venv tws): python -m palm.grasp.perc_source --split test --out <palm_grasp/imp_perc/test_v2>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from palm.grasp import gt_source as S
from palm.grasp import physics as P
from tws import build as B
from tws import wrench as W

PSIM = B.ROOT.parent / "palm_sim"
HMIN, P_MIN = 0.8, 0.5


CLIP_FILES = ("clips_rig2_d3.json", "clips_rig2_d3_dev2.json")    # dev2: clip dev mo rong (docs/05 muc 15.3)


def all_clips() -> list:
    out = []
    for i, fn in enumerate(CLIP_FILES):
        p = PSIM / fn
        if p.exists():
            out += [dict(c, split="dev2") if i else c for c in json.loads(p.read_text(encoding="utf8"))]
    return out


def clip_list(split: str) -> list:
    return [c for c in all_clips() if c["split"] == split]


def ok_ids(name: str = "test_v2") -> dict:
    out = {}
    for f in (PSIM / "contact" / name).glob("summary.partial*.jsonl"):
        for ln in f.read_text().splitlines()[1:]:
            if ln.strip():
                r = json.loads(ln)
                out[r["clip"]] = bool(r.get("ok_id", False))
    return out


def match_episode(ep, c) -> str | None:
    hand = 0 if c["hand"] == "left" else 1
    e = ep[(ep.dataset == c["dataset"]) & (ep.key == c["seq"]) & (ep.obj == int(c["obj_idx"])) & (ep.hand == hand)]
    e = e[(e.t0 < int(c["f1"])) & (e.t_end > int(c["f0"]))]
    if not len(e):
        return None
    ov = np.minimum(e.t_end, int(c["f1"])) - np.maximum(e.t0, int(c["f0"]))
    return str(e.iloc[int(np.argmax(ov.to_numpy()))]["file"])


def fill_poses(F: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Khung khong hop le -> pose khung hop le gan nhat (de loc SG chay lien tuc; cac khung nay khong duoc dung)."""
    idx = np.flatnonzero(ok)
    out = F.copy()
    for t in np.flatnonzero(~ok):
        out[t] = F[idx[np.argmin(np.abs(idx - t))]]
    return out


def one_clip(c: dict, contact: str, ep, src_c: str = "pipe", src_m: str = "fused", src_mass: str = "hull",
             p_min: float = P_MIN, prm: dict | None = None, frames: str = "contact") -> dict | None:
    """src_*: nguon nhan thuc (mac dinh) hoac "gt" (chan doan nguon loi tren dev, docs/05 muc 14.5)."""
    clip = c["clip"]
    Z = np.load(PSIM / "contact" / contact / f"{clip}.npz")
    E = np.load(PSIM / "eval_obj" / "B_rig2_recon_pred_s2" / f"{clip}.npz")
    Cz = np.load(PSIM / "clips" / f"{clip}.npz")
    fps = float(Cz["fps"])
    F, G, health = E["fused"], E["gt"], np.nan_to_num(E["health"], nan=0.0)
    n = min(len(F), len(Z["pipe_p"]))
    validF = np.isfinite(F[:n]).all((1, 2))
    if not validF.any():
        return None
    f0 = int(np.flatnonzero(validF)[0])
    A0 = Z["A0"].astype(np.float64)                         # the gioi f0 -> he vat GT (cua giai doan 2, chi de cham)
    Ai = np.linalg.inv(A0)
    Pw, Nw = Z["cl_P"].astype(np.float64), Z["cl_N"].astype(np.float64)
    Nw /= np.linalg.norm(Nw, axis=1, keepdims=True).clip(1e-9)
    hull = ConvexHull(Pw)
    Fh = hull.simplices.copy()                                           # qhull khong dinh huong mat: quay ra ngoai
    ctr = Pw[hull.vertices].mean(0)
    a_, b_, c_ = Pw[Fh[:, 0]], Pw[Fh[:, 1]], Pw[Fh[:, 2]]
    inward = np.einsum("ij,ij->i", np.cross(b_ - a_, c_ - a_), a_ - ctr) < 0
    Fh[inward] = Fh[inward][:, [0, 2, 1]]
    _, com, Iu = P.mass_properties(Pw, Fh)
    if src_mass == "gt":                                               # khoi tam / quan tinh tu luoi GT (chan doan)
        Mm = B.meshes()[c["mesh_key"]]
        Gf = G[int(np.flatnonzero(np.isfinite(F[:len(Z["pipe_p"])]).all((1, 2)))[0])]
        com = Gf[:3, :3] @ Mm["com"].astype(np.float64) + Gf[:3, 3]
        Iu = Gf[:3, :3] @ Mm["inertia"].astype(np.float64) @ Gf[:3, :3].T
    L = float(np.linalg.norm(Pw - com, axis=1).max())
    if src_m == "gt":                                                  # chuyen dong GT (chan doan)
        F = G.astype(np.float64)
    Fi = fill_poses(F[:n], validF)
    Dw = np.einsum("nij,jk->nik", Fi, np.linalg.inv(Fi[f0]))          # chuyen dong vat trong the gioi, so voi f0
    w, cw = W.task_wrench(Dw[:, None], [com], [Iu], [1.0], 0, np.array([0.0, 0, 1.0]), fps, L)
    h = 0 if c["hand"] == "left" else 1
    lift = (cw[:, 2] - cw[f0, 2]) >= W.LIFT_M
    kp = "gt" if src_c == "gt" else "pipe"
    use = validF & (health[:n] >= HMIN) & lift
    if frames == "contact":                       # mac dinh (D): chi khung tay dang cam co diem cham; "lift" (M + tay,
        use &= (Z[f"{kp}_p"][:n, h] >= p_min).any(1)   # docs/05 muc 15): moi khung vat duoc nhac, pose tin cay
    use[: W.SG_WIN // 2] = use[n - W.SG_WIN // 2:] = False
    tree = cKDTree(Pw)
    frames = []
    for t in np.flatnonzero(use):
        k = np.flatnonzero(Z[f"{kp}_p"][t, h] >= p_min)
        cc = Z[f"{kp}_c"][t, h, k].astype(np.float64) @ Ai[:3, :3].T + Ai[:3, 3]       # he f0
        nn = Nw[tree.query(cc)[1]]
        frames.append(dict(t=int(t), w=w[t].astype(np.float64), p=cc - com, n=nn, finger=k.astype(int),
                           conf=Z[f"{kp}_p"][t, h, k].astype(np.float64), sigma=Z[f"{kp}_sig"][t, h, k].astype(np.float64)))
    r = P.importance(frames, L, surf=(Pw - com, Nw), **(prm or {}))
    cen = r["centers"].copy()
    cen["mu"] = cen["mu"].astype(np.float64) + com
    # chuyen dong (he vat = the gioi f0) o cac khung dang cam: TWS cho C1 / mo hinh M, luong 3D
    _, acc, Rm, om, al = W.rigid_kinematics(Dw, com, fps)
    tu = np.flatnonzero(use)
    tb = lambda v: np.einsum("nji,nj->ni", Rm[tu], v)        # noqa: E731
    g = np.array([0.0, 0, -W.G])
    mot = dict(w_held=w[tu].astype(np.float32), gdir_held=tb(np.tile([0.0, 0, -1.0], (len(tu), 1))).astype(np.float32),
               acc_g=tb(acc[tu] - g).astype(np.float32), omega=tb(om[tu]).astype(np.float32),
               alpha=tb(al[tu]).astype(np.float32))
    return dict(centers=cen, com=com, L=L, pts=Pw.astype(np.float32), nrm=Nw.astype(np.float32), G_f0=G[f0], F_f0=F[f0],
                f0=f0, t=r["t"], feas=r["feas"], S=r["S"].astype(np.float16), episode=match_episode(ep, c) or "", **mot,
                meta=json.dumps(dict(clip=clip, dataset=c["dataset"], seq=c["seq"], hand=h, n_frames=len(frames),
                                     feas=float(r["feas"].mean()) if len(r["feas"]) else 0.0, n=n, fps=fps)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--contact", default="test_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pmin", type=float, default=P_MIN)
    ap.add_argument("--minfr", type=int, default=3)
    ap.add_argument("--frames", default="contact", choices=["contact", "lift"],
                    help="khung dang cam: contact (D, mac dinh) | lift (M + tay: khong doi phai thay cham)")
    ap.add_argument("--agg", default="max2")
    ap.add_argument("--infeas", default="zero", choices=["zero", "soft", "fallback"])
    ap.add_argument("--src", default="pipe,fused,hull", help="nguon: tiep xuc (pipe|gt), chuyen dong (fused|gt), khoi luong (hull|gt)")
    a = ap.parse_args()
    sc, sm, sms = a.src.split(",")
    prm = dict(min_frames=a.minfr, agg=a.agg, infeas=a.infeas)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep = S.episodes()
    oks = ok_ids(a.contact)
    rows = []
    for c in clip_list(a.split):
        dst = out / f"{c['clip']}.npz"
        if dst.exists() or c["clip"] not in oks:
            continue
        try:
            r = one_clip(c, a.contact, ep, sc, sm, sms, a.pmin, prm, a.frames)
        except Exception as e:  # noqa: BLE001
            print(f"  LOI {c['clip']}: {e!r}"[:300], flush=True)
            continue
        if r is None:
            continue
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **r)
        os.replace(tmp, dst)
        m = json.loads(r["meta"])
        rows.append(m)
        print(f"  {c['clip']}: {m['n_frames']} khung cam, kha thi {m['feas']:.0%}, tam giu {int(r['centers']['keep'].sum())}, "
              f"doan {r['episode'] or '-'}", flush=True)
    print("XONG", len(rows), flush=True)


if __name__ == "__main__":
    main()
