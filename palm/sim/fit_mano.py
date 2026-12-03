"""Khop MANO bang RGB-D (offline) sau WiLoR ghep 4 camera; danh gia so voi GT tay cua HOT3D / ARCTIC.

Buoc obs : moi khung: YOLO + WiLoR moi camera -> mv_hands (giong het eval_hand --method wilor, ghep mv) -> 21 khop the gioi
           + camera thanh vien cua moi tay (21 diem 2D, tham so MANO WiLoR). -> <data>/fit_mano/<name>/obs/<clip>.npz
Buoc fit : moi tay, CA DOAN mot lan (toi uu dong thoi moi khung co ket qua mv). Bien: quay goc + dich (moi khung), 15 khop
           (moi khung, truc-goc), beta (chung ca doan). Khoi tao: khop + beta tu WiLoR (camera co tay lon nhat; tay trai:
           lat guong tham so), quay + dich = Kabsch MANO -> 21 khop mv. Ham muc tieu (Geman-McClure tru prior):
             E2d   21 diem 2D WiLoR o cac camera thanh vien (px)
             Epc   diem do sau D435 quanh tay -> mat MANO (diem - mat phang tiep xuc tai dinh gan nhat quay ve camera)
                   diem lay trong hop chieu cua luoi khoi tao, cach luoi khoi tao <= TAU (KHONG dung mask GT)
             Efree dinh quay ve camera khong duoc nam truoc mat do duoc > FREE_M (chỗ camera thay trong)
             Eprior khop gan WiLoR, beta gan trung vi WiLoR;  Eacc gia toc 21 khop theo thoi gian
           Bien the: kp2d (E2d + prior + acc), pc (+Epc), full (+Efree), full_gtmask (chan doan: diem tay lay bang mask GT).
Buoc eval: MPJPE / co tay / PA-MPJPE / PVE (778 dinh) so GT, cung tap khung nhu eval_hand: GT co, tay >= 300 px o >= 2
           camera, bo khung > 30 % dinh tay GT duoi mat do nhan tao. -> <name>/summary.json
Dung (PC, env palm_rt, cwd task_grasp_data):
  python -m palm.sim.fit_mano --data ../recordings/task_grasp_data/palm_sim --pass B_rig --name rig_v1 \
         --clips ../recordings/task_grasp_data/palm_sim/clips_rigtest.json --stage all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("PYOPENGL_PLATFORM", "nt" if os.name == "nt" else "egl")
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from palm.sim import fp_env
from palm.sim.agg_hand import UNDER_MAX, under_plane
from palm.sim.d435 import d435_noise

SIDES = ("left", "right")
HAND_PX = 300
TIPS = [744, 320, 443, 554, 671]
MANO_TO_OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
VARIANTS = dict(kp2d=dict(pc=0.0, free=0.0), pc=dict(pc=1.0, free=0.0), full=dict(pc=1.0, free=0.5),
                full_gtmask=dict(pc=1.0, free=0.5, gtmask=True))
S2D, SPC, SFREE, SACC = 5.0, 0.005, 0.010, 0.010          # thang Geman-McClure: px, m, m, m/khung^2
W_POSE, W_BETA, W_ACC = 0.5, 0.01, 0.2
TAU, NPT, FREE_M, FACE_FREE = 0.03, 256, 0.010, 0.3


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pass", dest="pas", default="B_rig")
    ap.add_argument("--name", required=True)
    ap.add_argument("--clips", default="")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--stage", choices=["obs", "fit", "eval", "all"], default="all")
    ap.add_argument("--variants", default="kp2d,pc,full,full_gtmask")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--mano_dir", default="")
    ap.add_argument("--free_gate", type=float, default=None, help="loai cum tay vi pham khong gian trong (vd 0.5)")
    return ap.parse_args()


def clip_list(a, data):
    root = data / "render" / a.pas
    clips = sorted(p.parent.name for p in root.glob("*/DONE"))
    if a.clips:
        keep = {c["clip"] for c in json.loads(Path(a.clips).read_text())}
        clips = [c for c in clips if c in keep]
    return clips


def cams(info):
    K = np.array(info["K"], float)
    Twc = [np.array(c["T_world_cam"], float) for c in info["cams"]]
    return K, Twc, [np.linalg.inv(T) for T in Twc]


def depth_mm(d, info, k, f):
    dep = np.array(Image.open(d / f"cam{k}" / "depth" / f"{f:05d}.png"))
    return d435_noise(dep, seed=(int(info["seed"]) * 7919 + k * 104729 + f + 17) % (2 ** 32))


# ------------------------------------------------------------------ buoc obs
def collect(a, data, clip, det, model, path):
    from palm.sim.eval_hand import batch_rerun, mv_hands
    d = data / "render" / a.pas / clip
    info = json.loads((d / "cams.json").read_text())
    K, Twc, Tcw = cams(info)
    V, n = len(Twc), int(info["n"])
    frames = np.arange(0, n, a.stride)
    F = len(frames)
    J = np.full((F, 2, 21, 3), np.nan)
    nv = np.zeros((F, 2), np.int8)
    uv = np.full((F, 2, V, 21, 2), np.nan, np.float32)
    hp = np.full((F, 2, V, 15, 3, 3), np.nan, np.float32)
    bt = np.full((F, 2, V, 10), np.nan, np.float32)
    hpx = np.zeros((F, 2, V), np.int64)
    prev, prevJ = {s: None for s in SIDES}, {s: None for s in SIDES}

    def load(f):                                         # doc anh + nhieu do sau (chay truoc o luong phu)
        bg, dp, hp_ = [], [], np.zeros((2, V), np.int64)
        for k in range(V):
            rgb = np.array(Image.open(d / f"cam{k}" / "rgb" / f"{f:05d}.jpg"))[..., :3]
            bg.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            dp.append(depth_mm(d, info, k, f) / 1000.0)
            msk = np.array(Image.open(d / f"cam{k}" / "mask" / f"{f:05d}.png"))
            for si in range(2):
                hp_[si, k] = int((msk == 2 + si).sum())
        return bg, dp, hp_

    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(6)
    futs = {f: ex.submit(load, f) for f in frames[:8]}
    for fi, f in enumerate(frames):
        if fi + 8 < F:
            futs[frames[fi + 8]] = ex.submit(load, frames[fi + 8])
        bgrs, deps, hpx[fi] = futs.pop(f).result()
        dets = det.all_multi(bgrs)                       # YOLO 1 lan cho 4 anh, WiLoR 1 lan cho moi hop
        outs = model.run_multi(bgrs, dets)
        mv = mv_hands(outs, K, Twc, Tcw, deps, prev, None, prevJ=prevJ, free_gate=a.free_gate,
                      rerun_many=lambda reqs: batch_rerun(model, bgrs, reqs))
        for si, s in enumerate(SIDES):
            if s not in mv:
                prev[s] = prevJ[s] = None
                continue
            r = mv[s]
            J[fi, si], nv[fi, si] = r["J"], r["n_view"]
            prev[s] = r["J"][0] if r["n_view"] >= 2 else prev[s]
            prevJ[s] = r["J"] if r["n_view"] >= 2 else prevJ[s]
            for m in r.get("mem", []):
                k = m["view"]
                uv[fi, si, k] = m["uv"]
                if m["mano"] is not None:
                    hp[fi, si, k], bt[fi, si, k] = m["mano"]["hp"], m["mano"]["b"]
    ex.shutdown()
    np.savez_compressed(path, frames=frames, J=J, nv=nv, uv=uv, hp=hp, bt=bt, hpx=hpx)


# ------------------------------------------------------------------ MANO
class Mano:
    def __init__(self, mano_dir: Path, dev):
        import smplx
        import torch
        self.torch, self.dev = torch, dev
        self.L = {s: smplx.create(str(mano_dir / f"MANO_{s.upper()}.pkl"), "mano", use_pca=False, flat_hand_mean=True,
                                  is_rhand=(s == "right")).to(dev) for s in SIDES}
        l_, r_ = self.L["left"], self.L["right"]
        if torch.sum(torch.abs(l_.shapedirs[:, 0, :] - r_.shapedirs[:, 0, :])) < 1:   # loi dau shapedirs cua MANO trai
            l_.shapedirs[:, 0, :] *= -1
        self.faces = {s: torch.as_tensor(self.L[s].faces.astype(np.int64), device=dev) for s in SIDES}
        self.nsign = {}
        for s in SIDES:                                  # huong phap tuyen ra ngoai (MANO trai co the nguoc chieu mat)
            z = torch.zeros(1, 3, device=dev)
            v, _ = self(s, z, torch.zeros(1, 45, device=dev), torch.zeros(1, 10, device=dev), z)
            n = self.normals(s, v, 1.0)
            self.nsign[s] = 1.0 if float(((v - v.mean(1, keepdim=True)) * n).sum(-1).mean()) > 0 else -1.0

    def __call__(self, s, go, hp, b, tr):
        o = self.L[s](global_orient=go, hand_pose=hp, betas=b, transl=tr)
        v = o.vertices
        j = self.torch.cat([o.joints[:, :16], v[:, TIPS]], 1)[:, MANO_TO_OPENPOSE]
        return v, j

    def normals(self, s, v, sign=None):
        torch = self.torch
        f = self.faces[s]
        v0, v1, v2 = v[:, f[:, 0]], v[:, f[:, 1]], v[:, f[:, 2]]
        fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
        n = torch.zeros_like(v)
        for c in range(3):
            n.index_add_(1, f[:, c], fn)
        return torch.nn.functional.normalize(n, dim=-1) * (self.nsign[s] if sign is None else sign)


def gm(r):
    """Geman-McClure tren phan du da chia thang: r^2 / (r^2 + 1) (bi chan, ben voi ngoai lai)."""
    r2 = r * r
    return r2 / (r2 + 1.0)


def kabsch(X, Y):
    """R, t: R X + t ~ Y (X, Y (N,3))."""
    mx, my = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((X - mx).T @ (Y - my))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, my - R @ mx


# ------------------------------------------------------------------ buoc fit
def fit_side(mano, s, si, obs, d, info, variant, iters, dget):
    """-> (J (F,21,3), V (F,778,3)) nan o khung khong co ket qua mv; dict thong tin."""
    import torch
    from scipy.spatial.transform import Rotation
    dev = mano.dev
    frames, Jmv = obs["frames"], obs["J"][:, si]
    F = len(frames)
    outJ = np.full((F, 21, 3), np.nan)
    outV = np.full((F, 778, 3), np.nan)
    sel = np.nonzero(np.isfinite(Jmv).all((1, 2)))[0]
    if len(sel) == 0:
        return outJ, outV, dict(n=0)
    T = len(sel)
    K, Twc, Tcw = cams(info)
    Vn = len(Twc)
    uv = obs["uv"][sel, si]                                    # (T,V,21,2)
    hp = obs["hp"][sel, si]                                    # (T,V,15,3,3)
    bt = obs["bt"][sel, si]
    # khop khoi tao: camera thanh vien co tay lon nhat (theo hop 21 diem 2D) co tham so MANO
    M = np.diag([-1.0, 1.0, 1.0])
    aa0 = np.zeros((T, 15, 3))
    have = np.zeros(T, bool)
    for t in range(T):
        best, ka = -1.0, None
        for k in range(Vn):
            if np.isfinite(hp[t, k]).all() and np.isfinite(uv[t, k]).all():
                ext = uv[t, k].max(0) - uv[t, k].min(0)
                if ext.prod() > best:
                    best, ka = float(ext.prod()), k
        if ka is not None:
            Rm = hp[t, ka].astype(np.float64)
            if s == "left":                                     # WiLoR chay tren anh lat -> tham so tay phai: lat guong
                Rm = M @ Rm @ M
            aa0[t] = Rotation.from_matrix(Rm).as_rotvec()
            have[t] = True
    if not have.any():
        return outJ, outV, dict(n=0)
    for t in range(T):                                          # khung khong co MANO: lay khung gan nhat co
        if not have[t]:
            aa0[t] = aa0[np.nonzero(have)[0][np.argmin(np.abs(np.nonzero(have)[0] - t))]]
    b0 = np.nanmedian(bt.reshape(-1, 10), 0)
    b0 = np.where(np.isfinite(b0), b0, 0.0)
    tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    with torch.no_grad():
        zt = torch.zeros(T, 3, device=dev)
        _, J0 = mano(s, zt, tt(aa0.reshape(T, 45)), tt(b0)[None].expand(T, -1), zt)
    J0 = J0.cpu().numpy()
    go0, tr0 = np.zeros((T, 3)), np.zeros((T, 3))
    for t in range(T):
        Rg, tg = kabsch(J0[t], Jmv[sel[t]])
        go0[t] = Rotation.from_matrix(Rg).as_rotvec()
        tr0[t] = tg + Rg @ J0[t, 0] - J0[t, 0]                  # quay quanh khop goc (co tay) cua smplx
    # du lieu anh
    Kt = tt(K)
    Rcw = tt(np.stack([T_[:3, :3] for T_ in Tcw]))
    tcw = tt(np.stack([T_[:3, 3] for T_ in Tcw]))
    C = tt(np.stack([T_[:3, 3] for T_ in Twc]))
    H, W = int(info["H"]), int(info["W"])
    uvt = tt(np.nan_to_num(uv))
    uvm = tt(np.isfinite(uv).all(-1).astype(np.float32))       # (T,V,21)
    var = VARIANTS[variant]
    use_pc, use_free = var["pc"] > 0, var["free"] > 0
    with torch.no_grad():
        V0, _ = mano(s, tt(go0), tt(aa0.reshape(T, 45)), tt(b0)[None].expand(T, -1), tt(tr0))
    V0 = V0.cpu().numpy()
    Dep = None
    P = np.zeros((T, Vn, NPT, 3), np.float32)
    Pm = np.zeros((T, Vn, NPT), np.float32)
    if use_pc or use_free:
        Dep = np.zeros((T, Vn, H, W), np.int16)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        rng = np.random.default_rng(0)
        for t in range(T):
            f = int(frames[sel[t]])
            tree = cKDTree(V0[t])
            for k in range(Vn):
                dm = dget(k, f)
                Dep[t, k] = np.minimum(dm, 32767).astype(np.int16)
                if not use_pc:
                    continue
                pc = V0[t] @ Tcw[k][:3, :3].T + Tcw[k][:3, 3]
                if (pc[:, 2] <= 0.05).mean() > 0.5:
                    continue
                q = (pc @ K.T)[:, :2] / np.maximum(pc[:, 2:3], 1e-6)
                lo = np.floor(q.min(0) - 15).astype(int)
                hi = np.ceil(q.max(0) + 15).astype(int)
                x0, y0 = max(lo[0], 0), max(lo[1], 0)
                x1, y1 = min(hi[0], W), min(hi[1], H)
                if x1 - x0 < 4 or y1 - y0 < 4:
                    continue
                ys, xs = np.mgrid[y0:y1, x0:x1]
                z = dm[y0:y1, x0:x1].astype(np.float64) / 1000.0
                ok = z > 0
                if var.get("gtmask"):
                    msk = np.array(Image.open(d / f"cam{k}" / "mask" / f"{f:05d}.png"))[y0:y1, x0:x1]
                    ok &= msk == 2 + si
                if ok.sum() < 10:
                    continue
                xs, ys, z = xs[ok], ys[ok], z[ok]
                pcam = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], 1)
                pw = pcam @ Twc[k][:3, :3].T + Twc[k][:3, 3]
                if not var.get("gtmask"):
                    dist, _ = tree.query(pw, distance_upper_bound=TAU)
                    pw = pw[np.isfinite(dist)]
                if len(pw) < 10:
                    continue
                if len(pw) > NPT:
                    pw = pw[rng.choice(len(pw), NPT, replace=False)]
                P[t, k, :len(pw)] = pw
                Pm[t, k, :len(pw)] = 1.0
    Pt, Pmt = tt(P), tt(Pm)
    Dt = torch.as_tensor(Dep, device=dev) if Dep is not None else None
    # bo ba khung lien tiep cho gia toc
    fr = frames[sel]
    stride = int(frames[1] - frames[0]) if len(frames) > 1 else 1
    acc_ok = tt(((fr[1:-1] - fr[:-2]) == stride) & ((fr[2:] - fr[1:-1]) == stride)) if T >= 3 else None
    go = tt(go0).requires_grad_(True)
    hpv = tt(aa0.reshape(T, 45)).requires_grad_(True)
    tr = tt(tr0).requires_grad_(True)
    bv = tt(b0)[None].clone().requires_grad_(True)
    hp_init, b_init = tt(aa0.reshape(T, 45)), tt(b0)[None]
    opt = torch.optim.Adam([dict(params=[go, hpv], lr=0.01), dict(params=[tr], lr=0.001), dict(params=[bv], lr=0.01)])
    idx = None
    warm = iters // 3
    hist = []
    for it in range(iters):
        opt.zero_grad()
        v, j = mano(s, go, hpv, bv.expand(T, -1), tr)
        # E2d
        pcj = torch.einsum("vab,tjb->tvja", Rcw, j) + tcw[None, :, None]
        z = pcj[..., 2].clamp(min=0.05)
        u = torch.stack([Kt[0, 0] * pcj[..., 0] / z + Kt[0, 2], Kt[1, 1] * pcj[..., 1] / z + Kt[1, 2]], -1)
        e2 = torch.linalg.norm(u - uvt, dim=-1) / S2D
        E2d = (gm(e2) * uvm).sum() / uvm.sum().clamp(min=1)
        Ep = ((hpv - hp_init) ** 2).mean()
        Eb = ((bv - b_init) ** 2).mean()
        L = E2d + W_POSE * Ep + W_BETA * Eb
        Eacc = torch.zeros((), device=dev)
        if acc_ok is not None and acc_ok.sum() > 0:
            ac = torch.linalg.norm(j[2:] - 2 * j[1:-1] + j[:-2], dim=-1) / SACC          # (T-2,21)
            Eacc = (gm(ac).mean(1) * acc_ok).sum() / acc_ok.sum()
            L = L + W_ACC * Eacc
        Epc = Efr = torch.zeros((), device=dev)
        if it >= warm and (use_pc or use_free):
            nrm = mano.normals(s, v.detach())
            todir = torch.nn.functional.normalize(C[None, :, None] - v.detach()[:, None], dim=-1)   # (T,V,778,3)
            facing = (nrm[:, None] * todir).sum(-1)                                                 # (T,V,778)
            if use_pc:
                if idx is None or (it - warm) % 10 == 0:
                    with torch.no_grad():
                        idx = []
                        for k in range(Vn):
                            dd = torch.cdist(Pt[:, k], v.detach())                                  # (T,NPT,778)
                            dd = dd + (facing[:, k] <= 0)[:, None].float() * 1e3
                            idx.append(dd.argmin(-1))
                        idx = torch.stack(idx, 1)                                                   # (T,V,NPT)
                vv = torch.gather(v[:, None].expand(-1, Vn, -1, -1), 2, idx[..., None].expand(-1, -1, -1, 3))
                nn_ = torch.gather(nrm[:, None].expand(-1, Vn, -1, -1), 2, idx[..., None].expand(-1, -1, -1, 3))
                dv = Pt - vv
                rp = (dv * nn_).sum(-1)
                r = torch.sqrt(rp * rp + 0.1 * (dv * dv).sum(-1) + 1e-12) / SPC
                Epc = (gm(r) * Pmt).sum() / Pmt.sum().clamp(min=1)
                L = L + var["pc"] * Epc
            if use_free:
                pv = torch.einsum("vab,tnb->tvna", Rcw, v) + tcw[None, :, None]                   # (T,V,778,3)
                zv = pv[..., 2]
                zc = zv.clamp(min=0.05)
                ui = (Kt[0, 0] * pv[..., 0] / zc + Kt[0, 2]).detach().round().long()
                vi = (Kt[1, 1] * pv[..., 1] / zc + Kt[1, 2]).detach().round().long()
                inside = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (zv > 0.05) & (facing > FACE_FREE)
                ui, vi = ui.clamp(0, W - 1), vi.clamp(0, H - 1)
                tix = torch.arange(T, device=dev)[:, None, None].expand_as(ui)
                kix = torch.arange(Vn, device=dev)[None, :, None].expand_as(ui)
                Dv = Dt[tix, kix, vi, ui].float() / 1000.0
                okf = (inside & (Dv > 0)).float()
                viol = torch.relu(Dv - FREE_M - zv) / SFREE
                Efr = (gm(viol) * okf).sum() / okf.sum().clamp(min=1)
                L = L + var["free"] * Efr
        L.backward()
        opt.step()
        if it % 50 == 0 or it == iters - 1:
            hist.append(dict(it=it, L=float(L), E2d=float(E2d), Epc=float(Epc), Efree=float(Efr), Eacc=float(Eacc),
                             Ep=float(Ep)))
    with torch.no_grad():
        v, j = mano(s, go, hpv, bv.expand(T, -1), tr)
    outJ[sel], outV[sel] = j.cpu().numpy(), v.cpu().numpy()
    return outJ, outV, dict(n=T, hist=hist, beta=bv.detach().cpu().numpy().ravel().round(3).tolist(),
                            n_pts=float(Pm.sum() / max(T, 1)))


# ------------------------------------------------------------------ buoc eval
def procrustes(P, G):
    mp, mg = P.mean(0), G.mean(0)
    X, Y = P - mp, G - mg
    U, S, Vt = np.linalg.svd(X.T @ Y)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Rm = U @ D @ Vt
    sc = (S * np.diag(D)).sum() / (X ** 2).sum()
    return sc * X @ Rm + mg


def score_clip(data, pas, clip, obs, fits):
    z = np.load(data / "clips" / f"{clip}.npz")
    frames = obs["frames"]
    F = len(frames)
    gt = np.full((F, 2, 21, 3), np.nan)
    gv = np.full((F, 2, 778, 3), np.nan)
    for si, s in enumerate(SIDES):
        ok = z[f"{s}_ok"][frames].astype(bool)
        gt[ok, si] = z[f"{s}_j21"][frames][ok]
        gv[ok, si] = z[f"{s}_verts"][frames][ok]
    nvis = (obs["hpx"] >= HAND_PX).sum(2)
    ev = np.isfinite(gt).all((2, 3)) & (nvis >= 2) & ~(under_plane(data, pas, clip, frames) > UNDER_MAX)
    out = dict(ev=ev, nvis=nvis, gt=gt)
    for m, (PJ, PV) in dict(mv=(obs["J"], None), **fits).items():
        e = np.linalg.norm(PJ - gt, axis=-1) * 1000                                  # (F,2,21)
        ok = np.isfinite(PJ).all((2, 3)) & ev
        mpj = np.where(ok, e.mean(2), np.nan)
        wr = np.where(ok, e[..., 0], np.nan)
        pa = np.full((F, 2), np.nan)
        pve = np.full((F, 2), np.nan)
        for fi, si in zip(*np.nonzero(ok)):
            pa[fi, si] = np.linalg.norm(procrustes(PJ[fi, si], gt[fi, si]) - gt[fi, si], axis=1).mean() * 1000
            if PV is not None:
                pve[fi, si] = np.linalg.norm(PV[fi, si] - gv[fi, si], axis=1).mean() * 1000
        out[m] = dict(mpjpe=mpj, wrist=wr, pa=pa, pve=pve, pred=PJ)
    return out


def stats(sc_list, m, sel=None):
    ev = np.concatenate([s["ev"].ravel() if sel is None else (s["ev"] & sel(s)).ravel() for s in sc_list])
    g = lambda k: np.concatenate([s[m][k].ravel() for s in sc_list])[ev]
    mp, wr, pa, pve = g("mpjpe"), g("wrist"), g("pa"), g("pve")
    has = np.isfinite(mp)
    q = lambda x, p: round(float(np.nanpercentile(x, p)), 2) if np.isfinite(x).any() else None
    return dict(n_eval=int(ev.sum()), det=round(float(has.mean()) * 100, 1) if ev.any() else None,
                mpjpe_med=q(mp, 50), mpjpe_p95=q(mp, 95), wrist_med=q(wr, 50), pa_med=q(pa, 50),
                pve_med=q(pve, 50), pve_p95=q(pve, 95), gt50=round(float((mp[has] > 50).mean()) * 100, 2) if has.any() else None)


def paired(sc_list, m, base="mv", B=2000, block=10, seed=0):
    """Hieu MPJPE (m - base) tren cung khung, KTC 95 % bootstrap theo khoi khung lien tiep (tuong quan thoi gian)."""
    blocks = []
    for s in sc_list:
        d = s[m]["mpjpe"] - s[base]["mpjpe"]
        for si in range(2):
            x = d[:, si][s["ev"][:, si]]
            x = x[np.isfinite(x)]
            blocks += [x[i:i + block] for i in range(0, len(x), block)]
    if not blocks:
        return None
    rng = np.random.default_rng(seed)
    allx = np.concatenate(blocks)
    med = []
    for _ in range(B):
        pick = rng.integers(0, len(blocks), len(blocks))
        med.append(np.median(np.concatenate([blocks[i] for i in pick])))
    return dict(med=round(float(np.median(allx)), 3), ci=[round(float(np.percentile(med, 2.5)), 3),
                                                          round(float(np.percentile(med, 97.5)), 3)])


# ------------------------------------------------------------------ chay
def main():
    a = parse()
    data = Path(a.data).expanduser().resolve()
    out = data / "fit_mano" / a.name
    (out / "obs").mkdir(parents=True, exist_ok=True)
    (out / "fit").mkdir(parents=True, exist_ok=True)
    clips = clip_list(a, data)
    variants = [v for v in a.variants.split(",") if v]
    cfg = dict(vars(a), S2D=S2D, SPC=SPC, SFREE=SFREE, SACC=SACC, W_POSE=W_POSE, W_BETA=W_BETA, W_ACC=W_ACC, TAU=TAU,
               NPT=NPT, FREE_M=FREE_M)
    (out / "cfg.json").write_text(json.dumps(cfg, indent=1))
    t_all = time.time()
    if a.stage in ("obs", "all"):
        todo = [c for c in clips if not (out / "obs" / f"{c}.npz").exists()]
        if todo:
            from palm.sim.eval_hand import Detector, MeshReg
            det = Detector(graph=False)
            model = MeshReg("wilor", fp16=True, gpu_crop=True, graph=False)
            for ci, c in enumerate(todo):
                tmp = out / "obs" / f"{c}.part.npz"
                collect(a, data, c, det, model, tmp)
                os.replace(tmp, out / "obs" / f"{c}.npz")
                print(f"[obs {ci + 1}/{len(todo)} {time.time() - t_all:.0f}s] {c}", flush=True)
            del det, model
    if a.stage in ("fit", "all"):
        import torch
        mano = Mano(Path(a.mano_dir) if a.mano_dir else data / "private_mano", "cuda")
        for ci, c in enumerate(clips):
            obs = dict(np.load(out / "obs" / f"{c}.npz"))
            d = data / "render" / a.pas / c
            info = json.loads((d / "cams.json").read_text())
            cache = {}

            def dget(k, f, d=d, info=info, cache=cache):
                if (k, f) not in cache:
                    cache[(k, f)] = depth_mm(d, info, k, f)
                return cache[(k, f)]
            need = [v for v in variants if not (out / "fit" / f"{c}__{v}.npz").exists()]
            if any(VARIANTS[v]["pc"] > 0 or VARIANTS[v]["free"] > 0 for v in need):
                from concurrent.futures import ThreadPoolExecutor
                fr_ = [int(f) for f in obs["frames"][np.isfinite(obs["J"]).all((2, 3)).any(1)]]
                with ThreadPoolExecutor(8) as ex_:
                    for (k_, f_), v_ in zip([(k_, f_) for f_ in fr_ for k_ in range(len(info["cams"]))],
                                          ex_.map(lambda kf: depth_mm(d, info, kf[0], kf[1]),
                                                  [(k_, f_) for f_ in fr_ for k_ in range(len(info["cams"]))])):
                        cache[(k_, f_)] = v_
            for var in variants:
                dst = out / "fit" / f"{c}__{var}.npz"
                if dst.exists():
                    continue
                t1 = time.time()
                J = np.full((len(obs["frames"]), 2, 21, 3), np.nan)
                Vx = np.full((len(obs["frames"]), 2, 778, 3), np.nan)
                infos = {}
                for si, s in enumerate(SIDES):
                    J[:, si], Vx[:, si], infos[s] = fit_side(mano, s, si, obs, d, info, var, a.iters, dget)
                    torch.cuda.empty_cache()
                tmp = out / "fit" / f"{c}__{var}.part.npz"
                np.savez_compressed(tmp, J=J, V=Vx.astype(np.float32), info=json.dumps(infos))
                os.replace(tmp, dst)
                print(f"[fit {ci + 1}/{len(clips)} {var} {time.time() - t1:.1f}s] {c} "
                      f"{json.dumps({s: dict(n=i['n'], pts=i.get('n_pts'), last=i.get('hist', [{}])[-1]) for s, i in infos.items()})}",
                      flush=True)
    if a.stage in ("eval", "all"):
        scs = []
        for c in clips:
            obs = dict(np.load(out / "obs" / f"{c}.npz"))
            fits = {}
            for var in variants:
                p = out / "fit" / f"{c}__{var}.npz"
                if p.exists():
                    z = np.load(p)
                    fits[var] = (z["J"], z["V"])
            sc = score_clip(data, a.pas, c, obs, fits)
            sc["clip"] = c
            scs.append(sc)
        meth = ["mv"] + [v for v in variants if all(v in s for s in scs)]
        summ = dict(clips=clips, methods={})
        spl = {c["clip"]: c.get("split") for c in json.loads(Path(a.clips).read_text())} if a.clips else {}
        groups = {sp: [s for s in scs if spl.get(s["clip"]) == sp] for sp in sorted({v for v in spl.values() if v})}
        for m in meth:
            summ["methods"][m] = dict(all=stats(scs, m),
                                      by_split={sp: stats(g, m) for sp, g in groups.items() if g},
                                      paired_by_split={sp: paired(g, m) for sp, g in groups.items() if g}
                                      if m != "mv" else None,
                                      by_nv={str(k): stats(scs, m, (lambda s, k=k: s["nvis"] == k) if k < 4 else
                                                           (lambda s: s["nvis"] >= 4)) for k in (2, 3, 4)},
                                      by_clip={s["clip"]: stats([s], m) for s in scs},
                                      paired_vs_mv=paired(scs, m) if m != "mv" else None)
        (out / "summary.json").write_text(json.dumps(summ, indent=1))
        for m in meth:
            x = summ["methods"][m]
            print(m, json.dumps(x["all"]), "| 2v", json.dumps(x["by_nv"]["2"]), "| d", x["paired_vs_mv"], flush=True)
            for sp, st in x["by_split"].items():
                print("  ", m, sp, json.dumps(st), "| d", (x["paired_by_split"] or {}).get(sp), flush=True)
    print("XONG", f"{time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
