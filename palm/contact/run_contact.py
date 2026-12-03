"""Giai doan 2 (palm/docs/04): vung cham tung khung, GT va du doan, cho cac doan rig2 (luot B). Moi doan tu tiep tuc.

Be mat:
  gt    : diem mau luoi vat GT (he VAT), dau trong/ngoai bang so vong quan tren luoi thu nho.
  cloud : point cloud TICH LUY cua vat (giai doan 1 dong bang: mask target_id, do sau D435 co nhieu cung seed): cac khung
          tinh dau, 4 camera, phap tuyen TUNG CAMERA (tich cheo lan can trong anh do sau, quay ve camera), bo diem huong
          len sat mat ban, loc cum (mask3d.filter_points, KHONG truyen mat ban), gop voxel tach theo phap tuyen. He = the
          gioi o khung f0; dua tay ve he nay bang chuyen dong du doan Dp(t)^-1 = F(f0) F(t)^-1 (F = fused).
          v2: --more them diem tu cac khung SAU (pose du doan health >= 0.9, vat da di chuyen; bo diem gan tay du doan
          <= 2 cm; chi giu vung khung tinh CHUA thay, co >= 2 khung xac nhan), --mls lam min MLS ben vung (geom.mls),
          --plane khoang cach toi mat phang cuc bo (ops.project).
To hop (tay, be mat, chuyen dong, tham so):
  gt          tay GT,     luoi GT, -,        dinh nghia GT (tau 4 mm, cung)
  pipe        tay du doan, cloud,  du doan,  --pred (tau, tau_g, sigma_u) + --tsm            <- pipeline
  pipe_<ten>  nhu pipe, tham so khac (--extra ten:tau,tau_g,sigma_u[,tsm])
  ph_gtobj    tay du doan, luoi GT, GT,      --pred                          (loi do tay)
  gh_predobj  tay GT,     cloud,  du doan,   --pred                          (loi do vat: pose + be mat)
  gh_cloud    tay GT,     cloud,  GT,        cung                            (chi do be mat: cloud thay luoi)
Lam muot thoi gian (--tsm half, ops.smooth_track) cho moi to hop co tay hoac chuyen dong DU DOAN; khung tin duoc = pose du
doan hop le + health >= --hmin (chi thong tin phia du doan), tinh tren MOI khung co tay du doan, khong chi khung cham.
Cham tren diem mau luoi GT (he vat): heat cloud chuyen sang bang diem cloud gan nhat cung phia phap tuyen <= 5 mm (neo he
vat bang G(f0), nhu ADD-rel). Khung cham: vat trong rig (inrig) va co tay GT cach vat <= 3 cm.
Ra <data>/contact/<name>/<clip>.npz + summary.partial*.jsonl.
Dung (PC, env palm_fp, cwd task_grasp_data):
  v1: python -m palm.contact.run_contact --data ../recordings/task_grasp_data/palm_sim --split dev --name X
        --pred 0.004,0.005,0.005 --extra v0:0.004,0,0
  v2: ... --mls 0.006 --plane --more --pred <tau,tau_g,sigma_u> --tsm <k> --hmin <h>"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

from palm.contact.geom import VOX, mls, outward_faces, sample_mesh, voxel_bin
from palm.contact.ops import NREG, Params, Surface, gaussians, heat, smooth_track, snap
from palm.sim.d435 import d435_noise
from palm.sim.mask3d import filter_points

GTP = Params()
NEAR_M, MAP_M, NBIN = 0.03, 0.005, 100
NSTATIC, NSTEP, JUMP_M, SUPPORT_M = 5, 3, 0.03, 0.003
MORE_STEP, MORE_HEALTH, MORE_MOVE_M, MORE_MOVE_DEG = 5, 0.7, 0.01, 10.0
HAND_EXCL, NEW_M, NEW_FRAMES = 0.02, 0.004, 2
ICP_DMAX, ICP_ROB, ICP_IN = 0.008, 0.002, 0.0025          # ICP: lan can toi da, thang Cauchy, nguong diem khop
ACC_MED, ACC_FRAC, ACC_MIN, ACC_DT, ACC_DR = 0.002, 0.7, 300, 0.015, 8.0   # nhan khung: trung vi |phan du|, ti le khop,
#   so diem chong lan, do doi ICP tai TRONG TAM diem (m), goc ICP (do). Chinh tren dev (2 doan, chan doan bang GT): khung
#   tot dR <= 7 do; khung xau (mask sai, pose coc lat quanh truc) dR 11-38 do
LINK_V, LINK_M = 0.002, 0.0035                           # diem moi phai noi toi cloud tinh: lien thong tren voxel 2 mm
#   (tam voxel cach <= 3.5 mm) cua cloud tinh + TOAN BO diem cac khung da nhan (ca phan da thay, de bac qua dai NEW_M)
MLS_MODEL = 0.006                                         # mo hinh ICP = cloud tinh lam min MLS 6 mm
V1_COMBOS = ["gt", "pipe_v0", "pipe_v1", "ph_gtobj", "gh_predobj", "gh_cloud"]   # dev_v1 (truoc v2)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--clips", default="clips_rig2_d3.json")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--name", required=True)
    ap.add_argument("--pass", dest="pas", default="B_rig2")
    ap.add_argument("--obj_run", default="B_rig2_recon_pred_s2")
    ap.add_argument("--fit", default="fit_mano/rig2_v1")
    ap.add_argument("--tid", default="target_id/B_rig2_m3")
    ap.add_argument("--only", default="", help="chi cac doan nay (phay)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: chi lam doan thu j voi j %% n == i; checkpoint rieng moi phan")
    ap.add_argument("--mls", type=float, default=0.0, help="ban kinh MLS (m), 0 = tat (v1)")
    ap.add_argument("--plane", action="store_true", help="khoang cach toi mat phang cuc bo (v2)")
    ap.add_argument("--more", action="store_true", help="them diem tu cac khung sau (v2)")
    ap.add_argument("--pred", default="0.004,0.005,0.005", help="tau,tau_g,sigma_u cua pipeline")
    ap.add_argument("--extra", default="", help="to hop pipe phu: ten:tau,tau_g,sigma_u[,tsm];...")
    ap.add_argument("--tsm", type=int, default=0, help="lam muot thoi gian: nua cua so (khung), 0 = tat")
    ap.add_argument("--hmin", type=float, default=0.0, help="khung tin duoc khi lam muot: health du doan >= hmin")
    return ap.parse_args(argv)


def make_combos(a) -> dict:
    """ten -> (tay g/p, be mat gt/cloud, chuyen dong None/g/p, Params, tsm)."""
    pr = Params(*[float(x) for x in a.pred.split(",")])
    C = {"gt": ("g", "gt", None, GTP, 0), "pipe": ("p", "cloud", "p", pr, a.tsm)}
    for spec in [s for s in a.extra.split(";") if s.strip()]:
        nm, vals = spec.split(":")
        v = [float(x) for x in vals.split(",")]
        C[f"pipe_{nm}"] = ("p", "cloud", "p", Params(*v[:3]), int(v[3]) if len(v) > 3 else a.tsm)
    C["ph_gtobj"] = ("p", "gt", None, pr, a.tsm)
    C["gh_predobj"] = ("g", "cloud", "p", pr, a.tsm)
    C["gh_cloud"] = ("g", "cloud", "g", GTP, 0)
    return C


def main_key(names) -> str:
    return "pipe" if "pipe" in names else "pipe_v1"


def partial_files(out: Path) -> list[Path]:
    return sorted(out.glob("summary.partial*.jsonl"))


def read_partial(out: Path) -> tuple[dict | None, dict]:
    """-> (cfg, {clip: ban ghi}) gop tu moi file checkpoint (moi phan mot file)."""
    cfg, recs = None, {}
    for p in partial_files(out):
        lines = p.read_text().splitlines()
        if not lines:
            continue
        c = json.loads(lines[0])["cfg"]
        if cfg is not None and c != cfg:
            raise SystemExit(f"cfg khac nhau giua cac file checkpoint trong {out}")
        cfg = c
        for ln in lines[1:]:
            if ln.strip():
                r = json.loads(ln); recs[r["clip"]] = r
    return cfg, recs


def combo_names(cfg: dict | None) -> list[str]:
    return list(cfg["combos"]) if cfg and "combos" in cfg else V1_COMBOS


def gt_mesh(D: Path, meta: dict) -> trimesh.Trimesh:
    p = D / "assets" / "hot3d" / meta["mesh"] if meta["dataset"] == "hot3d" else D / "meshes" / meta["mesh"]
    m = trimesh.load(p, force="mesh", process=False)
    m = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=True)     # gop dinh trung (duong noi UV)
    return m


def coarse(m: trimesh.Trimesh, faces: int = 6000):
    if len(m.faces) <= faces:
        return np.asarray(m.vertices), np.asarray(m.faces)
    import open3d as o3d
    o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces))
    o = o.simplify_quadric_decimation(faces)
    return np.asarray(o.vertices), np.asarray(o.triangles)


def xf(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def load_clip(D: Path, a, c: dict):
    clip = c["clip"]
    info = json.loads((D / "render" / a.pas / clip / "cams.json").read_text())
    E = np.load(D / "eval_obj" / a.obj_run / f"{clip}.npz")
    F, G, inrig = E["fused"], E["gt"], E["inrig"]
    health = np.nan_to_num(E["health"], nan=0.0)
    z = np.load(D / "clips" / f"{clip}.npz")
    Vp = np.load(D / a.fit / "fit" / f"{clip}__pc.npz")["V"]
    n = min(len(G), len(z["left_verts"]), len(Vp))
    validF = np.isfinite(F).all((1, 2))
    f0 = int(np.flatnonzero(validF)[0]) if validF.any() else 0
    Vg = np.stack([z["left_verts"][:n], z["right_verts"][:n]], 1).astype(float)
    okg = np.stack([z["left_ok"][:n], z["right_ok"][:n]], 1)
    Fh = []
    for h, side in enumerate(("left", "right")):
        f_ok = np.flatnonzero(okg[:, h])
        Fh.append(outward_faces(Vg[f_ok[0], h], z[f"faces_{side}"]) if len(f_ok) else z[f"faces_{side}"])
    Vp = Vp[:n].astype(float)
    okp = np.isfinite(Vp).all((2, 3))
    return SimpleNamespace(clip=clip, info=info, F=F, G=G, inrig=inrig, health=health, n=n, validF=validF, f0=f0,
                           Vg=Vg, okg=okg, Fh=Fh, Vp=Vp, okp=okp)


def masks_of(D: Path, a, clip: str):
    tz = np.load(D / a.tid / f"{clip}.npz")
    return tz["masks"], int(tz["shape"][-1])


def cam_points(D: Path, a, L, masks, W: int, f: int):
    """Diem vat o khung f (he the gioi khung f) tu 4 camera: mask giai doan 1, do sau D435 co nhieu (cung seed), phap
    tuyen TUNG CAMERA. -> P, N, V (chi so camera)."""
    info = L.info
    K = np.array(info["K"]); fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    M = np.unpackbits(masks[f], axis=-1)[..., :W].astype(bool)
    Ps, Ns, Vs = [], [], []
    s = NSTEP
    for k, cm in enumerate(info["cams"]):
        Twc = np.array(cm["T_world_cam"])
        dep = np.array(Image.open(D / "render" / a.pas / L.clip / f"cam{k}" / "depth" / f"{f:05d}.png"))
        dep = d435_noise(dep, seed=(int(info["seed"]) * 7919 + k * 104729 + f) % (2 ** 32)).astype(np.float32) / 1000
        H_, W_ = dep.shape
        u, v = np.meshgrid(np.arange(W_), np.arange(H_))
        X = np.stack([(u - cx) * dep / fx, (v - cy) * dep / fy, dep], -1)
        dx = np.zeros_like(X); dy = np.zeros_like(X)
        dx[:, s:-s] = X[:, 2 * s:] - X[:, :-2 * s]
        dy[s:-s] = X[2 * s:] - X[:-2 * s]
        n = np.cross(dx, dy)
        nn = np.linalg.norm(n, axis=-1, keepdims=True)
        n = n / np.maximum(nn, 1e-12)
        n = np.where((n * X).sum(-1, keepdims=True) > 0, -n, n)             # quay ve phia camera
        ok = dep > 0
        okn = np.zeros_like(ok)
        okn[s:-s, s:-s] = (ok[s:-s, s:-s] & ok[s:-s, 2 * s:] & ok[s:-s, :-2 * s] & ok[2 * s:, s:-s] & ok[:-2 * s, s:-s]
                           & (np.abs(dep[s:-s, 2 * s:] - dep[s:-s, :-2 * s]) <= JUMP_M)
                           & (np.abs(dep[2 * s:, s:-s] - dep[:-2 * s, s:-s]) <= JUMP_M))
        sel = M[k] & okn & (nn[..., 0] > 0)
        if sel.sum() < 50:
            continue
        Ps.append(X[sel] @ Twc[:3, :3].T + Twc[:3, 3]); Ns.append(n[sel] @ Twc[:3, :3].T); Vs.append(np.full(sel.sum(), k))
    if not Ps:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
    return np.concatenate(Ps), np.concatenate(Ns), np.concatenate(Vs)


def clean(P, N, V, z_support: float):
    """Bo diem huong len sat mat ban + loc cum (mask3d.filter_points, khong truyen mat ban). -> P, N, so bo (ban, cum)."""
    if len(P) == 0:
        return P, N, 0, 0
    drop = (N[:, 2] > 0.8) & (P[:, 2] < z_support + SUPPORT_M)
    P, N, V = P[~drop], N[~drop], V[~drop]
    if len(P) == 0:
        return P, N, int(drop.sum()), 0
    keep = filter_points(P, V)
    return P[keep], N[keep], int(drop.sum()), int((~keep).sum())


def static_points(D: Path, a, L, masks, W):
    frames = list(range(NSTATIC)) if L.info["meta"].get("pre_static", False) else [0]
    Ps, Ns, Vs = [], [], []
    for f in frames:
        P, N, V = cam_points(D, a, L, masks, W, f)
        Ps.append(P); Ns.append(N); Vs.append(V)
    P, N, V = np.concatenate(Ps), np.concatenate(Ns), np.concatenate(Vs)
    n_raw = len(P)
    P, N, nsup, nclu = clean(P, N, V, float(L.info["z_support"]))
    return P, N, dict(n_raw=int(n_raw), n_support_drop=nsup, n_cluster_drop=nclu)


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def rotvec(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def icp_p2pl(P, N, tree, Pm, Nm, iters: int = 20):
    """ICP diem-mat phang ben vung (Cauchy ICP_ROB) cua (P, N) vao mo hinh (Pm, Nm) (cay tree), cung phia phap tuyen,
    lan can <= ICP_DMAX. -> T (4x4, ap len P), thong ke cuoi (so diem chong lan, trung vi |phan du|, ti le |r| <= ICP_IN)."""
    T = np.eye(4)
    st = dict(n_ov=0, med=np.inf, frac=0.0)
    conv = False
    for it in range(iters + 1):
        X, Xn = xf(T, P), N @ T[:3, :3].T
        d, i = tree.query(X, distance_upper_bound=ICP_DMAX)
        ok = np.isfinite(d)
        i = np.where(ok, i, 0)
        ok &= (Xn * Nm[i]).sum(1) > 0.5
        if ok.sum() < 30:
            return T, st
        x, q, nq = X[ok], Pm[i[ok]], Nm[i[ok]]
        r = ((x - q) * nq).sum(1)
        st = dict(n_ov=int(ok.sum()), med=float(np.median(np.abs(r))), frac=float((np.abs(r) <= ICP_IN).mean()))
        if it == iters or conv:
            break
        c = x.mean(0)
        A = np.c_[np.cross(x - c, nq), nq]
        w = 1.0 / (1.0 + (r / ICP_ROB) ** 2)
        dx = -np.linalg.solve((A * w[:, None]).T @ A + 1e-9 * np.eye(6), (A * w[:, None]).T @ r)
        R = rotvec(dx[:3])
        Tin = np.eye(4); Tin[:3, :3] = R; Tin[:3, 3] = c - R @ c + dx[3:]
        T = Tin @ T
        conv = np.linalg.norm(dx[:3]) < 1e-5 and np.linalg.norm(dx[3:]) < 1e-6
    return T, st


def later_points(D: Path, a, L, masks, W, Ps, Ns, model=None):
    """Diem tu cac khung SAU, dua ve he the gioi khung f0 (chi thong tin phia du doan):
    khung t >= NSTATIC, buoc MORE_STEP, pose du doan hop le, health >= MORE_HEALTH, vat da di chuyen (> 1 cm hoac > 10 do
    so voi f0); bo diem cach tay du doan <= HAND_EXCL; dat bang pose du doan F(f0) F(t)^-1 roi TINH CHINH bang ICP diem-mat
    phang vao mo hinh dang tich luy (cloud tinh + khung da nhan); NHAN khung neu phan chong lan khop (trung vi |phan du|
    <= ACC_MED, ti le khop >= ACC_FRAC, >= ACC_MIN diem) va hieu chinh ICP nho (<= ACC_DT, ACC_DR). Chi giu diem khong co
    diem mo hinh cung phia trong NEW_M (vung CHUA thay), vung 4 mm co >= NEW_FRAMES khung xac nhan, va NOI (chuoi
    <= LINK_M) toi cloud tinh. -> P, N (he the gioi f0), thong tin."""
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    F, f0 = L.F, L.f0
    if len(Ps) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), dict(more_frames=0, more_acc=0, more_new=0, more_kept=0)
    Pm_s, Nm_s = model if model is not None else assemble(Ps, Ns, MLS_MODEL)   # mo hinh ICP: cloud tinh da lam min
    Pm, Nm = Pm_s, Nm_s
    tree = cKDTree(Pm)
    out_P, out_N, out_f, all_P = [], [], [], []
    tried = acc = 0
    for t in range(max(NSTATIC, f0 + 1), L.n, MORE_STEP):
        if not L.validF[t] or L.health[t] < MORE_HEALTH:
            continue
        T = F[f0] @ np.linalg.inv(F[t])
        if np.linalg.norm(T[:3, 3]) < MORE_MOVE_M and rot_deg(T[:3, :3]) < MORE_MOVE_DEG:
            continue
        P, N, V = cam_points(D, a, L, masks, W, t)
        P, N, _, _ = clean(P, N, V, float(L.info["z_support"]))
        hv = L.Vp[t][L.okp[t]].reshape(-1, 3)
        if len(hv) and len(P):
            far = cKDTree(hv).query(P, distance_upper_bound=HAND_EXCL)[0] > HAND_EXCL
            P, N = P[far], N[far]
        if len(P) < ACC_MIN:
            continue
        tried += 1
        P, N = xf(T, P), N @ T[:3, :3].T
        Ti, s = icp_p2pl(P, N, tree, Pm, Nm)
        cg = P.mean(0)
        if not (s["n_ov"] >= ACC_MIN and s["med"] <= ACC_MED and s["frac"] >= ACC_FRAC
                and np.linalg.norm(xf(Ti, cg[None])[0] - cg) <= ACC_DT and rot_deg(Ti[:3, :3]) <= ACC_DR):
            continue
        acc += 1
        P, N = xf(Ti, P), N @ Ti[:3, :3].T
        all_P.append(P)
        d, i = tree.query(P, k=8, distance_upper_bound=NEW_M)
        fin = np.isfinite(d)
        ic = np.where(fin, i, 0)
        seen = (fin & ((Nm[ic] * N[:, None, :]).sum(-1) > 0.5)).any(1)
        P, N = P[~seen], N[~seen]
        if len(P) == 0:
            continue
        out_P.append(P); out_N.append(N); out_f.append(np.full(len(P), t))
        Pm, Nm = np.concatenate([Pm, P]), np.concatenate([Nm, N])           # mo hinh lon dan (khung sau khop ca vung moi)
        tree = cKDTree(Pm)
    info = dict(more_frames=tried, more_acc=acc, more_new=0, more_kept=0)
    if not out_P:
        return np.zeros((0, 3)), np.zeros((0, 3)), info
    P, N, fid = np.concatenate(out_P), np.concatenate(out_N), np.concatenate(out_f)
    key = np.floor(P / NEW_M).astype(np.int64)
    _, kinv = np.unique(key, axis=0, return_inverse=True)
    kinv = kinv.ravel()
    kf = np.unique(np.c_[kinv, fid], axis=0)
    nfr = np.bincount(kf[:, 0], minlength=int(kinv.max()) + 1)
    keep = nfr[kinv] >= NEW_FRAMES
    P, N = P[keep], N[keep]
    if len(P):                                                            # noi toi cloud tinh (thanh phan lien thong)
        Q = np.concatenate([Pm_s] + all_P + [P])
        _, vinv = np.unique(np.floor(Q / LINK_V).astype(np.int64), axis=0, return_inverse=True)
        vinv = vinv.ravel()
        nv = int(vinv.max()) + 1
        C = np.stack([np.bincount(vinv, Q[:, k], nv) for k in range(3)], 1) / np.bincount(vinv, minlength=nv)[:, None]
        pr = cKDTree(C).query_pairs(LINK_M, output_type="ndarray")
        G = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(nv, nv))
        _, lab = connected_components(G, directed=False)
        ok_lab = np.zeros(lab.max() + 1, bool); ok_lab[lab[vinv[:len(Pm_s)]]] = True
        conn = ok_lab[lab[vinv[len(Q) - len(P):]]]
        P, N = P[conn], N[conn]
    info.update(more_new=int(len(fid)), more_kept=int(len(P)))
    return P, N, info


def assemble(P, N, mls_r: float):
    P, N, _ = voxel_bin(P, N, VOX)
    if mls_r > 0:
        P, N = mls(P, N, mls_r)
    return P, N


def cloud_quality(cP, cN, A0, gP, gN) -> dict:
    """CHAN DOAN (dung GT): khoang cach co dau diem cloud toi mat vat GT (+ ngoai), sai so phap tuyen."""
    if len(cP) == 0:
        return {}
    cO, cNO = xf(A0, cP), cN @ A0[:3, :3].T
    d, i = cKDTree(gP).query(cO)
    sd = ((cO - gP[i]) * gN[i]).sum(1)
    near = d < 0.003
    ang = np.degrees(np.arccos(np.clip((cNO[near] * gN[i[near]]).sum(1), -1, 1)))
    return dict(out2=round(float((sd > 0.002).mean()) * 100, 2), out4=round(float((sd > 0.004).mean()) * 100, 2),
                in4=round(float((sd < -0.004).mean()) * 100, 2), absmed_mm=round(float(np.median(np.abs(sd))) * 1000, 2),
                nerr_med=round(float(np.median(ang)), 1) if len(ang) else None)


def build_cloud(D: Path, a, L):
    masks, W = masks_of(D, a, L.clip)
    Ps, Ns, ci = static_points(D, a, L, masks, W)
    if a.more:
        Pm, Nm, mi = later_points(D, a, L, masks, W, Ps, Ns, model=assemble(Ps, Ns, MLS_MODEL))
        ci.update(mi)
        Ps, Ns = np.concatenate([Ps, Pm]), np.concatenate([Ns, Nm])
    P, N = assemble(Ps, Ns, a.mls)
    ci["n"] = len(P)
    return P, N, ci


def coverage_map(cP, cN, A0, gP, gN):
    mapg = np.full(len(gP), -1, np.int64)
    if len(cP) == 0:
        return mapg
    cO, cNO = xf(A0, cP), cN @ A0[:3, :3].T
    d, i = cKDTree(cO).query(gP, k=8, distance_upper_bound=MAP_M)
    fin = np.isfinite(d)
    ic = np.where(fin, i, 0)
    okm = fin & ((cNO[ic] * gN[:, None, :]).sum(-1) > 0.5)
    has = okm.any(1)
    mapg[has] = ic[np.flatnonzero(has), np.argmax(okm[has], axis=1)]
    return mapg


def eval_frames(L, gtree):
    """Khung cham (dinh nghia danh gia, dung GT): vat trong rig va co tay GT cach vat <= 3 cm."""
    ev = np.zeros(L.n, bool)
    for t in range(L.n):
        Ginv = np.linalg.inv(L.G[t])
        near = [L.okg[t, h] and gtree.query(xf(Ginv, L.Vg[t, h][::7]))[0].min() <= NEAR_M for h in range(2)]
        ev[t] = bool(L.inrig[t] and any(near))
    return ev


def sparse(H, thr=0.01):
    i = np.flatnonzero(H > thr)
    return i.astype(np.int32), H[i].astype(np.float16)


def run_clip(D: Path, a, c: dict, ok_id: bool | None, out: Path, region: np.ndarray, combos: dict) -> dict:
    t0 = time.time()
    L = load_clip(D, a, c)
    n, F, G, f0, validF = L.n, L.F, L.G, L.f0, L.validF
    mesh = gt_mesh(D, L.info["meta"])
    gP, gN = sample_mesh(mesh)
    sg = Surface(gP, gN, wind=coarse(mesh))
    cP, cN, cinfo = build_cloud(D, a, L)
    sc = Surface(cP, cN, plane=a.plane) if len(cP) > 100 else None
    A0 = np.linalg.inv(G[f0])                                            # the gioi khung f0 -> he vat (chi de cham)
    if sc is not None:
        cinfo.update(cloud_quality(cP, cN, A0, gP, gN))
    mapg = coverage_map(cP, cN, A0, gP, gN) if sc is not None else np.full(len(gP), -1, np.int64)
    ev = eval_frames(L, sg.tree)
    hev = L.okg & ev[:, None]
    Ginv = [np.linalg.inv(G[t]) for t in range(n)]
    Dp = [F[f0] @ np.linalg.inv(F[t]) if validF[t] else None for t in range(n)]
    Dg = [G[f0] @ Ginv[t] for t in range(n)]
    usep = validF[:n] & (L.health[:n] >= a.hmin)                         # khung tin duoc (phia du doan) khi lam muot
    hand_gt = np.full((n, 2, 778, 3), np.nan, np.float16); hand_pr = np.full((n, 2, 778, 3), np.nan, np.float16)
    for t in range(n):
        for h in range(2):
            if L.okg[t, h]:
                hand_gt[t, h] = xf(Ginv[t], L.Vg[t, h])
            if L.okp[t, h] and Dp[t] is not None:
                hand_pr[t, h] = xf(A0 @ Dp[t], L.Vp[t, h])
    # luot 1: Gaussian tung khung (be mat cua to hop: luoi GT he vat / cloud he the gioi f0)
    raw = {}
    for k, (hs, srf, mot, prm, tsm) in combos.items():
        S = sg if srf == "gt" else sc
        r = dict(p=np.zeros((n, 2, NREG)), c=np.full((n, 2, NREG, 3), np.nan), nr=np.full((n, 2, NREG, 3), np.nan),
                 sig=np.full((n, 2, NREG), np.nan), pen=np.zeros((n, 2, NREG)), ci=np.full((n, 2, NREG), -1, np.int64),
                 use=np.zeros((n, 2), bool))
        raw[k] = r
        if S is None:
            continue
        for t in range(n):
            if tsm == 0 and not ev[t]:
                continue                                                  # khong lam muot: chi can khung cham
            for h in range(2):
                avail = L.okg[t, h] if hs == "g" else L.okp[t, h]
                if not avail or (tsm == 0 and not hev[t, h]):
                    continue
                V = L.Vg[t, h] if hs == "g" else L.Vp[t, h]
                if srf == "gt":
                    H = xf(Ginv[t], V)
                else:
                    T_ = Dg[t] if mot == "g" else Dp[t]
                    if T_ is None:
                        continue
                    H = xf(T_, V)
                g = gaussians(S, H, L.Fh[h], region, prm)
                r["p"][t, h], r["c"][t, h], r["nr"][t, h] = g["p"], g["c"], g["n"]
                r["sig"][t, h], r["pen"][t, h], r["ci"][t, h] = g["sig"], g["pen"], g["ci"]
                r["use"][t, h] = (usep[t] if mot == "p" else True)
    # luot 2: lam muot thoi gian (he gan vat: luoi GT = he vat, cloud = the gioi f0 gan vat) roi bam tam lai len be mat
    for k, (hs, srf, mot, prm, tsm) in combos.items():
        S = sg if srf == "gt" else sc
        if tsm <= 0 or S is None:
            continue
        r = raw[k]
        for h in range(2):
            x = np.concatenate([r["c"][:, h], r["nr"][:, h], r["sig"][:, h, :, None]], -1)      # (n, 6, 7)
            ps, xs = smooth_track(r["p"][:, h], x, r["use"][:, h], tsm)
            for t in np.flatnonzero(hev[:, h]):
                for q in range(NREG):
                    if ps[t, q] >= 0.05 and np.isfinite(xs[t, q]).all():
                        nb = xs[t, q, 3:6] / max(np.linalg.norm(xs[t, q, 3:6]), 1e-12)
                        ci = snap(S, xs[t, q, :3], nb)
                        r["ci"][t, h, q], r["c"][t, h, q], r["sig"][t, h, q] = ci, S.P[ci], xs[t, q, 6]
                    elif ps[t, q] < 0.05:
                        r["ci"][t, h, q] = -1
            r["p"][:, h] = ps
    # luot 3: heat + so do tren khung cham
    res = {k: dict(p=np.zeros((n, 2, NREG), np.float32), c=np.full((n, 2, NREG, 3), np.nan, np.float32),
                   sig=np.full((n, 2, NREG), np.nan, np.float32), pen=np.zeros((n, 2, NREG), np.float32),
                   ci=np.full((n, 2, NREG), -1, np.int32), siou=np.full(n, np.nan, np.float32),
                   hpos=np.zeros(NBIN, np.int64), hneg=np.zeros(NBIN, np.int64)) for k in combos}
    mk = main_key(combos)
    spl = {"gt": [], mk: []}
    EMPTY = (np.zeros(0, np.int32), np.zeros(0, np.float16))
    for t in range(n):
        if not ev[t]:
            for k in spl:
                spl[k].append(EMPTY)
            continue
        heats = {}
        for k, (hs, srf, mot, prm, tsm) in combos.items():
            S = sg if srf == "gt" else sc
            r, o = raw[k], res[k]
            gl = []
            for h in range(2):
                if not hev[t, h]:
                    continue
                o["p"][t, h], o["sig"][t, h], o["pen"][t, h], o["ci"][t, h] = r["p"][t, h], r["sig"][t, h], r["pen"][t, h], r["ci"][t, h]
                o["c"][t, h] = r["c"][t, h] if srf == "gt" else xf(A0, r["c"][t, h])
                gl.append(dict(p=r["p"][t, h], ci=r["ci"][t, h], sig=r["sig"][t, h]))
            if S is None:
                Hs = None
            else:
                Hs = heat(S, gl) if gl else np.zeros(len(S.P))
            if srf == "gt":
                heats[k] = Hs
            else:
                heats[k] = np.where(mapg >= 0, Hs[np.maximum(mapg, 0)], 0.0) if Hs is not None else np.zeros(len(gP))
            if k == mk:
                spl[k].append(sparse(Hs) if Hs is not None else EMPTY)
        Hg = heats["gt"]
        spl["gt"].append(sparse(Hg))
        for k in combos:
            if k == "gt":
                continue
            Hp = heats[k]
            if Hg.sum() > 0:
                res[k]["siou"][t] = np.minimum(Hp, Hg).sum() / max(np.maximum(Hp, Hg).sum(), 1e-9)
            roi = (Hg > 0.01) | (Hp > 0.01)
            if roi.any():
                b = np.minimum((Hp[roi] * NBIN).astype(int), NBIN - 1)
                lab = Hg[roi] >= 0.5
                res[k]["hpos"] += np.bincount(b[lab], minlength=NBIN); res[k]["hneg"] += np.bincount(b[~lab], minlength=NBIN)
    arr = dict(gt_P=gP.astype(np.float32), gt_N=gN.astype(np.float16), cl_P=cP.astype(np.float32), cl_N=cN.astype(np.float16),
               A0=A0, map_g2c=mapg.astype(np.int32), faces_l=L.Fh[0], faces_r=L.Fh[1], hand_gt=hand_gt, hand_pr=hand_pr,
               ev=ev, hev=hev, f0=f0, health=L.health[:n].astype(np.float32))
    for k, r in res.items():
        for q, v in r.items():
            arr[f"{k}_{q}"] = v
    for k, lst in spl.items():
        assert len(lst) == n, (k, len(lst), n)
        arr[f"heat_{k}_idx"] = np.concatenate([x[0] for x in lst])
        arr[f"heat_{k}_val"] = np.concatenate([x[1] for x in lst])
        arr[f"heat_{k}_off"] = np.r_[0, np.cumsum([len(x[0]) for x in lst])].astype(np.int64)
    tmp = out / f"{L.clip}.tmp.npz"
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, out / f"{L.clip}.npz")
    pv = res[mk]["p"][hev] >= 0.5; gv = res["gt"]["p"][hev] >= 0.5
    return dict(clip=L.clip, obj=c["obj_name"], split=c["split"], ok_id=ok_id, n=int(n), n_ev=int(ev.sum()),
                gt_pos=int(gv.sum()), v1_tp=int((pv & gv).sum()), v1_fp=int((pv & ~gv).sum()), v1_fn=int((~pv & gv).sum()),
                cloud=cinfo, n_gt_pts=len(gP), sec=round(time.time() - t0, 1))


def load_ids(D: Path, a) -> dict:
    tid = {}
    for ln in (D / a.tid / "summary.partial.jsonl").read_text().splitlines():
        if '"clip"' in ln:
            r = json.loads(ln); tid[r["clip"]] = bool(r.get("correct"))
    return tid


def select_clips(D: Path, a) -> list[dict]:
    cl = [c for c in json.loads((D / a.clips).read_text()) if a.split in ("all", c.get("split"))]
    if a.only:
        keep = set(a.only.split(","))
        cl = [c for c in cl if c["clip"] in keep]
    if a.limit:
        cl = cl[: a.limit]
    si, sn = (int(x) for x in a.shard.split("/"))
    return [c for j, c in enumerate(cl) if j % sn == si]


def main():
    a = parse()
    D = Path(a.data).resolve()
    combos = make_combos(a)
    cl = select_clips(D, a)
    tid = load_ids(D, a)
    region = np.load(D / "private_mano" / "mano_regions.npz")["region"].astype(np.int64)
    si, sn = (int(x) for x in a.shard.split("/"))
    out = D / "contact" / a.name
    out.mkdir(parents=True, exist_ok=True)
    part = out / ("summary.partial.jsonl" if sn == 1 else f"summary.partial.s{si}of{sn}.jsonl")
    cfg = dict(pas=a.pas, obj_run=a.obj_run, fit=a.fit, tid=a.tid, gt=vars(GTP), near=NEAR_M, map=MAP_M,
               nstatic=NSTATIC, nstep=NSTEP, jump=JUMP_M, support=SUPPORT_M, mls=a.mls, plane=a.plane, more=a.more,
               more_cfg=[MORE_STEP, MORE_HEALTH, MORE_MOVE_M, MORE_MOVE_DEG, HAND_EXCL, NEW_M, NEW_FRAMES],
               hmin=a.hmin, combos={k: [v[0], v[1], v[2], vars(v[3]), v[4]] for k, v in combos.items()})
    old, recs = read_partial(out)
    if old is not None and old != json.loads(json.dumps(cfg)):
        raise SystemExit(f"cfg khac lan truoc trong {out}: dung --name moi")
    done = set(recs)
    if not part.exists():
        part.write_text(json.dumps(dict(cfg=cfg)) + "\n")
    t_all = time.time()
    for i, c in enumerate(cl):
        if c["clip"] in done:
            continue
        rec = run_clip(D, a, c, tid.get(c["clip"]), out, region, combos)
        with part.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{i + 1}/{len(cl)} {time.time() - t_all:.0f}s] {json.dumps(rec)}", flush=True)
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
