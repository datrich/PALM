"""Dau vao cho mo hinh sinh truong cham (dac ta: task_grasp_data/dau_vao_mo_hinh.md), moi DOAN CAM cua (chuoi, vat).

He G cua mot doan: goc = khoi tam vat (GT, vat dac deu) o khung bat dau cam t0, truc z nguoc trong luc, truc gan voi vat
theo pose luc t0. Huong quanh z tuy y: khi huan luyen xoay ngau nhien bang rotate_z. Moi doan xuat:
  (1) mat na diem nhin thay tu camera ego cua dataset (khung truoc khi cam) + N_VIRT camera ao kieu D435, tinh bang
      z-buffer cac dia (surfel) dat theo phap tuyen tren point cloud mesh, khong can mesh;
  (4) khoi tam uoc luong tu phan nhin thay theo COM_EST -> sai so so voi khoi tam GT;
  (5) mat do cuc bo luc t0 (lan nam yen gan nhat cua vat, build.rest_support), diem thap nhat cua vat, co dang ty;
  (7) TWS trong he G: mau wrench tren don vi khoi luong o cac khung dung cua doan + huong trong luc moi khung;
  nhan: truong cham cua tay theo diem (tay trai / phai x ngon cai / ngon khac / long ban tay), trung binh tren moi
      khung cam cua doan (y) va chi tren khung danh gia GWS kha thi (y_cert);
  (6) truong vung tac dong (act) neu du lieu xuat co oo_splats (export_tws.py tu 15/11/2026).

    python -m tws.inputs --workers 12      (chay trong task_grasp_data/)
-> recordings/task_grasp_data/tws/inputs/<dataset>/<key>__<vat>__<doan>.npz, inputs/episodes.csv
   Checkpoint inputs/episodes.partial.jsonl: bi ngat thi chay lai DUNG lenh cu (--fresh: lam lai tu dau).
   Doc: load(path) -> dict trong he G; rotate_z / shift_origin / noisy_view de augment.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # Windows: nhieu tien trinh x luong OpenBLAS -> het bo nho
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import ConvexHull, cKDTree  # noqa: E402

from tws import build as B  # noqa: E402
from tws import wrench as W  # noqa: E402

OUT = B.ROOT / "inputs"
# --subset 1tay: moi khoang MOT TAY cua tws/one_hand_v2.py (events.csv) la mot doan; nhan y (N, 3) chi tu tay dang cam
SUBSET_OUT = {"all": OUT, "1tay": B.ROOT / "inputs_1tay"}
_EV = None
MERGE_S, MIN_HELD_S, PRE_S = 0.2, 0.5, 0.5     # gop khe cam <= 0.2 s; doan can >= 0.5 s khung dung; ego: 0.5 s truoc t0
N_VIRT = 4
D435_K = np.array([[447.0, 0.0, 424.0], [0.0, 447.0, 240.0], [0.0, 0.0, 1.0]])   # 848 x 480, f nhu pcd.D435
D435_WH = (848, 480)
D435 = dict(baseline_m=0.050, focal_px=447.0, subpix=0.08, depth_unit_m=0.001, graze_lo=0.1, graze_hi=0.3)
VIRT_DIST, VIRT_ELEV = (0.45, 0.80), (25.0, 65.0)   # khoang cach toi khoi tam (m), goc nang tren mat ngang (do)
Z_MIN, DISK, GRAZE, TOL_MIN, TOL_R = 0.10, 1.0, 0.15, 0.001, 0.3
TABLE_EPS = 0.003                              # diem thap hon mat do + 3 mm: ban che
GATE = 0.1                                     # = contactsim.splats.GATE (phap tuyen cung phia)
GROUP = np.array([0, 1, 1, 1, 1, 2, -1])       # ngon (0 cai .. 4 ut, 5 long ban tay, 6 vat-vat) -> nhom
GROUPS = ("thumb", "fingers", "palm")
COM_EST = ("mean", "hull", "extrude")
TWS_VARIANT = W.VARIANTS.index(("full", "patch"))
_CACHE: dict = {}


# ------------------------------------------------------------------ he toa do
def up_to_z(up) -> np.ndarray:
    """Phep quay dua huong len cua the gioi ve +z (Rodrigues)."""
    u = np.asarray(up, np.float64)
    u = u / np.linalg.norm(u)
    v, c = np.cross(u, [0.0, 0.0, 1.0]), float(u[2])
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    V = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + V + V @ V / (1.0 + c)


def world_to_G(up, com0: np.ndarray) -> np.ndarray:
    """(4,4) the gioi -> G luc t0: z = huong len, goc = khoi tam luc t0 (dung cho pose cac phan vat va camera luc t0)."""
    X = np.eye(4)
    X[:3, :3] = up_to_z(up)
    X[:3, 3] = -X[:3, :3] @ com0
    return X


def body_to_G(up, Rb0: np.ndarray) -> np.ndarray:
    """(3,3) he phan goc -> G: dai luong gan voi vat (wrench he vat, huong trong luc trong he vat) quay bang pose t0."""
    return up_to_z(up) @ Rb0


def segments(mask: np.ndarray, gap: int) -> list:
    """Cac doan True lien tiep [a, b), gop khe <= gap khung."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    br = np.flatnonzero(np.diff(idx) > gap + 1)
    return list(zip(np.r_[idx[0], idx[br + 1]].tolist(), (np.r_[idx[br], idx[-1]] + 1).tolist()))


# ------------------------------------------------------------------ camera + nhin thay
def look_at(C: np.ndarray, target=np.zeros(3)) -> np.ndarray:
    """(4,4) -> camera OpenCV (x phai, y xuong, z truoc), camera tai C nhin vao target, z the gioi huong len."""
    f = target - C
    f = f / np.linalg.norm(f)
    x = np.cross(f, [0.0, 0.0, 1.0])
    x = x / np.linalg.norm(x)
    R = np.stack([x, np.cross(f, x), f])
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, -R @ C
    return X


def virtual_cameras(rng: np.random.Generator, n: int = N_VIRT) -> np.ndarray:
    """n camera ao nhin vao khoi tam (goc G), phuong vi rai deu quanh vat, goc nang / khoang cach ngau nhien."""
    az = (rng.random() + np.arange(n) / n) * 2 * np.pi
    el = np.deg2rad(rng.uniform(*VIRT_ELEV, n))
    d = rng.uniform(*VIRT_DIST, n)
    C = d[:, None] * np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    return np.stack([look_at(c) for c in C])


def spacing_of(pts: np.ndarray) -> float:
    """Khoang cach trung binh toi diem gan nhat (m)."""
    return float(cKDTree(pts).query(pts, k=2)[0][:, 1].mean())


def visible(P: np.ndarray, Nn: np.ndarray, X: np.ndarray, K: np.ndarray, wh, spacing: float) -> np.ndarray:
    """Diem nhin thay tu camera X (4,4, -> camera OpenCV), anh that K / wh de cat theo khung nhin.

    Moi diem la mot dia ban kinh R = DISK * spacing nam tren mat phang tiep xuc (chi dung PHUONG phap tuyen, khong dung
    chieu, nen dung ca khi phap tuyen bi lat tren mesh ho). Z-buffer tren luoi rieng (o ~ spacing / 2 tai do sau trung
    vi): moi o lay do sau nho nhat cua cac dia phu o do (giao tia qua tam o voi mat phang dia). Diem nhin thay neu do sau
    dia cua chinh no tai o cua no <= z-buffer + tol, tol = max(TOL_MIN, TOL_R * R) (sai so do cong). Diem nhin sat mep
    (|cos| giua phap tuyen va tia nhin < GRAZE) van che (ghi do sau cua chinh diem tren o lan can ban kinh <= 2) nhung
    tinh la KHONG nhin thay: camera depth gan nhu khong do duoc (D435 bo |cos| < 0.1), va vung nay mo ho giua mat truoc /
    sau duong vien. Khong mo hinh hoa tay / vat khac che.
    """
    c = P @ X[:3, :3].T + X[:3, 3]
    z = c[:, 2]
    zs = np.where(z > 1e-6, z, 1e-6)
    u, v = K[0, 0] * c[:, 0] / zs + K[0, 2], K[1, 1] * c[:, 1] / zs + K[1, 2]
    ok = (z > Z_MIN) & (u >= 0) & (u < wh[0]) & (v >= 0) & (v < wh[1])
    vis = np.zeros(len(P), bool)
    if ok.sum() < 3:
        return vis
    idx = np.flatnonzero(ok)
    c, z = c[idx], z[idx]
    n = Nn[idx] @ X[:3, :3].T
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    R = DISK * spacing
    tol = max(TOL_MIN, TOL_R * R)
    fe = float(np.median(z)) / (0.5 * spacing)
    gu, gv = np.floor(c[:, 0] / z * fe).astype(np.int64), np.floor(c[:, 1] / z * fe).astype(np.int64)
    rp = np.clip(np.ceil(R * fe / z).astype(np.int64), 1, 8)
    r = int(rp.max())
    u0, v0 = int(gu.min()) - r, int(gv.min()) - r
    Wg = int(gu.max()) - u0 + r + 1
    zbuf = np.full(Wg * (int(gv.max()) - v0 + r + 1), np.inf)
    nc = (n * c).sum(1)
    graze = np.abs(nc) / np.linalg.norm(c, axis=1) < GRAZE

    def depth(sel, pu, pv):
        d = np.stack([(pu + 0.5) / fe, (pv + 0.5) / fe, np.ones(len(pu))], 1)
        den = (n[sel] * d).sum(1)
        t = nc[sel] / np.where(np.abs(den) > 1e-9, den, 1e-9)
        return t, (t > 0) & (np.linalg.norm(d * t[:, None] - c[sel], axis=1) <= R)

    rg = np.minimum(rp, 2)
    for du in range(-r, r + 1):
        for dv in range(-r, r + 1):
            sel = np.flatnonzero((abs(du) <= rp) & (abs(dv) <= rp) & ~graze)
            if len(sel):
                pu, pv = gu[sel] + du, gv[sel] + dv
                t, good = depth(sel, pu, pv)
                np.minimum.at(zbuf, (pv[good] - v0) * Wg + (pu[good] - u0), t[good])
            sg = np.flatnonzero((abs(du) <= rg) & (abs(dv) <= rg) & graze)
            if len(sg):
                np.minimum.at(zbuf, (gv[sg] + dv - v0) * Wg + (gu[sg] + du - u0), z[sg])
    t0, good = depth(np.arange(len(z)), gu, gv)
    t0 = np.where(good, t0, z)
    vis[idx] = ~graze & (t0 <= zbuf[(gv - v0) * Wg + (gu - u0)] + tol)
    return vis


def hull_centroid(Q: np.ndarray) -> np.ndarray:
    """Tam the tich bao loi cua Q (nan neu suy bien)."""
    if len(Q) < 10:
        return np.full(3, np.nan)
    try:
        h = ConvexHull(Q)
    except Exception:  # noqa: BLE001
        return np.full(3, np.nan)
    o = Q[h.vertices].mean(0)
    tri = Q[h.simplices]
    vol = np.abs(np.einsum("fi,fi->f", tri[:, 0] - o, np.cross(tri[:, 1] - o, tri[:, 2] - o))) / 6
    if vol.sum() < 1e-12:
        return np.full(3, np.nan)
    return (vol[:, None] * (o + tri.sum(1)) / 4).sum(0) / vol.sum()


def com_estimates(Q: np.ndarray, support_z: float, on_table: bool) -> np.ndarray:
    """(len(COM_EST), 3) khoi tam uoc luong tu diem nhin thay Q (he G): mean = trung binh diem; hull = tam bao loi;
    extrude = tam bao loi cua Q va hinh chieu cua Q xuong mat do (vat ty ban: phan khuat phia duoi bi chan boi ban)."""
    if len(Q) < 10:
        return np.full((len(COM_EST), 3), np.nan)
    ext = np.r_[Q, np.c_[Q[:, :2], np.full(len(Q), support_z)]] if on_table else Q
    return np.stack([Q.mean(0), hull_centroid(Q), hull_centroid(ext)])


# ------------------------------------------------------------------ nhan cham
def _tree(key: str, pts: np.ndarray):
    if key not in _CACHE:
        _CACHE[key] = (cKDTree(pts), spacing_of(pts))
    return _CACHE[key]


def splat_field(pts, nrm, tree, sp, frames: np.ndarray, n_ch: int, ch: np.ndarray):
    """Tong theo khung cua min(1, sum_s conf_s exp(-d^2 / 2 sigma_s^2)) tai moi diem, chi diem co phap tuyen cung phia
    (n . n_s > GATE), nhu nhan lab_geo cua contactsim/pcd.py. sp: splat mot phan vat; ch: kenh cua tung splat (0..n_ch-1).
    -> (len(pts), n_ch) tong tren khung (chua chia), so splat chac (conf >= FIRM) khong phu diem nao (kiem tra)."""
    out = np.zeros((len(pts), n_ch))
    keep = np.isin(sp["t"], frames) & (sp["conf"] > 0)
    s, ch = sp[keep], ch[keep]
    if not len(s):
        return out, 0
    ii = tree.query_ball_point(s["c"].astype(np.float64), 3 * s["sigma"].astype(np.float64))
    cnt = np.array([len(x) for x in ii])
    sid = np.repeat(np.arange(len(s)), cnt)
    if not len(sid):
        return out, int((s["conf"] >= W.FIRM).sum())
    pi = np.concatenate([np.asarray(x, np.int64) for x in ii if len(x)])
    d2 = ((pts[pi] - s["c"][sid]) ** 2).sum(1)
    g = np.exp(-d2 / (2 * s["sigma"][sid].astype(np.float64) ** 2)) * s["conf"][sid] * (
        np.einsum("ij,ij->i", nrm[pi], s["n"][sid]) > GATE)
    covered = np.zeros(len(s), bool)
    covered[np.unique(sid[g > 1e-3])] = True
    fi = np.searchsorted(frames, s["t"][sid])
    key = (fi * n_ch + ch[sid]) * len(pts) + pi
    u, inv = np.unique(key, return_inverse=True)
    acc = np.zeros(len(u))
    np.add.at(acc, inv, g)
    np.add.at(out, ((u % len(pts)), (u // len(pts)) % n_ch), np.minimum(acc, 1.0))
    return out, int(((s["conf"] >= W.FIRM) & ~covered).sum())


def hand_field(z, obj, parts_pts, frames: np.ndarray):
    """(N, 2, 3): trung binh tren `frames` cua truong cham tay trai / phai x nhom ngon. Kem so splat chac khong phu."""
    sp = z["splats"]
    out, miss = [], 0
    for j, (key, pts, nrm) in zip(obj["parts"], parts_pts):
        tree, _ = _tree(key, pts)
        s = sp[(sp["part"] == j) & (sp["side"] >= 0)]
        ch = s["side"].astype(np.int64) * 3 + GROUP[s["finger"]]
        f, m = splat_field(pts, nrm, tree, s, frames, 6, ch)
        out.append(f.reshape(-1, 2, 3) / max(len(frames), 1))
        miss += m
    return np.concatenate(out), miss


def action_field(z, obj, parts_pts, frames: np.ndarray):
    """(N,) vung vat cham vat khac tren cac khung cam (oo_splats), chuan hoa ve max = 1; None neu chua xuat oo_splats."""
    if "oo_splats" not in z.files:
        return None, 0
    sp = z["oo_splats"]
    out, nfr = [], 0
    for j, (key, pts, nrm) in zip(obj["parts"], parts_pts):
        tree, _ = _tree(key, pts)
        s = sp[sp["part"] == j]
        nfr = max(nfr, len(np.intersect1d(s["t"], frames)))
        f, _ = splat_field(pts, nrm, tree, s, frames, 1, np.zeros(len(s), np.int64))
        out.append(f[:, 0])
    a = np.concatenate(out)
    return (a / a.max() if a.max() > 0 else a), nfr


# ------------------------------------------------------------------ moi chuoi
def episode(z, meta, obj, oi, st, a, b, seg_i, M, obs, hand: int | None = None) -> tuple[dict, dict] | None:
    """hand = None: doan cam thuong (moi tay). hand = 0 / 1: khoang mot tay [a, b) cua one_hand_v2 -> khung dung = khung
    trong khoang da nhac + khong cham vat khac; nhan chi tu tay `hand`, trung binh tren khung tay do cham mesh."""
    T, fps = st["T"], float(meta["fps"])
    if hand is None:
        th = np.flatnonzero(st["held"][a:b]) + a
    else:
        use = np.zeros(len(T), bool)
        use[a:b] = st["lifted"][a:b] & st["free"][a:b]
        use[: W.SG_WIN // 2] = use[len(T) - W.SG_WIN // 2:] = False
        th = np.flatnonzero(use)
    if len(th) < MIN_HELD_S * fps:
        return None
    up, base = np.asarray(meta["up"], np.float64), obj["base"]
    t0 = a
    XG = world_to_G(up, st["com"][t0])
    A = body_to_G(up, T[t0, base, :3, :3])
    keys = [meta["parts"][j]["mesh_key"] for j in obj["parts"]]
    TG = XG @ T[t0, obj["parts"]]
    pts = [M[k]["pts"].astype(np.float64) for k in keys]
    nrm = [M[k]["nrm"].astype(np.float64) for k in keys]
    P = np.concatenate([p @ X[:3, :3].T + X[:3, 3] for p, X in zip(pts, TG)])
    Nn = np.concatenate([q @ X[:3, :3].T for q, X in zip(nrm, TG)])
    spacing = float(np.mean([_tree(k, p)[1] for k, p in zip(keys, pts)]))

    # (5) mat do cuc bo (khong dung diem thap nhat ca chuoi: HOT3D co nhieu mat do)
    h0 = float(st["com"][t0] @ up)
    support_z, low_z = float(st["support"][t0]) - h0, float(P[:, 2].min())
    resting = bool(low_z - support_z < W.LIFT_M)

    # (1) nhin thay + (4) khoi tam uoc luong
    rng = np.random.default_rng(zlib.crc32(f"{meta['dataset']}/{meta['key']}/{oi}/{seg_i}".encode()))
    Xs, Ks, WH, names = [], [], [], []
    tp = max(0, t0 - int(round(PRE_S * fps)))
    if "cam_X" in z.files:
        Kc = z["cam_K"].astype(np.float64)
        Tb0, Tbp = T[t0, base], T[tp, base]
        Xs.append(z["cam_X"][tp].astype(np.float64) @ Tbp @ np.linalg.inv(XG @ Tb0))
        Ks.append(Kc)
        WH.append((int(round(2 * Kc[0, 2])), int(round(2 * Kc[1, 2]))))
        names.append("ego")
    for i, X in enumerate(virtual_cameras(rng)):
        Xs.append(X)
        Ks.append(D435_K)
        WH.append(D435_WH)
        names.append(f"virt{i}")
    free_pt = P[:, 2] > support_z + TABLE_EPS if resting else np.ones(len(P), bool)
    vis = np.stack([visible(P, Nn, X, K, wh, spacing) & free_pt for X, K, wh in zip(Xs, Ks, WH)])
    com_est = np.stack([com_estimates(P[m], support_z, resting) for m in vis])

    # (7) TWS trong G
    Xw = st["w"][th]
    tws = np.c_[Xw[:, :3] @ A.T, Xw[:, 3:] @ A.T]
    g_dir = np.einsum("nji,j->ni", T[th, base, :3, :3], -up) @ A.T
    U = W.directions()
    mu, cov, k = W.ellipsoid(tws)

    # nhan
    sp = z["splats"]
    if hand is None:
        gr = np.arange(a, b)[st["grasp"][a:b]]
    else:
        from tws.one_hand_v2 import contact_grasp
        gr = np.arange(a, b)[contact_grasp(sp, obj["parts"], len(T), hand, W.FIRM)[a:b]]
        if not len(gr):
            return None
    parts_pts = list(zip(keys, pts, nrm))
    y, miss = hand_field(z, obj, parts_pts, gr)
    cert = np.zeros(0, np.int64)
    if obs is not None:
        te, s = obs["t_eval"], obs["s"][:, TWS_VARIANT]
        cert = te[(te >= a) & (te < b) & np.isfinite(s)]
        if hand is not None:
            cert = np.intersect1d(cert, th)
    y_cert = hand_field(z, obj, parts_pts, cert)[0] if len(cert) else np.zeros_like(y)
    act, act_fr = action_field(z, obj, parts_pts, gr)
    y_other = np.nan
    if hand is not None:                                     # nhan cua tay dang cam (N, 3); tay kia chi de kiem tra
        tot = float(y.astype(np.float64).sum())
        y_other = float(y[:, 1 - hand].astype(np.float64).sum() / tot) if tot > 0 else 0.0
        y, y_cert = y[:, hand], y_cert[:, hand]

    early = sp[(sp["t"] >= t0) & (sp["t"] < t0 + PRE_S * fps) & np.isin(sp["part"], obj["parts"])
               & (sp["conf"] >= W.FIRM) & (sp["side"] >= 0)]
    hands = sorted({int(x) for x in early["side"]}) if hand is None else [hand]
    name = f"{meta['key']}__{oi}__{seg_i}" if hand is None else f"{meta['key']}__{oi}__{'lr'[hand]}{seg_i}"
    m = dict(dataset=meta["dataset"], key=meta["key"], name=meta["name"], object=obj["name"], object_index=oi,
             role=obj.get("role", ""), task=meta["task"], mesh_keys=keys, parts=obj["parts"], fps=fps, up=meta["up"],
             t0=t0, t_end=b, t_pre=tp, n_grasp=len(gr), n_held=len(th), n_cert=len(cert), hands=hands,
             spacing=spacing, L=float(st["L"]), support_z=support_z, low_z=low_z, resting=resting,
             global_low_z=float(st["low_all"]) - h0, views=names,
             groups=list(GROUPS), com_est=list(COM_EST), has_act=act is not None,
             subset="all" if hand is None else "1tay", hand=hand)
    arr = dict(meta=json.dumps(m, ensure_ascii=False), T_G=TG.astype(np.float32),
               vis=np.packbits(vis, axis=1), cam_X=np.stack(Xs).astype(np.float32),
               cam_K=np.stack(Ks).astype(np.float32), cam_wh=np.array(WH, np.int32), com_est=com_est.astype(np.float32),
               t_held=th.astype(np.int32), tws=tws.astype(np.float32), g_dir=g_dir.astype(np.float32),
               tws_h=W.hull_support(U, tws).astype(np.float32), tws_mu=mu, tws_cov=cov, tws_k=k,
               y=y.astype(np.float16), y_cert=y_cert.astype(np.float16))
    if act is not None:
        arr["act"] = act.astype(np.float16)
    err = np.linalg.norm(com_est, axis=-1) * 1e3                      # mm, khoi tam GT = goc G
    row = dict(dataset=meta["dataset"], key=meta["key"], obj=oi, ep=seg_i, file=name, object=obj["name"],
               role=obj.get("role", ""), task=meta["task"], mesh="+".join(keys), t0=t0, n_grasp=len(gr),
               n_held=len(th), n_cert=len(cert), hands="+".join(map(str, hands)), resting=resting,
               gap_mm=round((low_z - support_z) * 1e3, 1), global_gap_mm=round((low_z - m["global_low_z"]) * 1e3, 1),
               spacing_mm=round(spacing * 1e3, 2),
               ego=names[0] == "ego", vis_ego=float(vis[0].mean()) if names[0] == "ego" else np.nan,
               vis_virt=float(vis[[i for i, s in enumerate(names) if s != "ego"]].mean()),
               y_frac=float((y.reshape(len(y), -1).max(1) > 0.05).mean()), splat_uncovered=miss, act_frames=act_fr,
               hand=-1 if hand is None else hand, t_end=b, y_other_frac=y_other,
               **{f"com_{e}_{v}_mm": float(np.nanmedian(err[sel, j])) if np.isfinite(err[sel, j]).any() else np.nan
                  for j, e in enumerate(COM_EST)
                  for v, sel in (("ego", [i for i, s in enumerate(names) if s == "ego"]),
                                 ("virt", [i for i, s in enumerate(names) if s != "ego"])) if len(sel)})
    return dict(name=name, arr=arr), row


def one_hand_intervals(ds: str, key: str) -> pd.DataFrame:
    """Khoang mot tay (one_hand_v2/events.csv) cua mot chuoi."""
    global _EV
    if _EV is None:
        from tws.one_hand_v2 import OUT as OH2
        _EV = pd.read_csv(OH2 / "events.csv").groupby(["dataset", "key"])
    try:
        return _EV.get_group((ds, key))
    except KeyError:
        return pd.DataFrame(columns=["obj", "hand", "start", "end"])


def process(args):
    ds, f, subset = args if len(args) == 3 else (*args, "all")
    out = []
    root = SUBSET_OUT[subset]
    try:
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        n, fps = meta["frames"], float(meta["fps"])
        if n < 3 * W.SG_WIN:
            return []
        M = B.meshes()
        ev = one_hand_intervals(ds, meta["key"]) if subset == "1tay" else None
        for oi, obj in enumerate(meta["objects"]):
            if ev is not None:
                iv = ev[ev["obj"] == oi].sort_values(["hand", "start"])
                if not len(iv):
                    continue
                segs = []
                for h, g in iv.groupby("hand", sort=True):
                    segs += [(int(r.start), int(r.end), i, ("left", "right").index(h))
                             for i, r in enumerate(g.itertuples(index=False))]
            st = B.object_state(z, meta, obj, support="local")
            if ev is None:
                if st["held"].sum() < MIN_HELD_S * fps:
                    continue
                segs = [(a, b, i, None) for i, (a, b) in enumerate(segments(st["grasp"], int(round(MERGE_S * fps))))]
            of = B.obs_dir() / ds / f"{meta['key']}__{oi}.npz"
            obs = np.load(of) if of.exists() else None
            for a, b, seg_i, hand in segs:
                r = episode(z, meta, obj, oi, st, a, b, seg_i, M, obs, hand)
                if r is None:
                    continue
                ep, row = r
                d = root / ds
                d.mkdir(parents=True, exist_ok=True)
                tmp = d / f"{ep['name']}.tmp.npz"
                np.savez_compressed(tmp, **ep["arr"])
                os.replace(tmp, d / f"{ep['name']}.npz")
                out.append(row)
        return out
    except Exception as e:  # noqa: BLE001
        return out + [dict(dataset=ds, file=Path(f).stem, error=f"{type(e).__name__}: {e}")]


def process_job(args):
    return [args[0], Path(args[1]).stem], process(args)


def file_hash(p: Path) -> str:
    return f"{zlib.crc32(p.read_bytes()):08x}" if p.exists() else ""


# ------------------------------------------------------------------ doc + augment
def load(path) -> dict:
    """Mot doan -> dict trong he G: pts / nrm (N,3) float32 (thu tu = cac phan vat, 8192 diem / phan, trung chi so voi
    meshes.npz va nhan lab_geo tren server), vis (V,N) bool, cung cac mang khac cua file va meta."""
    z = np.load(path)
    m = json.loads(str(z["meta"]))
    M = B.meshes()
    P = [M[k]["pts"] @ X[:3, :3].T + X[:3, 3] for k, X in zip(m["mesh_keys"], z["T_G"])]
    N = [M[k]["nrm"] @ X[:3, :3].T for k, X in zip(m["mesh_keys"], z["T_G"])]
    d = {k: z[k] for k in z.files if k not in ("meta", "vis")}
    d.update(meta=m, pts=np.concatenate(P).astype(np.float32), nrm=np.concatenate(N).astype(np.float32))
    d["vis"] = np.unpackbits(z["vis"], axis=1, count=len(d["pts"])).astype(bool)
    return d


def rotate_z(d: dict, ang: float) -> dict:
    """Xoay mot doan quanh truc z cua G (augment huong tuy y): diem, phap tuyen, TWS, trong luc, camera, khoi tam uoc."""
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]], np.float32)
    o = dict(d)
    for k in ("pts", "nrm", "g_dir"):
        o[k] = d[k] @ R.T
    o["tws"] = np.c_[d["tws"][:, :3] @ R.T, d["tws"][:, 3:] @ R.T]
    o["com_est"] = d["com_est"] @ R.T
    X = d["cam_X"].copy()
    X[:, :3, :3] = X[:, :3, :3] @ R.T
    o["cam_X"] = X
    o.pop("tws_h", None)                       # ham tua tren huong co dinh: tinh lai neu can
    return o


def shift_origin(d: dict, delta: np.ndarray) -> dict:
    """Dat goc G tai khoi tam uoc luong (= GT + delta, vd delta lay tu com_est): diem, mat do, khoi tam uoc va mo men
    cua TWS doi theo (tau' = tau - delta x F, chia L)."""
    o = dict(d)
    delta = np.asarray(delta, np.float32)
    o["pts"] = d["pts"] - delta
    o["com_est"] = d["com_est"] - delta
    F = d["tws"][:, :3]
    o["tws"] = np.c_[F, d["tws"][:, 3:] - np.cross(delta, F) / d["meta"]["L"]]
    X = d["cam_X"].copy()
    X[:, :3, 3] = X[:, :3, 3] + np.einsum("vij,j->vi", X[:, :3, :3], delta)
    o["cam_X"] = X
    o["meta"] = dict(d["meta"], **{k: d["meta"][k] - float(delta[2]) for k in ("low_z", "support_z", "global_low_z")
                                    if k in d["meta"]})
    o.pop("tws_h", None)
    return o


def noisy_view(d: dict, v: int, rng: np.random.Generator):
    """Diem nhin thay o view v kem nhieu do sau kieu D435 doc tia nhin (sigma_z = subpix z^2 / (f B), luong tu 1 mm, bo
    diem nhin sat mep |cos| < 0.1 .. 0.3, nhu contactsim/pcd.depth_noise). -> chi so diem, diem nhieu (he G)."""
    c = D435
    idx = np.flatnonzero(d["vis"][v])
    X = d["cam_X"][v].astype(np.float64)
    pc = d["pts"][idx].astype(np.float64) @ X[:3, :3].T + X[:3, 3]
    nc = d["nrm"][idx].astype(np.float64) @ X[:3, :3].T
    zz = pc[:, 2]
    sig = c["subpix"] * zz ** 2 / (c["focal_px"] * c["baseline_m"])
    zn = np.round((zz + rng.standard_normal(len(zz)) * sig) / c["depth_unit_m"]) * c["depth_unit_m"]
    cos = np.abs((nc * pc).sum(1)) / (np.linalg.norm(pc, axis=1) + 1e-12)
    keep = rng.random(len(zz)) >= np.clip((c["graze_hi"] - cos) / (c["graze_hi"] - c["graze_lo"]), 0, 1)
    q = pc * (zn / zz)[:, None]
    return idx[keep], ((q - X[:3, 3]) @ X[:3, :3])[keep].astype(np.float32)


def _jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--datasets", nargs="+", default=["taco", "arctic", "hot3d"])
    ap.add_argument("--limit", type=int, default=0, help="so chuoi dau moi dataset (thu nhanh)")
    ap.add_argument("--fresh", action="store_true", help="bo checkpoint episodes.partial.jsonl, chay lai tu dau")
    ap.add_argument("--subset", choices=list(SUBSET_OUT), default="all",
                    help="1tay: moi khoang mot tay cua one_hand_v2 la mot doan -> inputs_1tay/")
    args = ap.parse_args()
    OUT = SUBSET_OUT[args.subset]
    jobs = [(ds, f) for ds in args.datasets if (B.DATA / ds).exists()
            for f in sorted((B.DATA / ds).glob("*.npz"))[: args.limit or None]]
    ev_hash = ""
    if args.subset == "1tay":
        from tws.one_hand_v2 import OUT as OH2
        ev_hash = file_hash(OH2 / "events.csv")
        keys = set(pd.read_csv(OH2 / "events.csv", usecols=["dataset", "key"]).itertuples(index=False, name=None))
        jobs = [(ds, f) for ds, f in jobs if (ds, f.stem) in keys]
    jobs = [(ds, f, args.subset) for ds, f in jobs]
    OUT.mkdir(parents=True, exist_ok=True)
    for tmp in OUT.glob("*/*.tmp.npz"):                        # file tam con sot khi bi ngat
        tmp.unlink()
    # checkpoint: moi chuoi xong -> cac dong + dau {"_job": [ds, ten]} vao episodes.partial.jsonl (flush + fsync);
    # file npz cua doan ghi qua file tam + os.replace nen khong co file do dang. Chay thu (--limit) dung file rieng
    # (episodes_limit.*) de khong xoa checkpoint / ket qua cua lan chay day du.
    tag = "_limit" if args.limit else ""
    part = OUT / f"episodes{tag}.partial.jsonl"
    cfg = dict(datasets=args.datasets, limit=args.limit, n_virt=N_VIRT, min_held_s=MIN_HELD_S, merge_s=MERGE_S,
               support="local", subset=args.subset, events=ev_hash)
    rows, done = [], set()
    if part.exists() and not args.fresh:
        lines = [json.loads(x) for x in part.read_text(encoding="utf8").splitlines() if x.strip()]
        if lines and lines[0].get("_config") == cfg:
            for x in lines[1:]:
                if "_job" in x:
                    done.add(tuple(x["_job"]))
                else:
                    rows.append(x)
            print(f"tiep tuc tu checkpoint: {len(done)} chuoi da xong", flush=True)
    if not done:
        rows = []
        part.write_text(json.dumps({"_config": cfg}) + "\n", encoding="utf8")
    todo = [j for j in jobs if (j[0], j[1].stem) not in done]
    print(f"{len(jobs)} chuoi, con {len(todo)}", flush=True)
    t0 = time.time()
    with open(part, "a", encoding="utf8") as fp, Pool(args.workers) as pool:
        for i, (job, r) in enumerate(pool.imap_unordered(process_job, todo, chunksize=2)):
            rows += r
            for x in r:
                fp.write(json.dumps(x, default=_jsonable) + "\n")
            fp.write(json.dumps({"_job": job}) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
            if (i + 1) % 100 == 0 or i + 1 == len(todo):
                print(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    old = OUT / f"episodes{tag}.csv"
    if old.exists() and not args.limit:
        prev = pd.read_csv(old)
        df = pd.concat([prev[~prev["dataset"].isin(args.datasets)], df], ignore_index=True)
    df.to_csv(old, index=False)
    part.unlink(missing_ok=True)
    err = df["error"].notna().sum() if "error" in df else 0
    print(f"XONG {len(df)} doan, loi {err}", flush=True)
    if err:
        print(df[df["error"].notna()][["dataset", "file", "error"]].head(10).to_string(), flush=True)
