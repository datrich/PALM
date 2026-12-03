"""Buoc B + C (docs/05 muc 5.1, 6): sinh tu the kep kinematic G0 neo tai tam quan trong, chon theo do chong truong.

Moi thu trong CUNG he voi point cloud (pts, nrm) ma gripper_bridge dung (he item / he canh).
centers: mang physics.CENTER_DT (chi cum keep), mu / n cung he; sap theo I giam dan.

G0: voi toi da N_ANCHOR tam quan trong nhat (diem vat gan tam nhat, cung phia phap tuyen): truc khep u quanh phap tuyen
    tam (nghieng 0 / 10 / 20 do x 8 phuong vi), N_APP huong tiep can quanh u, dich doc huong tiep can dz x pad_l
    -> gripper_bridge.close (hanh trinh, than ngon, than gripper, mat do: y nhu cau noi hien tai).
Do chong: O(g) = sum_k I_k max_{q in Q_g, n_q . n_k > GATE} exp(-|q - mu_k|^2 / 2 sigma_k^2) / sum_k I_k,
    Q_g = diem cham hai ma (gripper_bridge.close: Pp, Pm). Phu tam dau: co q trong sigma_1 cua mu_1.
Chon (thu tu uu tien, nhu gripper_bridge.search_wrist2 nhung vung = phu tam dau):
    [phu tam dau & goc co tay <= 30] -> [phu & <= 60] -> [phu] -> [<= 30] -> [<= 60] -> [bat ky]; khong co co tay: [phu] -> [bat ky]
  C0: argmax O.   C1: trong nhom O >= C1_FRAC * max (toi da TOPK_C1 theo O): kha thi nhieu mau TWS nhat, roi N* nho nhat.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from palm.grasp import physics as P
from tws import contact_physics as PH
from tws import gripper_bridge as GB

TILT_DEG = (0.0, 10.0, 20.0)
N_AZ = 8
N_APP = 12
DZ = (-0.25, 0.0, 0.25)          # x pad_l, doc huong tiep can
N_ANCHOR = 6
TOPK_C1 = 8
C1_FRAC = 0.95
GATE = P.GATE


def axes_around(n: np.ndarray) -> list:
    n = n / np.linalg.norm(n)
    e1, e2 = GB.perp_basis(n)
    out = [n]
    for t in np.radians(TILT_DEG[1:]):
        for k in range(N_AZ):
            az = 2 * np.pi * k / N_AZ + (np.pi / N_AZ if t > np.radians(15) else 0.0)
            u = np.cos(t) * n + np.sin(t) * (np.cos(az) * e1 + np.sin(az) * e2)
            out.append(u / np.linalg.norm(u))
    return out


def anchors(pts, nrm, centers, k: int = N_ANCHOR) -> list:
    """(chi so tam, diem vat, phap tuyen) cho toi da k tam dau: diem gan tam nhat co phap tuyen cung phia."""
    tree = cKDTree(pts)
    out = []
    for j in range(min(k, len(centers))):
        mu, n = centers["mu"][j].astype(float), centers["n"][j].astype(float)
        d, ii = tree.query(mu, k=16)
        ok = nrm[ii] @ n > GATE
        if not ok.any():
            continue
        i = int(ii[np.flatnonzero(ok)[0]])
        if d[np.flatnonzero(ok)[0]] > 3 * float(centers["sigma"][j]):      # tam khong co diem nhin thay gan
            continue
        out.append((j, pts[i], nrm[i]))
    return out


def gen_g0(pts, nrm, centers, g: dict, z_sup: float, k: int = N_ANCHOR) -> list:
    cands = []
    for j, p, n in anchors(pts, nrm, centers, k):
        for u in axes_around(n):
            e1, e2 = GB.perp_basis(u)
            for k in range(N_APP):
                th = 2 * np.pi * k / N_APP
                a = np.cos(th) * e1 + np.sin(th) * e2
                for dz in DZ:
                    gr = GB.close(pts, p - dz * g["pad_l"] * a, u, a, g, z_sup)
                    if gr is not None:
                        gr["anchor"] = j
                        cands.append(gr)
    return cands


class Field:
    """Do chong cua tu the voi truong quan trong; phap tuyen diem cham lay tu diem vat gan nhat."""

    def __init__(self, pts, nrm, centers):
        self.tree = cKDTree(pts)
        self.nrm = nrm
        self.c = centers
        self.Isum = float(max(centers["I"].sum(), 1e-9))

    def eval(self, gr: dict):
        """-> (O, khoang cach tu tung tam toi diem cham gan nhat cung phia (K,), m; inf neu khong co)."""
        Q = np.r_[gr["Pp"], gr["Pm"]]
        nq = self.nrm[self.tree.query(Q)[1]]
        val, dist = 0.0, np.full(len(self.c), np.inf)
        for k in range(len(self.c)):
            mu, n, s = self.c["mu"][k].astype(float), self.c["n"][k].astype(float), float(self.c["sigma"][k])
            ok = nq @ n > GATE
            if not ok.any():
                continue
            d2 = ((Q[ok] - mu) ** 2).sum(1)
            val += float(self.c["I"][k]) * float(np.exp(-d2.min() / (2 * s * s)))
            dist[k] = float(np.sqrt(d2.min()))
        return val / self.Isum, dist


def free_candidates(pts, nrm, centers, g, z_sup, seed: int = 0) -> list:
    """Du phong khi khong neo duoc tam nao: duong khep qua cap diem trong vung heat (gripper_bridge.seed_lines), roi
    toan vat."""
    rng = np.random.default_rng(seed)
    H = P.heat(pts, nrm, centers)
    reg = np.flatnonzero(H >= 0.2 * H.max()) if H.max() > 0 else np.zeros(0, int)
    out = []
    if len(reg) >= 2:
        out = GB.candidates(pts, GB.seed_lines(pts, nrm, reg, reg, rng, 2 * GB.N_SEED), g, z_sup)
    if not out:
        allp = np.arange(len(pts))
        out = GB.candidates(pts, GB.seed_lines(pts, nrm, allp, allp, rng, 2 * GB.N_SEED), g, z_sup)
    for gr in out:
        gr["anchor"] = -1
    return out


def select(pts, nrm, centers, tws, L: float, g: dict, wrist=None, variants=("C0", "C1"), cands=None,
           n_anchor: int = N_ANCHOR) -> dict:
    """-> {variant: res | None}, res = dict cua gripper_bridge.close + overlap, cover (m), wang, step, feas, nstar."""
    z_sup = float(pts[:, 2].min())
    out = {v: None for v in variants}
    if not len(centers):
        return out | {"_n": 0, "_anchor": -2}
    if cands is None:
        cands = gen_g0(pts, nrm, centers, g, z_sup, n_anchor)
        if not cands:
            cands = free_candidates(pts, nrm, centers, g, z_sup)
    if not cands:
        return out | {"_n": 0, "_anchor": -2}
    F = Field(pts, nrm, centers)
    for gr in cands:
        gr["overlap"], gr["dist"] = F.eval(gr)
        gr["wang"] = GB.wrist_angle(gr, wrist) if wrist is not None else np.nan
    # tam can phu = tam quan trong nhat MA VOI TOI DUOC (co ung vien neo tai do); ngon do day khi vat nam tren ban
    # thuong khong voi toi (docs/05 muc 12, chan doan tren validation)
    anc = [gr["anchor"] for gr in cands if gr["anchor"] >= 0]
    j1 = min(anc) if anc else 0
    s1 = float(centers["sigma"][j1])
    for gr in cands:
        gr["cover"] = gr["dist"][j1]
    cov = [gr for gr in cands if gr["cover"] <= s1]
    if wrist is not None:
        lim = GB.WRIST_MAX_DEG
        steps = [[gr for gr in cov if gr["wang"] <= lim[0]], [gr for gr in cov if gr["wang"] <= lim[1]], cov,
                 [gr for gr in cands if gr["wang"] <= lim[0]], [gr for gr in cands if gr["wang"] <= lim[1]], cands]
    else:
        steps = [cov, cands]
    lev, cs = next((i, s) for i, s in enumerate(steps) if s)
    cs = sorted(cs, key=lambda gr: -gr["overlap"])
    if "C0" in variants:
        b = cs[0]
        fe, ns = GB.score(b, tws, L)
        out["C0"] = dict(b, feas=fe, nstar=ns, step=lev)
    if "C1" in variants:
        top = [gr for gr in cs if gr["overlap"] >= C1_FRAC * cs[0]["overlap"]][:TOPK_C1]
        sc = [GB.score(gr, tws, L) for gr in top]
        i = max(range(len(top)), key=lambda i: (sc[i][0], -sc[i][1], top[i]["overlap"]))
        out["C1"] = dict(top[i], feas=sc[i][0], nstar=sc[i][1], step=lev)
    out["_n"] = len(cands)
    out["_anchor"] = j1 if anc else -1
    for v in variants:
        if out[v] is not None:
            out[v]["anchor_rank"] = j1 if anc else -1
    return out


def to_frame(centers: np.ndarray, rec: dict) -> np.ndarray:
    """centers he G -> he item / canh: x = Rz(ang) (x_G - shift) (tws.sim_export.item_transforms)."""
    c, s = np.cos(rec["ang"]), np.sin(rec["ang"])
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    out = centers.copy()
    out["mu"] = (centers["mu"].astype(np.float64) - np.asarray(rec["shift"], np.float64)) @ Rz.T
    out["n"] = centers["n"].astype(np.float64) @ Rz.T
    return out


def kept(centers: np.ndarray) -> np.ndarray:
    c = centers[centers["keep"]]
    return c[np.argsort(-c["I"], kind="stable")]


def summarize(res: dict | None, y: np.ndarray, pts: np.ndarray) -> dict:
    if res is None:
        return dict(found=0.0, feas=0.0, nstar=np.nan, dh=np.nan, overlap=np.nan, cover=np.nan, width=np.nan,
                    wang=np.nan, step=np.nan)
    gt = pts[(y >= PH.THR).any(1)]
    dh = float(cKDTree(gt).query(np.r_[res["Pp"], res["Pm"]])[0].mean() * 1000) if len(gt) else np.nan
    return dict(found=1.0, feas=res["feas"], nstar=res["nstar"] if np.isfinite(res["nstar"]) else np.nan, dh=dh,
                overlap=res["overlap"], cover=res["cover"] * 1000, width=res["width"], wang=res["wang"],
                step=float(res["step"]), anchor=float(res.get("anchor_rank", np.nan)), pose=GB.pose_of(res))
