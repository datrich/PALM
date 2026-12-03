"""Toan tu vung cham (palm/docs/04 muc 3): luoi tay MANO + be mat vat -> moi vung tay mot Gaussian (p, tam, phap tuyen,
sigma, do lun) -> heat tren be mat theo khoang cach trac dia.

Vung tay (nhan tu trong so skinning MANO, private_mano/mano_regions.npz): 0 cai, 1 tro, 2 giua, 3 ap ut, 4 ut, 5 long.
Moi dinh tay h (phap tuyen n_h):
  q(h) = diem be mat GAN NHAT co phap tuyen nguoc chieu n_h (n_h . n_q < 0): mat ngon doi dien mat vat; ngon lun qua vat
         mong van chon dung mat ngon di vao; mu ngon khong ghep voi mat vat cung chieu.
  d(h) = +-|h - q|, am neu h nam TRONG vat: luoi GT -> so vong quan (luoi thu nho), point cloud -> phieu phap tuyen
         (trung binh (h - q_i) . n_i tren <= 8 diem ung vien gan nhat).
  w(h) = 1 neu d <= tau (ca khi lun); ngoai ra: GT 0, du doan (tau_g > 0) exp(-((d - tau) / tau_g)^2).
Vung k: p = max w; tam = trong tam co trong so w cua q(h) (dinh co w >= 0.5 p) roi bam lai len be mat (diem gan nhat cung
phia phap tuyen); sigma = sqrt(spread^2 + (a/2)^2), a = sqrt(R pen) (vet bep Hertz), kep [3, 10] mm (long 20 mm);
du doan: sigma = sqrt(sigma^2 + sigma_u^2).
v2 (point cloud, Surface(plane=True)): d = khoang cach toi MAT PHANG CUC BO thay vi toi diem gan nhat: trung vi
(h - q_i) . n_i tren <= 8 ung vien gan nhat (diem nhieu nho ra khong con keo d ve 0); neu h lech ngang qua mep be mat
(> LAT_M so voi q gan nhat) thi cong phan lech: d = sqrt(max(d,0)^2 + lech^2)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from palm.contact.geom import surface_graph, geo_heat, vertex_normals, winding

NREG = 6
REG_NAMES = ["cai", "tro", "giua", "ap_ut", "ut", "long"]
R_REG = np.array([0.008] * 5 + [0.030])          # m: ban kinh cong cua vung tay (dau ngon / long ban tay)
SIG_MIN, SIG_MAX = 0.003, np.array([0.010] * 5 + [0.020])
K_CAND, R_CAND, K_VOTE = 48, 0.03, 8
OPP_COS = -0.1     # "nguoc chieu" = n_h . n_q < -0.1 (lech > ~96 do): co le, khong lat ket qua o mat vuong goc vi lam tron
LAT_M = 0.0015     # v2: lech ngang toi da so voi diem gan nhat truoc khi tinh la "qua mep be mat" (1 buoc voxel)


@dataclass
class Params:
    tau: float = 0.004       # khoang ho van tinh cham (dinh nghia GT)
    tau_g: float = 0.0       # du doan: ho mem (0 = cung, nhu GT)
    sigma_u: float = 0.0     # du doan: do bat dinh cong vao sigma
    dmax: float = 0.015      # lun sau hon -> gan co


class Surface:
    """Be mat vat dang diem (P, N) trong mot he co dinh; wind = (V, F) luoi thu nho de lay dau bang so vong quan.
    plane: (chi point cloud) dung khoang cach toi mat phang cuc bo (v2) thay vi toi diem gan nhat (v1)."""

    def __init__(self, P: np.ndarray, N: np.ndarray, wind: tuple | None = None, graph: bool = True, plane: bool = False):
        self.P, self.N, self.wind, self.plane = P, N, wind, plane
        self.tree = cKDTree(P)
        self.G = surface_graph(P, N) if graph else None


def project(s: Surface, H: np.ndarray, Hn: np.ndarray):
    """-> has (n,), qi (n,), sd_pt (n,) khoang cach co dau toi diem gan nhat (am = trong vat), sd_pl (n,) toi mat phang
    cuc bo (point cloud; luoi GT: = sd_pt)."""
    n = len(H)
    d, i = s.tree.query(H, k=K_CAND, distance_upper_bound=R_CAND)
    valid = np.isfinite(d)
    ic = np.where(valid, i, 0)
    ok = valid & ((s.N[ic] * Hn[:, None, :]).sum(-1) < OPP_COS)
    has = ok.any(1)
    j = np.argmax(ok, axis=1)
    r = np.arange(n)
    qi, dist = ic[r, j], np.where(has, d[r, j], np.inf)
    if s.wind is not None:
        inside = np.zeros(n, bool)
        if has.any():
            inside[has] = winding(s.wind[0], s.wind[1], H[has]) > 0.5
        sd = np.where(inside, -dist, dist)
        return has, qi, sd, sd
    dots = ((H[:, None, :] - s.P[ic]) * s.N[ic]).sum(-1)
    use = ok & (np.cumsum(ok, axis=1) <= K_VOTE)
    vote = (dots * use).sum(1) / np.maximum(use.sum(1), 1)
    sd_pt = np.where(has & (vote < 0), -dist, dist)
    sd_pl = np.full(n, np.inf)
    if has.any():
        h = np.flatnonzero(has)
        dn = np.nanmedian(np.where(use[h], dots[h], np.nan), axis=1)
        v0 = H[h] - s.P[qi[h]]
        n0 = s.N[qi[h]]
        lat = np.linalg.norm(v0 - (v0 * n0).sum(1, keepdims=True) * n0, axis=1)
        ex = np.maximum(lat - LAT_M, 0.0)
        sd_pl[h] = np.where(ex > 0, np.sqrt(np.maximum(dn, 0.0) ** 2 + ex ** 2), dn)
    return has, qi, sd_pt, sd_pl


def prep(s: Surface, H: np.ndarray, F: np.ndarray) -> dict | None:
    """Phan dat cua toan tu (KD-tree, so vong quan), lam MOT lan cho moi luoi tay x be mat; tham so (tau, tau_g, ...)
    ap sau bang from_prep. None neu tay khong hop le / xa vat."""
    if not np.isfinite(H).all():
        return None
    near = s.tree.query(H, distance_upper_bound=R_CAND)[0] < R_CAND
    if not near.any():
        return None
    Hn = vertex_normals(H, F)
    idx = np.flatnonzero(near)
    has, qi, sd_pt, sd_pl = project(s, H[idx], Hn[idx])
    return dict(idx=idx, has=has, qi=qi, sd_pt=sd_pt, sd_pl=sd_pl)


def empty_out() -> dict:
    return dict(p=np.zeros(NREG), c=np.full((NREG, 3), np.nan), n=np.full((NREG, 3), np.nan), sig=np.full(NREG, np.nan),
                pen=np.zeros(NREG), ci=np.full(NREG, -1, np.int64))


def gaussians(s: Surface, H: np.ndarray, F: np.ndarray, region: np.ndarray, prm: Params) -> dict:
    """Luoi tay (H (778,3), mat F) tren be mat s -> dict p (6,), c (6,3), n (6,3), sig (6,), pen (6,), ci (6,) chi so diem tam."""
    return from_prep(s, prep(s, H, F), region, prm)


def from_prep(s: Surface, pr: dict | None, region: np.ndarray, prm: Params, plane: bool | None = None) -> dict:
    out = empty_out()
    if pr is None:
        return out
    plane = s.plane if plane is None else plane
    idx, has, qi = pr["idx"], pr["has"], pr["qi"]
    sd = pr["sd_pl"] if plane else pr["sd_pt"]
    w = np.where(sd <= prm.tau, 1.0, np.exp(-((sd - prm.tau) / prm.tau_g) ** 2) if prm.tau_g > 0 else 0.0)
    w[~has] = 0.0
    reg = region[idx]
    for k in range(NREG):
        m = reg == k
        if not m.any() or w[m].max() < 1e-3:
            continue
        pk = float(w[m].max())
        sel = m & (w >= 0.5 * pk)
        ww, q, nq = w[sel], s.P[qi[sel]], s.N[qi[sel]]
        cr = (ww[:, None] * q).sum(0) / ww.sum()
        nb = (ww[:, None] * nq).sum(0)
        nb /= max(np.linalg.norm(nb), 1e-12)
        ci = snap(s, cr, nb)
        c = s.P[ci]
        spread = float(np.sqrt((ww * ((q - c) ** 2).sum(1)).sum() / ww.sum()))
        pen = float(max(0.0, -sd[sel].min()))
        a = np.sqrt(R_REG[k] * pen)
        sig = float(np.clip(np.sqrt(spread ** 2 + (a / 2) ** 2), SIG_MIN, SIG_MAX[k]))
        sig = float(np.sqrt(sig ** 2 + prm.sigma_u ** 2))
        out["p"][k], out["c"][k], out["n"][k], out["sig"][k], out["pen"][k], out["ci"][k] = pk, c, s.N[ci], sig, pen, ci
    return out


def snap(s: Surface, x: np.ndarray, nb: np.ndarray) -> int:
    """Chi so diem be mat gan x nhat co phap tuyen cung phia nb (n . nb > 0.5); khong co thi diem gan nhat."""
    dd, ii = s.tree.query(x, k=32)
    ii = ii[np.isfinite(dd)]
    good = ii[(s.N[ii] @ nb) > 0.5]
    return int(good[0] if len(good) else ii[0])


def smooth_track(p: np.ndarray, x: np.ndarray, use: np.ndarray, half: int):
    """Lam muot theo thoi gian TRONG HE GAN VAT (cho cham cua ngon tren vat gan nhu dung yen khi nam on dinh; nhieu tay /
    pose tung khung thi khong). Chi dung thong tin phia du doan.
    p (n, R); x (n, R, m) dai luong di kem cham (tam (3) + sigma ...); use (n,) khung TIN DUOC (pose du doan hop le, health
    du cao). Cua so khung t: cac khung use trong [t - half, t + half].
    p' = trung vi p tren cua so; x' = trung vi tung thanh phan cua x tren cac khung cua so co p >= 0.5. Cua so rong (vd
    khung health thap, xung quanh cung thap) -> giu gia tri cu. -> p', x' (tam chua bam lai len be mat)."""
    import warnings
    from numpy.lib.stride_tricks import sliding_window_view as swv
    if half <= 0:
        return p.copy(), x.copy()
    R, m = p.shape[1], x.shape[2]
    pu = np.where(use[:, None], p, np.nan)
    pw = swv(np.concatenate([np.full((half, R), np.nan), pu, np.full((half, R), np.nan)]), 2 * half + 1, axis=0)
    xu = np.where((use[:, None] & (p >= 0.5))[..., None], x, np.nan)
    xw = swv(np.concatenate([np.full((half, R, m), np.nan), xu, np.full((half, R, m), np.nan)]), 2 * half + 1, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pm, xm = np.nanmedian(pw, -1), np.nanmedian(xw, -1)
    ps = np.where(np.isfinite(pm), pm, p)
    xs = np.where(np.isfinite(xm), xm, x)
    return ps, xs


def heat(s: Surface, gs: list[dict], pmin: float = 0.05) -> np.ndarray:
    """Heat tong tren cac diem cua s: H = 1 - prod_k (1 - p_k exp(-g_k^2 / 2 sigma_k^2)), g = khoang cach trac dia.
    gs: list dict cua gaussians() (vd 2 tay)."""
    src, sig, p = [], [], []
    for g in gs:
        for k in range(NREG):
            if g["p"][k] >= pmin and g["ci"][k] >= 0:
                src.append(g["ci"][k]); sig.append(g["sig"][k]); p.append(g["p"][k])
    Hk = geo_heat(s.G, np.array(src, np.int64), np.array(sig)) if src else np.zeros((0, len(s.P)))
    return 1.0 - np.prod(1.0 - np.array(p)[:, None] * Hk, axis=0) if src else np.zeros(len(s.P))
