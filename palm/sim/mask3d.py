"""Loc mask theo nguyen tac "vat dich la MOT vat don le" bang do sau: chieu nguoc diem mask cua moi camera len 3D, noi
cac diem cach nhau < R_LINK thanh cum (thanh phan lien thong), vat dich = cum duoc NHIEU CAMERA cung thay nhat (bang nhau:
gan diem goi y nhat, roi nhieu diem nhat). Cum khac (vat nhieu dinh vao mask, ban, vat o xa) bi cat khoi mask.
Dung cho: mask khung dau truoc khi SAM 2 lan truyen (palm.sim.target_id --single_obj) va dung luoi vat (eval_objpose
--recon_filter)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label as ndi_label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

R_LINK, MAX_PTS, MIN_PX, PLANE_TOL, XY_TOL = 0.015, 4000, 150, 0.005, 0.02


def backproject(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, Twc: np.ndarray):
    """-> (P (N,3) he the gioi, v (N,), u (N,)) cho pixel mask co do sau > 0."""
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u]
    p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    return p @ Twc[:3, :3].T + Twc[:3, 3], v, u


def components(P: np.ndarray, r: float = R_LINK) -> np.ndarray:
    """Nhan thanh phan lien thong cua do thi ban kinh r (N,)."""
    if len(P) == 0:
        return np.zeros(0, int)
    pairs = cKDTree(P).query_pairs(r, output_type="ndarray")
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    return connected_components(A, directed=False)[1]


def pick_component(P: np.ndarray, vid: np.ndarray, hint=None, min_pts: int = 30) -> np.ndarray:
    """Chon cum vat dich: (so camera thay, gan goi y, so diem). -> mask bool tren P."""
    lab = components(P)
    best, key = None, None
    for c in np.unique(lab):
        sel = lab == c
        if sel.sum() < min_pts:
            continue
        nv = len(np.unique(vid[sel]))
        dh = 0.0 if hint is None else float(np.min(np.linalg.norm(P[sel] - hint, axis=1)))
        k = (nv, -round(dh, 2), int(sel.sum()))
        if key is None or k > key:
            best, key = sel, k
    return best if best is not None else np.zeros(len(P), bool)


def single_object(masks: dict, deps, K, Twc, hint=None, r: float = R_LINK, min_px: int = MIN_PX, seed: int = 0,
                  plane_z: float | None = None):
    """masks {camera: mask bool}. plane_z: do cao mat do (he the gioi, biet tu rig) -> bo diem <= plane_z + PLANE_TOL
    truoc khi chia cum (mat ban noi vat dich voi vat nhieu / chinh no thanh mot cum). -> (masks da loc, thong tin)."""
    rng = np.random.default_rng(seed)
    Ps, vids = [], []
    full = {}
    for k, m in masks.items():
        P, v, u = backproject(m, deps[k], K, Twc[k])
        full[k] = (P, v, u)                                   # moi diem (ke ca sat mat ban) de quyet dinh tung pixel
        if plane_z is not None:
            up = P[:, 2] > plane_z + PLANE_TOL                # chia cum chi tren diem cao hon mat ban
            P = P[up]
        idx = rng.choice(len(P), min(len(P), MAX_PTS), replace=False) if len(P) else np.zeros(0, int)
        Ps.append(P[idx])
        vids.append(np.full(len(idx), k))
    if not Ps or sum(len(p) for p in Ps) == 0:
        return masks, dict(ok=False)
    P, vid = np.concatenate(Ps), np.concatenate(vids)
    keep = pick_component(P, vid, None if hint is None else np.asarray(hint, float))
    if keep.sum() == 0:
        return masks, dict(ok=False)
    tree = cKDTree(P[keep])
    dense = []                                                # moi diem (cao hon mat ban) thuoc cum, khong lay mau thua
    for k in masks:
        Pk = full[k][0]
        if len(Pk):
            up = Pk[:, 2] > plane_z + PLANE_TOL if plane_z is not None else np.ones(len(Pk), bool)
            q = Pk[up]
            dense.append(q[tree.query(q, distance_upper_bound=r)[0] < r])
    dense = np.concatenate(dense) if dense else P[keep]
    tree = cKDTree(dense)
    tree_xy = cKDTree(dense[:, :2])
    out, frac = {}, {}
    for k, m in masks.items():
        Pk, v, u = full[k]
        # chi CAT pixel ro rang khong phai vat dich: (a) diem cao hon mat ban nhung khong thuoc cum (vat khac);
        # (b) diem mat ban o xa hinh chieu dung cua vat (> XY_TOL). Pixel mat ban sat vat (mep vat: tia do sau trung ban
        # phia sau) duoc giu.
        near = tree.query(Pk, distance_upper_bound=r)[0] < r if len(Pk) else np.zeros(0, bool)
        if plane_z is not None and len(Pk):
            low = Pk[:, 2] <= plane_z + PLANE_TOL
            near |= low & (tree_xy.query(Pk[:, :2], distance_upper_bound=XY_TOL)[0] < XY_TOL)
        kept = np.zeros_like(m)
        kept[v[near], u[near]] = True
        nod = m & (deps[k] <= 0)                              # pixel mask khong co do sau (vat toi / bong mep D435):
        lab, _ = ndi_label(kept | nod)                        # giu ca mang lien thong 2D voi phan da giu
        ids = np.unique(lab[kept])
        kept |= nod & np.isin(lab, ids[ids > 0])
        frac[int(k)] = round(float(kept.sum()) / max(1, int(m.sum())), 3)
        if kept.sum() >= min_px:
            out[k] = kept
    return out, dict(ok=True, kept_frac=frac, n_views_target=int(len(np.unique(vid[keep]))), dropped=[int(k) for k in masks if k not in out])


def filter_points(P: np.ndarray, vid: np.ndarray, hint=None, max_pts: int = 20000, seed: int = 0,
                  plane_z: float | None = None) -> np.ndarray:
    """Cho dung luoi: P (N,3) diem tu nhieu camera / khung, vid (N,) id camera -> mask bool giu cum vat dich
    (bo diem tren / duoi mat do plane_z + PLANE_TOL neu biet)."""
    if len(P) == 0:
        return np.zeros(0, bool)
    up = np.ones(len(P), bool) if plane_z is None else P[:, 2] > plane_z + PLANE_TOL
    if up.sum() == 0:
        return np.ones(len(P), bool)
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(up)
    idx = cand[rng.choice(len(cand), min(len(cand), max_pts), replace=False)]
    keep_s = pick_component(P[idx], vid[idx], hint)
    if keep_s.sum() == 0:
        return np.ones(len(P), bool)
    return up & (cKDTree(P[idx][keep_s]).query(P, distance_upper_bound=R_LINK)[0] < R_LINK)
