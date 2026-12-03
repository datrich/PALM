"""Du lieu cho mo hinh M (docs/05 muc 4.2): ContactSet cua M1 (cung view, nhieu, he, TWS) nhung
  - NHAN y (N, 3) = heat quan trong theo nhom vung tay (ngon cai / cac ngon khac / long ban tay) tu tam D-GT (he G),
    tinh tren TOAN BO diem luoi roi lay theo chi so diem cua item (khop tuyet doi voi point cloud mang thay);
  - them FLOW_DIM kenh luong 3D tung diem (flow=True): voi r = diem so voi goc item (= khoi tam UOC LUONG, khong dung GT),
    a_p(t) = (a_c - g)(t) + alpha x r + omega x (omega x r) tren cac khung dang cam (he item):
    [trung binh_t a_p / g (3), max_t |a_p| / g (1)]. Khong dung diem cham tay (M khong thay tay).
Cung: centers_from_heat (heat du doan -> tam, cung dinh dang physics.CENTER_DT de dung chung select.py).
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from palm.grasp import physics as P
from palm.grasp.eval_analytic import IMP
from palm.grasp.motion_cache import OUT as MOTION
from tws import contact_data as D
from tws import wrench as W

GROUPS = ((0,), (1, 2, 3, 4), (5,))
FLOW_DIM = 4
HAND_DIM = 4                     # ban do cham 3 nhom (cai / ngon khac / long ban tay) + gan tay (docs/05 muc 15)
HAND_SIG = (0.003, 0.015)        # sigma tam cham khi ve ban do (m)
HAND_D0 = 0.02                   # thang khoang cach toi khop tay: exp(-d / 2 cm)
HAND_MAXF = 24                   # so khung toi da dung cho khoang cach toi tay (trung vi qua khung)
ERR_FILE = MOTION.parent / "hand_err_dev_v2.json"
HANDC = MOTION.parent / "handc"
# Tang cuong KIEU RIG (muc B, docs/05 muc 15.3), chi khi huan luyen, xac suat perc_aug moi item:
RIGVIS = MOTION.parent / "vis_rig"   # palm.grasp.rig_vis: 6 vi tri dat x 4 camera rig co dinh
RIG_F = 615.0                        # tieu cu camera rig (px) cho mo hinh nhieu D435
WIN = (15, 45)                       # cua so khung dang cam (nhan thuc 'lift' ~30 khung; huan luyen ~76)
MOT_SIG = 0.38                       # nhieu cong / truc cho omega, alpha = MOT_SIG x trung vi |.| (do: |.| nhan thuc ~1.2 x GT)


def load_err(path: Path = ERR_FILE) -> dict:
    """Tham so loi giai doan 2 do tren dev (hand_err.py) -> xac suat mat ca doan q, mat tung khung f, bao nham, lech tam."""
    e = json.loads(Path(path).read_text(encoding="utf8"))
    out = dict(q=np.zeros(6), f=np.zeros(6), fpr=np.zeros(6), off=[], hand_mm=e.get("hand_vert_err_mm", {}).get("med", 9.0))
    for r, k in enumerate(("thumb", "index", "middle", "ring", "little", "palm")):
        g = e["region"][k]
        mf = np.asarray(g["miss_frac"], float)
        q = float(np.mean(mf >= 0.99)) if len(mf) else 0.0
        miss = 1.0 - g["recall"]
        out["q"][r], out["f"][r] = q, max(0.0, (miss - q) / max(1 - q, 1e-6))
        out["fpr"][r] = g["fpr"]
        o = np.asarray(g["off_all_mm"], float)
        out["off"].append(o[np.isfinite(o)] / 1000.0 if np.isfinite(o).any() else np.array([0.005]))
    return out


def augment_contacts(rec: dict, joints: np.ndarray, q: np.ndarray, rng: np.random.Generator, lam: float, err: dict):
    """Mo phong loi giai doan 2 tren cac ban ghi cham GT (he item): rec = dict(ct, cp, cf, cs) (moi ban ghi = mot vung
    tay o mot khung). lam = cuong do (0: khong doi). Sot ca doan (theo vung), sot tung khung, lech tam (thien lech theo
    vung + rung tung khung, roi dinh lai len diem gan nhat), bao nham o diem vat gan khop tay nhat."""
    if lam <= 0 or not len(rec["ct"]):
        return rec
    ct, cp, cf, cs = rec["ct"].copy(), rec["cp"].copy(), rec["cf"].copy(), rec["cs"].copy()
    keep = np.ones(len(ct), bool)
    for r in np.unique(cf):
        m = cf == r
        if rng.random() < min(1.0, lam * err["q"][r]):
            keep[m] = False
            continue
        keep[m] &= rng.random(m.sum()) >= min(1.0, lam * err["f"][r])
        mag = rng.choice(err["off"][r]) * lam
        d = rng.standard_normal(3)
        bias = 0.7 * mag * d / (np.linalg.norm(d) + 1e-12)
        cp[m] += bias + rng.standard_normal((m.sum(), 3)) * (0.3 * mag / np.sqrt(3))
    ct, cp, cf, cs = ct[keep], cp[keep], cf[keep], cs[keep]
    # bao nham: o khung t, vung r chua bat -> them tai diem vat gan khop tay gan vat nhat (<= 25 mm)
    tree = cKDTree(q)
    add = []
    nT = len(joints)
    pr = np.clip(lam * err["fpr"], 0, 1)
    if pr.sum() > 0 and nT:
        n_fp = rng.binomial(nT * 6, float(pr.mean()))
        for _ in range(n_fp):
            t = int(rng.integers(nT))
            d, j = tree.query(joints[t])
            k = int(np.argmin(d))
            if d[k] <= 0.025:
                r = int(rng.choice(6, p=pr / pr.sum()))
                add.append((t, q[j[k]], r, 0.006))
    if add:
        ct = np.r_[ct, [a[0] for a in add]].astype(ct.dtype)
        cp = np.r_[cp, np.stack([a[1] for a in add])]
        cf = np.r_[cf, [a[2] for a in add]].astype(cf.dtype)
        cs = np.r_[cs, [a[3] for a in add]].astype(cs.dtype)
    if len(cp):
        cp = q[tree.query(cp)[1]]                     # tam cham nhan thuc nam tren be mat cloud
    return dict(ct=ct, cp=cp, cf=cf, cs=cs)


def augment_joints(joints: np.ndarray, rng: np.random.Generator, lam: float, err: dict) -> np.ndarray:
    if lam <= 0 or not len(joints):
        return joints
    s = lam * err["hand_mm"] / 1000.0
    J = joints + rng.standard_normal(joints.shape) * (s / np.sqrt(3)) + rng.standard_normal((1, 1, 3)) * (0.5 * s / np.sqrt(3))
    bad = rng.random(len(J)) < 0.05 * lam
    if bad.any():
        d = rng.standard_normal((bad.sum(), 1, 3))
        J[bad] += d / np.linalg.norm(d, axis=2, keepdims=True) * rng.uniform(0.05, 0.25, (bad.sum(), 1, 1))
    return J


def hand_feats(q: np.ndarray, nq: np.ndarray, rec: dict, joints: np.ndarray, n_frames: int) -> np.ndarray:
    """q, nq: diem / phap tuyen item (N,3); rec: ban ghi cham (he item: ct, cp, cf, cs); joints (T,21,3) he item.
    -> (N, 4): [ti le khung cham theo nhom (3, heat Gauss tren mat, cong phap tuyen), exp(-trung vi_t min_j |q - J_tj| / 2 cm)]."""
    N = len(q)
    out = np.zeros((N, HAND_DIM), np.float32)
    if n_frames <= 0:
        return out
    tree = cKDTree(q)
    if len(rec["ct"]):
        H = np.zeros((3, n_frames, N), np.float32)
        gidx = np.array([0, 1, 1, 1, 1, 2])
        nk = nq[tree.query(rec["cp"])[1]]
        for k in range(len(rec["ct"])):
            s = float(np.clip(rec["cs"][k], *HAND_SIG))
            idx = tree.query_ball_point(rec["cp"][k], 3 * s)
            if not idx:
                continue
            idx = np.asarray(idx)
            d2 = ((q[idx] - rec["cp"][k]) ** 2).sum(1)
            h = np.exp(-d2 / (2 * s * s)) * ((nq[idx] @ nk[k]) > P.GATE)
            g, t = gidx[int(rec["cf"][k])], int(rec["ct"][k])
            H[g, t, idx] = np.maximum(H[g, t, idx], h)
        out[:, :3] = H.mean(1).T
    if len(joints):
        sel = np.linspace(0, len(joints) - 1, min(HAND_MAXF, len(joints))).round().astype(int)
        jt = joints[sel].reshape(-1, 3)
        okj = np.isfinite(jt).all(1)
        if okj.any():
            d = np.full((len(sel), N), np.inf)
            for a, s_ in enumerate(sel):
                J = joints[s_]
                J = J[np.isfinite(J).all(1)]
                if len(J):
                    d[a] = cKDTree(J).query(q)[0]
            dm = np.median(d[np.isfinite(d).all(1)], axis=0) if np.isfinite(d).all(1).any() else np.full(N, np.inf)
            out[:, 3] = np.exp(-dm / HAND_D0)
    return out


def label3(pts: np.ndarray, nrm: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Heat theo nhom vung tay, CHUAN HOA theo tam manh nhat cua doan (dinh = 1; giu ti le quan trong tuong doi).
    Ban dau (dinh = I tuyet doi, thuong 0.3 - 0.7, chi 1.5 % diem > 0.2) mang sup ve du doan toan 0 (sigmoid bao hoa,
    gradient Dice mat) -- docs/05 muc 14.4."""
    c = centers[centers["keep"]].copy()
    if len(c) and c["I"].max() > 0:
        c["I"] = c["I"] / c["I"].max()
    y = np.zeros((len(pts), 3), np.float32)
    for k, fg in enumerate(GROUPS):
        m = np.isin(c["finger"], fg)
        if m.any():
            y[:, k] = P.heat(pts, nrm, c[m], only_keep=False)
    return y


def flow_feats(q: np.ndarray, mot, ang: float) -> np.ndarray:
    if mot is None or not len(mot["t"]):
        return np.zeros((len(q), FLOW_DIM), np.float32)
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ mot["A"].astype(np.float64)    # he vat -> he item
    a = mot["acc_g"].astype(np.float64) @ R.T
    w = mot["omega"].astype(np.float64) @ R.T
    al = mot["alpha"].astype(np.float64) @ R.T
    r = q.astype(np.float64)
    ap = a[:, None] + np.cross(al[:, None], r[None]) + np.cross(w[:, None], np.cross(w[:, None], r[None]))   # (T, N, 3)
    return np.c_[ap.mean(0) / W.G, np.linalg.norm(ap, axis=2).max(0)[:, None] / W.G].astype(np.float32)


def body_to_item(x: np.ndarray, A: np.ndarray, ang: float, shift: np.ndarray) -> np.ndarray:
    """He vat (goc = khoi tam, nhu bo dem) -> he item: Rz(ang) (A x - shift) (G: goc = khoi tam luc t0)."""
    c, s = np.cos(ang), np.sin(ang)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return (x @ A.T - shift) @ Rz.T


class ImpSet(D.ContactSet):
    def __init__(self, paths, cfg, seed=0, train=True, extras=False, imp: str = "gt_t0", flow: bool = True,
                 hand: bool = False, hand_aug: float = 0.0, perc_aug: float = 0.0):
        super().__init__(paths, cfg, seed, train, extras)
        self.imp, self.flow, self.hand, self.hand_aug, self.perc_aug = imp, flow, hand, hand_aug, perc_aug
        self.err = load_err() if hand and hand_aug > 0 else None

    def hand_of(self, i: int, key, q: np.ndarray, nq: np.ndarray, ang: float, shift: np.ndarray,
                win: tuple | None = None) -> np.ndarray:
        p = Path(self.paths[i])
        hf = HANDC / p.parent.name / f"{p.stem}.npz"
        if not hf.exists():
            return np.zeros((len(q), HAND_DIM), np.float32)
        z = np.load(hf)
        A = z["A"].astype(np.float64)
        rec = dict(ct=z["ct"].astype(int), cp=body_to_item(z["cp"].astype(np.float64), A, ang, shift),
                   cf=z["cf"].astype(int), cs=z["cs"].astype(np.float64))
        J = z["joints"].astype(np.float64)
        J = body_to_item(J.reshape(-1, 3), A, ang, shift).reshape(J.shape)
        nT = len(z["t"])
        if win is not None and nT > win[1]:                  # cua so khung kieu nhan thuc (cung chi so voi luong 3D)
            s, W = win[0], win[1]
            m = (rec["ct"] >= s) & (rec["ct"] < s + W)
            rec = dict(ct=rec["ct"][m] - s, cp=rec["cp"][m], cf=rec["cf"][m], cs=rec["cs"][m])
            J, nT = J[s:s + W], W
        if self.train and self.hand_aug > 0:
            ep = key[0] if isinstance(key, tuple) else 0
            rng = np.random.default_rng([int(self.seed), int(ep), int(i), 7])
            rec = augment_contacts(rec, J, q, rng, self.hand_aug, self.err)
            J = augment_joints(J, rng, self.hand_aug, self.err)
        return hand_feats(q, nq, rec, J, nT)

    def perc_plan(self, key, i: int, p: Path):
        """Item kieu nhan thuc? -> (rng, (vis rig, cam_X rig) | None, (u, W) cua so) hoac None. Chi khi huan luyen."""
        if not (self.train and self.perc_aug > 0):
            return None
        ep = key[0] if isinstance(key, tuple) else 0
        rng = np.random.default_rng([int(self.seed), int(ep), int(i), 11])
        if rng.random() >= self.perc_aug:
            return None
        rig = None
        rf = RIGVIS / p.parent.name / f"{p.stem}.npz"
        if rf.exists():
            z = np.load(rf)
            k = int(rng.integers(len(z["yaw"])))
            rig = (z["vis"][4 * k:4 * k + 4], z["cam_X"][4 * k:4 * k + 4])
        return rng, rig, (float(rng.random()), int(rng.integers(WIN[0], WIN[1] + 1)))

    def __getitem__(self, key):
        i = key[1] if isinstance(key, tuple) else key
        p = Path(self.paths[i])
        cen = np.load(IMP / self.imp / p.parent.name / f"{p.stem}.npz")["centers_G"]
        rec = dict(shift=np.zeros(3), ang=0.0)
        I = D.I
        ld, s0, r0 = I.load, I.shift_origin, I.rotate_z
        plan = self.perc_plan(key, i, p)
        rig = plan[1] if plan is not None else None

        def load(path):
            d = ld(path)
            d["y"] = label3(d["pts"].astype(np.float64), d["nrm"].astype(np.float64), cen)
            if rig is not None:                              # 4 camera rig co dinh thay cho camera ao
                d["vis"] = np.unpackbits(rig[0], axis=1, count=len(d["pts"])).astype(bool)
                d["cam_X"] = rig[1].astype(d["cam_X"].dtype)
                d["meta"] = dict(d["meta"], views=[f"rig{j}" for j in range(4)])
            return d

        def shift(d, delta):
            rec["shift"] = np.asarray(delta, np.float64)
            return s0(d, delta)

        def rot(d, ang):
            rec["ang"] = float(ang)
            return r0(d, ang)

        I.load, I.shift_origin, I.rotate_z = load, shift, rot
        cfg0, d435 = self.cfg, I.D435
        if rig is not None:                                  # ghep du 4 view rig, nhieu D435 voi tieu cu rig
            self.cfg = replace(cfg0, n_views=4, n_views_min=4)
            I.D435 = dict(d435, focal_px=RIG_F)
        try:
            out = super().__getitem__(key)
        finally:
            I.load, I.shift_origin, I.rotate_z = ld, s0, r0
            self.cfg, I.D435 = cfg0, d435
        win = None
        if plan is not None:
            hf_ = HANDC / p.parent.name / f"{p.stem}.npz"
            nT = len(np.load(hf_)["t"]) if hf_.exists() else 0
            u, W = plan[2]
            if nT > W:
                win = (int(u * (nT - W + 1)), W)
        if self.flow:
            mf = MOTION / p.parent.name / f"{p.stem}.npz"
            mot = np.load(mf) if mf.exists() else None
            if mot is not None and plan is not None:
                mot = {k: mot[k] for k in mot.files}
                if win is not None and len(mot["t"]) == nT:
                    for k in ("t", "acc_g", "omega", "alpha"):
                        mot[k] = mot[k][win[0]:win[0] + win[1]]
                rng = plan[0]
                for k in ("omega", "alpha"):                 # nhieu cua chuyen dong nhan thuc ('fused' + dao ham)
                    x = mot[k].astype(np.float64)
                    if len(x):
                        s = MOT_SIG * float(np.median(np.linalg.norm(x, axis=1)))
                        mot[k] = x + rng.normal(0, s, x.shape)
            out["feat"] = np.concatenate([out["feat"], flow_feats(out["pts"], mot, rec["ang"])], 1).astype(np.float32)
        if self.hand:
            hf = self.hand_of(i, key, out["pts"].astype(np.float64), out["feat"][:, :3].astype(np.float64),
                              rec["ang"], rec["shift"], win)
            out["feat"] = np.concatenate([out["feat"], hf], 1).astype(np.float32)
        out["rec_shift"], out["rec_ang"] = rec["shift"].astype(np.float32), np.float32(rec["ang"])
        return out


def centers_from_heat(pts: np.ndarray, nrm: np.ndarray, H: np.ndarray, thr: float = 0.1, r: float = 0.015,
                      max_k: int = 8) -> np.ndarray:
    """Heat du doan (N, 3) -> tam: cuc dai cuc bo (ban kinh r) cua tung kenh, gia tri >= thr; I = gia tri dinh,
    sigma = physics.sigma_of(I) (cung dinh nghia voi nhan), keep = True."""
    tree = cKDTree(pts)
    out = []
    for ch in range(H.shape[1]):
        h = H[:, ch]
        cand = np.flatnonzero(h >= thr)
        cand = cand[np.argsort(-h[cand])]
        taken = np.zeros(len(pts), bool)
        for j in cand:
            if taken[j]:
                continue
            nb = tree.query_ball_point(pts[j], r)
            taken[nb] = True
            out.append((float(h[j]), ch, j))
    out.sort(key=lambda x: -x[0])
    out = out[:max_k]
    c = np.zeros(len(out), P.CENTER_DT)
    for k, (v, ch, j) in enumerate(out):
        c[k]["mu"], c[k]["n"], c[k]["I"] = pts[j], nrm[j] / max(np.linalg.norm(nrm[j]), 1e-9), v
        c[k]["finger"] = GROUPS[ch][0]
        # sigma tu do trai cua heat quanh dinh (nhan = I exp(-d^2 / 2 sigma^2) tren mat => E_h[d^2] = 2 sigma^2)
        nb = np.asarray(tree.query_ball_point(pts[j], 2 * P.SIG_MAX), np.int64)
        h = H[nb, ch]
        m = (h >= 0.1 * v) & (nrm[nb] @ c[k]["n"] > P.GATE)
        d2 = ((pts[nb[m]] - pts[j]) ** 2).sum(1)
        # cat o h >= 0.1 dinh (r <= 2.146 sigma): E[r^2 | cat] = 0.744 * 2 sigma^2 -> chia sqrt(0.744) = 0.863
        s = np.sqrt((h[m] * d2).sum() / max(2 * h[m].sum(), 1e-12)) / 0.863 if m.sum() >= 3 else P.SIG_MIN
        c[k]["sigma"] = float(np.clip(s, P.SIG_MIN, P.SIG_MAX))
    c["keep"] = True
    c["I_rel"] = c["I"] / max(c["I"].max(), 1e-9) if len(c) else 0.0
    return c
