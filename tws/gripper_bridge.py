"""Cau noi truong cham tay nguoi -> grasp cua gripper song song mot actuator (2F-85, Hand-E, 2F-140) theo KINEMATIC
(thiet ke v2 muc 3.1 / 3.4, ban toi gian chay tren dam may diem tung phan, CPU).

Tu the gripper: tam c, truc kep u (e_x), huong tiep can a (e_z, dau ngon chi theo +a, gripper di toi theo +a),
e_y = e_z x e_x. Trong he gripper:
  - vet pad (footprint): |y| <= pad_w/2, z trong [z_tip - depth, z_tip], z_tip = pad_l/2 (tam pad o z = 0);
  - khep: moi ma dung o diem ngoai cung cua vat trong vung PAD (|z| <= pad_l/2) -> do mo = x_max - x_min, can tam
    lai theo x (tay may dua tam gripper vao giua); hop le khi 0 < do mo va be rong vat trong ca vet (ke ca than ngon)
    <= hanh trinh, khong diem nao o than ngon nho qua mat pad hon RECESS (than ngon cham truoc), khong co diem vat
    trong than gripper (sau mat long ban kep), va gripper khong xuyen mat do (z thap nhat cua vat = mat do luc bat
    dau cam);
  - tiep xuc: diem trong vet cach mat ma <= DELTA (pad mem ~3 mm) va tren pad; toi da MAX_PATCH diem trai rong ->
    ma sat xoan tu do rong vung cham. Phap tuyen = phap tuyen pad (+-u); non ma sat MU (wrench.primitives).
  - luc: tong luc phap tuyen moi ma <= N (hai ma cung mot actuator) -> N* = luc kep toi thieu (don vi mg) de tao moi
    wrench TWS (quy hoach tuyen tinh). Khong kha thi -> inf.
Bon cach chon grasp (moi cach x 3 gripper):
  pred   : tim trong vung du doan (cap diem ngon cai x ngon khac + truc theo phap tuyen diem trong vung), giu ung vien
           co diem cham cach vung <= D_KEEP, chon kha thi nhat roi N* nho nhat
  gt     : nhu pred nhung vung = GT (gioi han tren cua cau noi khi du doan hoan hao)
  geo    : planner hinh hoc tren toan vat, khong biet nhiem vu (cung bo chon theo TWS)
  direct : dat truc kep qua hai dinh du doan (contact_physics.jaw), chi doi huong tiep can
  itup   : baseline iTuP (Trupin et al., arXiv 2505.01399, Eq. 1-2; KHONG co code goc -> tai hien theo bai): CUNG tap
           ung vien voi geo (cung hat giong), chon argmin C = C_tau + C_s + C_alpha (xem itup_cost), roi cham nhu cac
           cach khac
Do do: found (co grasp hop le kinematic), feas (ti le mau TWS kha thi), nstar (N*, mg; nan neu khong kha thi het),
dh (mm: trung binh khoang cach diem cham gripper -> diem cham GT gan nhat, D_h cua thiet ke), width (m), drift
(1 = khong ung vien nao trong D_KEEP, phai lay ngoai vung).
So do kich thuoc: 2F-85 pad 22 x 37.5 mm theo MuJoCo Menagerie (pad_box1/2); hanh trinh theo datasheet Robotiq;
do sau ngon va than gripper la XAP XI (chua doi chieu ban ve), ghi o day de chinh lai.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree

from tws import contact_physics as PH
from tws import wrench as W

G = 9.81
GRIPPERS = {    # hanh trinh, pad rong x dai, do sau ngon (dau ngon -> mat long ban kep), than (truc kep x truc rong pad x cao)
    "2f85": dict(stroke=0.085, pad_w=0.022, pad_l=0.0375, depth=0.080, body_x=0.090, body_y=0.070, body_h=0.10),
    "hande": dict(stroke=0.050, pad_w=0.020, pad_l=0.025, depth=0.045, body_x=0.080, body_y=0.050, body_h=0.10),
    "2f140": dict(stroke=0.140, pad_w=0.022, pad_l=0.0375, depth=0.110, body_x=0.090, body_y=0.070, body_h=0.10),
}
METHODS = ("pred", "gt", "geo", "direct", "itup")
DELTA, MAX_PATCH, N_ANG, N_SEED, TOP, D_KEEP, N_PRE, TWS_PRE, TABLE_TOL = 0.003, 6, 6, 12, 3, 0.02, 16, 4, 0.002
RECESS = 0.005                 # pad nho khoi than ngon (Menagerie 2F-85: pad box day 8 mm)


def frame(u: np.ndarray, a: np.ndarray) -> np.ndarray:
    """R (3, 3), cot = e_x (truc kep), e_y, e_z (tiep can)."""
    ex = u / np.linalg.norm(u)
    ez = a - (a @ ex) * ex
    ez /= np.linalg.norm(ez)
    return np.stack([ex, np.cross(ez, ex), ez], 1)


def perp_basis(u: np.ndarray):
    t = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, t)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def _spread(q2: np.ndarray, k: int) -> np.ndarray:
    """Chon k chi so trai rong nhat trong mat pad (lay mau xa nhat, bat dau tu diem dau)."""
    if len(q2) <= k:
        return np.arange(len(q2))
    sel = [0]
    d = np.linalg.norm(q2 - q2[0], axis=1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        sel.append(j)
        d = np.minimum(d, np.linalg.norm(q2 - q2[j], axis=1))
    return np.array(sel)


def close(pts: np.ndarray, c: np.ndarray, u: np.ndarray, a: np.ndarray, g: dict, z_sup: float):
    """Khep gripper tai tu the (c, u, a). -> None neu khong hop le, hoac dict(Pp, Pm: diem cham hai ma (G), ex,
    width, center)."""
    R = frame(u, a)
    q = (pts - c) @ R
    z_tip = g["pad_l"] / 2
    z_palm = z_tip - g["depth"]
    foot = (np.abs(q[:, 1]) <= g["pad_w"] / 2) & (q[:, 2] >= z_palm) & (q[:, 2] <= z_tip)
    if foot.sum() < 2:
        return None
    qf = q[foot]
    on_pad = np.abs(qf[:, 2]) <= g["pad_l"] / 2
    if on_pad.sum() < 2:
        return None
    xp, xm = qf[on_pad, 0].max(), qf[on_pad, 0].min()
    width = xp - xm
    # mo du rong de tiep can (ca vung than ngon) va pad nho khoi than ngon RECESS: diem vat o than ngon nho qua mat
    # pad hon RECESS -> than ngon cham truoc pad
    if width <= 0.002 or qf[:, 0].max() - qf[:, 0].min() > g["stroke"]:
        return None
    if qf[:, 0].max() > xp + RECESS or qf[:, 0].min() < xm - RECESS:
        return None
    cx = (xp + xm) / 2
    # than gripper (sau mat long ban kep) khong duoc chua diem vat
    body = (q[:, 2] < z_palm) & (q[:, 2] >= z_palm - g["body_h"]) & (np.abs(q[:, 0] - cx) <= g["body_x"] / 2) \
        & (np.abs(q[:, 1]) <= g["body_y"] / 2)
    if body.any():
        return None
    # khong xuyen mat do: goc than + dau ngon (luc mo het hanh trinh khi tiep can)
    cor = np.array([[cx + sx * g["body_x"] / 2, sy * g["body_y"] / 2, z] for sx in (-1, 1) for sy in (-1, 1)
                    for z in (z_palm, z_palm - g["body_h"])]
                   + [[cx + sx * (g["stroke"] / 2 + 0.01), sy * g["pad_w"] / 2, z_tip] for sx in (-1, 1) for sy in (-1, 1)])
    if (c + cor @ R.T)[:, 2].min() < z_sup - TABLE_TOL:
        return None
    sp = on_pad & (qf[:, 0] >= xp - DELTA)
    sm = on_pad & (qf[:, 0] <= xm + DELTA)
    Pp, Pm = qf[sp], qf[sm]
    Pp, Pm = Pp[_spread(Pp[:, 1:], MAX_PATCH)], Pm[_spread(Pm[:, 1:], MAX_PATCH)]
    to_g = lambda Q: c + Q @ R.T                             # noqa: E731
    return dict(Pp=to_g(Pp), Pm=to_g(Pm), ex=R[:, 0], ez=R[:, 2], width=float(width), center=c + cx * R[:, 0])


def jaw_required(Pp, Pm, ex, w: np.ndarray, L: float) -> float:
    """Luc phap tuyen toi da moi ma (tren don vi khoi luong) de tao wrench w; inf neu khong tao duoc."""
    Wp = W.primitives(Pp, np.tile(ex, (len(Pp), 1)), L)      # ma +x day vat theo -x: phap tuyen ngoai cua vat = +x
    Wm = W.primitives(Pm, np.tile(-ex, (len(Pm), 1)), L)
    K = Wp.shape[1]
    Wa = np.concatenate([Wp, Wm]).reshape(-1, 6)
    n = len(Wa)
    A_ub = np.zeros((2, n + 1))
    A_ub[0, :len(Pp) * K] = 1.0
    A_ub[1, len(Pp) * K:n] = 1.0
    A_ub[:, -1] = -1.0
    r = linprog(np.r_[np.zeros(n), 1.0], A_ub=A_ub, b_ub=np.zeros(2), A_eq=np.c_[Wa.T, np.zeros(6)], b_eq=w,
                bounds=[(0, None)] * (n + 1), method="highs")
    return float(r.x[-1]) if r.status == 0 else np.inf


def score(gr: dict, tws: np.ndarray, L: float):
    s = np.array([jaw_required(gr["Pp"], gr["Pm"], gr["ex"], w, L) for w in tws])
    ok = np.isfinite(s)
    return float(ok.mean()), (float(s.max() / G) if ok.all() else np.inf)


def region(f: np.ndarray) -> np.ndarray:
    m = f.max()
    if m < PH.THR:
        return np.argsort(-f, kind="stable")[:5]
    return np.flatnonzero(f >= max(PH.THR, 0.5 * m))


def seed_lines(pts, nrm, A: np.ndarray, B: np.ndarray, rng, n: int = N_SEED):
    """Duong khep (diem tren duong, truc u): n/2 cap a in A, b in B (truc qua hai diem), n/2 diem s in A u B (truc theo
    phap tuyen trong tai s)."""
    out = []
    for _ in range(n // 2):
        i, j = int(rng.choice(A)), int(rng.choice(B))
        d = pts[j] - pts[i]
        if np.linalg.norm(d) > 0.005:
            out.append(((pts[i] + pts[j]) / 2, d / np.linalg.norm(d)))
    U = np.union1d(A, B)
    for _ in range(n - n // 2):
        s = int(rng.choice(U))
        out.append((pts[s], -nrm[s]))
    return out


def search(pts, nrm, lines, g, tws, L, z_sup, near: np.ndarray | None):
    """Thu moi duong khep x N_ANG huong tiep can -> grasp hop le; near (M, 3): vung can o gan (D_KEEP) hoac None.
    Chon: kha thi tren nhieu mau TWS nhat, roi N* nho nhat (so loai bang TWS_PRE mau, top TOP danh gia du)."""
    cands = candidates(pts, lines, g, z_sup)
    if not cands:
        return None, 0
    drift = 0
    if near is not None and len(near):
        tree = cKDTree(near)
        dist = [float(tree.query(np.r_[gr["Pp"], gr["Pm"]])[0].mean()) for gr in cands]
        keep = [gr for gr, d in zip(cands, dist) if d <= D_KEEP]
        drift = int(not keep)
        cands = keep or cands
    cands = cands[:N_PRE]
    pre = [score(gr, tws[:TWS_PRE], L) for gr in cands]
    order = sorted(range(len(cands)), key=lambda i: (-pre[i][0], pre[i][1]))[:TOP]
    full = [(score(cands[i], tws, L), cands[i]) for i in order]
    (fe, ns), best = max(full, key=lambda x: (x[0][0], -x[0][1]))
    return dict(best, feas=fe, nstar=ns, drift=drift), len(cands)


def candidates(pts, lines, g, z_sup) -> list:
    out = []
    for p0, u in lines:
        e1, e2 = perp_basis(u)
        for k in range(N_ANG):
            th = 2 * np.pi * k / N_ANG
            gr = close(pts, p0, u, np.cos(th) * e1 + np.sin(th) * e2, g, z_sup)
            if gr is not None:
                out.append(gr)
    return out


def interaction_normal(tws: np.ndarray) -> np.ndarray:
    """Huong tuong tac n cho C_alpha: truc chinh cua luc trong TWS (vecto rieng lon nhat cua sum F F^T). Du lieu mau
    khong co san phap tuyen tiep xuc dung cu - vat dich nhu iTuP lay tu VLM, nen day la xap xi."""
    F = tws[:, :3]
    return np.linalg.eigh(F.T @ F)[1][:, -1]


def itup_cost(cands: list, tws: np.ndarray, L: float) -> np.ndarray:
    """Chi phi iTuP (Eq. 2) cho tung ung vien, tren cac mau TWS (thay cho xung va cham theo quy dao cua bai):
      C_tau = max_t || (I - u u^T) tau_g(t) ||,  tau_g = tau - p_g x F (mo men gripper phai tao quanh tam kep p_g)
      C_s   = max_t max(0, ||F_t|| - MU ||F_n||),  F_n = (F . u) u, F_t = F - F_n  (u = phap tuyen pad = truc kep)
      C_alpha = goc(u, n) khong dau, n = interaction_normal(tws)
    Bai khong cho w_tau, w_s, w_alpha -> moi so hang chia trung vi tren tap ung vien, trong so bang nhau."""
    F, tau = tws[:, :3], tws[:, 3:] * L
    n = interaction_normal(tws)
    C = np.zeros((len(cands), 3))
    for i, gr in enumerate(cands):
        u, p = gr["ex"], gr["center"]
        tg = tau - np.cross(p, F)
        C[i, 0] = np.linalg.norm(tg - np.outer(tg @ u, u), axis=1).max()
        Fn = F @ u
        C[i, 1] = np.maximum(0.0, np.linalg.norm(F - np.outer(Fn, u), axis=1) - W.MU * np.abs(Fn)).max()
        C[i, 2] = np.arccos(np.clip(abs(u @ n), 0.0, 1.0))
    med = np.median(C, 0)
    return (C / np.where(med > 1e-9, med, 1.0)).sum(1)


def pose_of(res: dict) -> list:
    """Tu the grasp da chon (cho mo phong): [tam kep (3), truc kep e_x (3), huong tiep can e_z (3), do mo (m)]."""
    return [*map(float, res["center"]), *map(float, res["ex"]), *map(float, res["ez"]), float(res["width"])]


def bridge(pts, nrm, pred: np.ndarray, y: np.ndarray, tws: np.ndarray, L: float, seed: int = 0,
           keep_pose: bool = False) -> dict:
    """pred (K, N, 3) hoac (N, 3) -> truong trung binh K mau lam vung dan duong. Cot br_<cach>_<gripper>_<do do>.
    keep_pose: them br_<cach>_<gripper>_pose = pose_of(grasp) (khong doi cac do do khac)."""
    tws = tws[PH.extreme_samples(tws, PH.MAX_TWS)]
    f = (pred[None] if pred.ndim == 2 else pred).mean(0)
    z_sup = float(pts[:, 2].min())
    gt_pts = pts[(y >= PH.THR).any(1)]
    gt_tree = cKDTree(gt_pts) if len(gt_pts) else None
    A = PH._neighbors(pts)
    out = dict(br_gt_valid=float(y[:, 0].max() >= PH.THR and y[:, 1].max() >= PH.THR))
    all_idx = np.arange(len(pts))
    for gi, (gname, g) in enumerate(GRIPPERS.items()):
        for mi, m in enumerate(METHODS):
            rng = np.random.default_rng([seed, gi, mi])
            if m == "pred":
                Ra, Rb = region(f[:, 0]), region(f[:, 1])
                res, n = search(pts, nrm, seed_lines(pts, nrm, Ra, Rb, rng), g, tws, L, z_sup, pts[np.union1d(Ra, Rb)])
            elif m == "gt":
                if out["br_gt_valid"] == 0:
                    res, n = None, 0
                else:
                    Ra, Rb = region(y[:, 0]), region(y[:, 1])
                    res, n = search(pts, nrm, seed_lines(pts, nrm, Ra, Rb, rng), g, tws, L, z_sup,
                                    pts[np.union1d(Ra, Rb)])
            elif m == "geo":
                res, n = search(pts, nrm, seed_lines(pts, nrm, all_idx, all_idx, rng), g, tws, L, z_sup, None)
            elif m == "itup":                                  # cung ung vien voi geo (cung dong ngau nhien)
                rg = np.random.default_rng([seed, gi, METHODS.index("geo")])
                cs = candidates(pts, seed_lines(pts, nrm, all_idx, all_idx, rg), g, z_sup)
                if cs:
                    best = cs[int(np.argmin(itup_cost(cs, tws, L)))]
                    fe, ns = score(best, tws, L)
                    res, n = dict(best, feas=fe, nstar=ns, drift=0), len(cs)
                else:
                    res, n = None, 0
            else:
                ja, jb = PH.jaw(pts, nrm, A, f[:, 0]), PH.jaw(pts, nrm, A, f[:, 1])
                lines = [] if ja is None or jb is None or np.linalg.norm(jb[0] - ja[0]) < 0.005 else \
                    [((ja[0] + jb[0]) / 2, (jb[0] - ja[0]) / np.linalg.norm(jb[0] - ja[0]))]
                res, n = search(pts, nrm, lines, g, tws, L, z_sup, None) if lines else (None, 0)
            k = f"br_{m}_{gname}"
            if res is None:
                out.update({f"{k}_found": 0.0, f"{k}_feas": 0.0, f"{k}_nstar": np.nan, f"{k}_dh": np.nan,
                            f"{k}_width": np.nan, f"{k}_drift": np.nan})
                continue
            dh = float(gt_tree.query(np.r_[res["Pp"], res["Pm"]])[0].mean() * 1000) if gt_tree is not None else np.nan
            out.update({f"{k}_found": 1.0, f"{k}_feas": res["feas"],
                        f"{k}_nstar": res["nstar"] if np.isfinite(res["nstar"]) else np.nan, f"{k}_dh": dh,
                        f"{k}_width": res["width"], f"{k}_drift": float(res["drift"])})
            if keep_pose:
                out[f"{k}_pose"] = pose_of(res)
    return out


# ------------------------------------------------------------------ rang buoc huong co tay (nguoi dung yeu cau 19/11/2026)
# Huong tiep can cua gripper (end-effector -> tam diem cham cua gripper, truc e_z) phai gan huong tu CO TAY NGUOI toi diem
# gap (lay luc nguoi bat dau cam, he vat luc t0): nhu robot dua tay vao tu phia nguoi da dua tay vao. Chi dung khi co demo
# (setting B / danh gia bam demo). Mac dinh cua bridge() KHONG doi.
WRIST_MAX_DEG = (30.0, 60.0)          # nguong lan luot; khong co ung vien nao -> bo rang buoc (ghi wdrift)
WRIST_OFFS_DEG = (0.0, -15.0, 15.0, -30.0, 30.0)
N_SEED_WRIST = 16


def wrist_angle(gr: dict, wrist: np.ndarray) -> float:
    """Goc (do) giua truc tiep can e_z cua grasp va huong co tay -> tam kep."""
    d = gr["center"] - wrist
    d = d / max(np.linalg.norm(d), 1e-9)
    return float(np.degrees(np.arccos(np.clip(gr["ez"] @ d, -1.0, 1.0))))


def candidates_wrist(pts, lines, g, z_sup, wrist: np.ndarray) -> list:
    """Moi duong khep (p0, u): huong tiep can = hinh chieu cua (p0 - co tay) len mat phang vuong goc u, xoay quanh u
    WRIST_OFFS_DEG; bo duong khep gan song song huong co tay (khong the can)."""
    out = []
    for p0, u in lines:
        d = p0 - wrist
        a0 = d - (d @ u) * u
        if np.linalg.norm(a0) < 0.3 * max(np.linalg.norm(d), 1e-9):     # u lech huong co tay < ~17 do
            continue
        a0 /= np.linalg.norm(a0)
        b0 = np.cross(u, a0)
        for ph in np.radians(WRIST_OFFS_DEG):
            gr = close(pts, p0, u, np.cos(ph) * a0 + np.sin(ph) * b0, g, z_sup)
            if gr is not None:
                gr["wang"] = wrist_angle(gr, wrist)
                out.append(gr)
    return out


def search_wrist(pts, nrm, lines, g, tws, L, z_sup, near, wrist, lines_free=None):
    """Nhu search(), nhung ung vien sinh theo huong co tay va loc goc <= nguong (30 roi 60 do); khong co ung vien nao
    -> search() khong rang buoc tren lines_free (wdrift = 2)."""
    cands = candidates_wrist(pts, lines, g, z_sup, wrist)
    for lev, lim in enumerate(WRIST_MAX_DEG):
        cs = [gr for gr in cands if gr["wang"] <= lim]
        if not cs:
            continue
        drift = 0
        if near is not None and len(near):
            tree = cKDTree(near)
            dist = [float(tree.query(np.r_[gr["Pp"], gr["Pm"]])[0].mean()) for gr in cs]
            keep = [gr for gr, dd in zip(cs, dist) if dd <= D_KEEP]
            drift = int(not keep)
            cs = keep or cs
        cs = cs[:N_PRE]
        pre = [score(gr, tws[:TWS_PRE], L) for gr in cs]
        order = sorted(range(len(cs)), key=lambda i: (-pre[i][0], pre[i][1]))[:TOP]
        full = [(score(cs[i], tws, L), cs[i]) for i in order]
        (fe, ns), best = max(full, key=lambda x: (x[0][0], -x[0][1]))
        return dict(best, feas=fe, nstar=ns, drift=drift, wdrift=lev), len(cs)
    res, n = search(pts, nrm, lines_free if lines_free is not None else lines, g, tws, L, z_sup, near)
    if res is not None:
        res = dict(res, wang=wrist_angle(res, wrist), wdrift=2)
    return res, n


def bridge_wrist(pts, nrm, pred: np.ndarray, y: np.ndarray, tws: np.ndarray, L: float, wrist: np.ndarray, seed: int = 0,
                 methods=("pred", "gt", "geo")) -> dict:
    """Nhu bridge() cho pred / gt / geo nhung co rang buoc huong co tay; cot br_<cach>w_<gripper>_<do do> them wang
    (goc tiep can - huong co tay, do) va wdrift (0: <= 30 do, 1: <= 60 do, 2: bo rang buoc); luon kem _pose."""
    tws = tws[PH.extreme_samples(tws, PH.MAX_TWS)]
    f = (pred[None] if pred.ndim == 2 else pred).mean(0)
    z_sup = float(pts[:, 2].min())
    gt_pts = pts[(y >= PH.THR).any(1)]
    gt_tree = cKDTree(gt_pts) if len(gt_pts) else None
    all_idx = np.arange(len(pts))
    out = dict(br_gt_valid=float(y[:, 0].max() >= PH.THR and y[:, 1].max() >= PH.THR))
    for gi, (gname, g) in enumerate(GRIPPERS.items()):
        for mi, m in enumerate(METHODS):
            if m not in methods:
                continue
            rng = np.random.default_rng([seed, gi, mi, 7])
            rng0 = np.random.default_rng([seed, gi, mi])                 # cung dong ngau nhien voi bridge() (du phong)
            if m == "pred":
                Ra, Rb = region(f[:, 0]), region(f[:, 1])
                near = pts[np.union1d(Ra, Rb)]
            elif m == "gt":
                if out["br_gt_valid"] == 0:
                    Ra = None
                else:
                    Ra, Rb = region(y[:, 0]), region(y[:, 1])
                    near = pts[np.union1d(Ra, Rb)]
            else:
                Ra, Rb, near = all_idx, all_idx, None
            res = None
            if Ra is not None:
                lines = seed_lines(pts, nrm, Ra, Rb, rng, N_SEED_WRIST)
                res, _ = search_wrist(pts, nrm, lines, g, tws, L, z_sup, near, wrist,
                                      lines_free=seed_lines(pts, nrm, Ra, Rb, rng0))
            k = f"br_{m}w_{gname}"
            if res is None:
                out.update({f"{k}_found": 0.0, f"{k}_feas": 0.0, f"{k}_nstar": np.nan, f"{k}_dh": np.nan,
                            f"{k}_width": np.nan, f"{k}_drift": np.nan, f"{k}_wang": np.nan, f"{k}_wdrift": np.nan})
                continue
            dh = float(gt_tree.query(np.r_[res["Pp"], res["Pm"]])[0].mean() * 1000) if gt_tree is not None else np.nan
            out.update({f"{k}_found": 1.0, f"{k}_feas": res["feas"],
                        f"{k}_nstar": res["nstar"] if np.isfinite(res["nstar"]) else np.nan, f"{k}_dh": dh,
                        f"{k}_width": res["width"], f"{k}_drift": float(res["drift"]), f"{k}_wang": res["wang"],
                        f"{k}_wdrift": float(res["wdrift"]), f"{k}_pose": pose_of(res)})
    return out


# ------------------------------------------------------------------ them rang buoc TRUC KEP theo ngon cai (19/11/2026)
# Truc kep u cua gripper phai gan truc doi ngon cua nguoi h (ngon cai -> cac ngon khac; dau khong quan trong vi gripper
# doi xung). Chong len rang buoc huong co tay. Muc: 0 = ca hai <= 30 do, 1 = ca hai <= 60 do, 2 = bo truc (chi co tay,
# search_wrist), 3 = bo ca hai. Mac dinh cua bridge() / bridge_wrist() KHONG doi.
AXIS_TILT_DEG = (15.0, 30.0)
N_SEED_AXIS = 12


def axis_angle(gr: dict, h: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(gr["ex"] @ h), 0.0, 1.0))))


def axis_lines(pts, pool: np.ndarray, h: np.ndarray, rng, n: int = N_SEED_AXIS, center=None) -> list:
    """Duong khep qua diem gieo (tam doi ngon + n diem trong pool), truc = h va h nghieng 15 / 30 do theo 4 phia."""
    e1, e2 = perp_basis(h)
    us = [h]
    for t in np.radians(AXIS_TILT_DEG):
        az0 = rng.uniform(0, np.pi / 2)
        for az in az0 + np.arange(4) * np.pi / 2:
            u = np.cos(t) * h + np.sin(t) * (np.cos(az) * e1 + np.sin(az) * e2)
            us.append(u / np.linalg.norm(u))
    seeds = [] if center is None else [np.asarray(center, float)]
    seeds += [pts[int(i)] for i in rng.choice(pool, size=min(n, len(pool)), replace=False)]
    return [(p0, u) for p0 in seeds for u in us]


def bridge_wrist_axis(pts, nrm, pred: np.ndarray, y: np.ndarray, tws: np.ndarray, L: float, wrist: np.ndarray,
                      h: np.ndarray, center: np.ndarray | None = None, seed: int = 0,
                      methods=("pred", "gt", "geo")) -> dict:
    """Nhu bridge_wrist() + rang buoc truc kep ~ truc doi ngon h. Cot br_<cach>wa_<gripper>_<do do> them wang (goc tiep
    can - co tay), uang (goc truc kep - h), wdrift (muc 0..3, xem tren); luon kem _pose. center: tam doi ngon (gieo them)."""
    tws = tws[PH.extreme_samples(tws, PH.MAX_TWS)]
    h = np.asarray(h, float) / np.linalg.norm(h)
    f = (pred[None] if pred.ndim == 2 else pred).mean(0)
    z_sup = float(pts[:, 2].min())
    gt_pts = pts[(y >= PH.THR).any(1)]
    gt_tree = cKDTree(gt_pts) if len(gt_pts) else None
    all_idx = np.arange(len(pts))
    out = dict(br_gt_valid=float(y[:, 0].max() >= PH.THR and y[:, 1].max() >= PH.THR))
    for gi, (gname, g) in enumerate(GRIPPERS.items()):
        for mi, m in enumerate(METHODS):
            if m not in methods:
                continue
            rng = np.random.default_rng([seed, gi, mi, 11])
            rngw = np.random.default_rng([seed, gi, mi, 7])               # cung dong voi bridge_wrist (du phong muc 2)
            rng0 = np.random.default_rng([seed, gi, mi])                  # cung dong voi bridge() (du phong muc 3)
            if m == "pred":
                Ra, Rb = region(f[:, 0]), region(f[:, 1])
                pool, near = np.union1d(Ra, Rb), None
                near = pts[pool]
            elif m == "gt":
                if out["br_gt_valid"] == 0:
                    Ra = None
                else:
                    Ra, Rb = region(y[:, 0]), region(y[:, 1])
                    pool = np.union1d(Ra, Rb)
                    near = pts[pool]
            else:
                Ra, Rb, pool, near = all_idx, all_idx, all_idx, None
            res, lev = None, np.nan
            if Ra is not None:
                cands = candidates_wrist(pts, axis_lines(pts, pool, h, rng, center=center if m != "geo" else None),
                                         g, z_sup, wrist)
                for gr in cands:
                    gr["uang"] = axis_angle(gr, h)
                for lv, lim in enumerate(WRIST_MAX_DEG):
                    cs = [gr for gr in cands if gr["wang"] <= lim and gr["uang"] <= lim]
                    if not cs:
                        continue
                    drift = 0
                    if near is not None and len(near):
                        tree = cKDTree(near)
                        dist = [float(tree.query(np.r_[gr["Pp"], gr["Pm"]])[0].mean()) for gr in cs]
                        keep = [gr for gr, dd in zip(cs, dist) if dd <= D_KEEP]
                        drift = int(not keep)
                        cs = keep or cs
                    # nhieu ung vien hon search(): cham so bo theo TWS_PRE tren toi da 4 * N_PRE, du TOP
                    cs = sorted(cs, key=lambda gr: gr["wang"] + gr["uang"])[:4 * N_PRE]
                    pre = [score(gr, tws[:TWS_PRE], L) for gr in cs]
                    order = sorted(range(len(cs)), key=lambda i: (-pre[i][0], pre[i][1]))[:TOP]
                    full = [(score(cs[i], tws, L), cs[i]) for i in order]
                    (fe, ns), best = max(full, key=lambda x: (x[0][0], -x[0][1]))
                    res, lev = dict(best, feas=fe, nstar=ns, drift=drift), lv
                    break
                if res is None:                                            # bo truc: chi rang buoc co tay
                    res, _ = search_wrist(pts, nrm, seed_lines(pts, nrm, Ra, Rb, rngw, N_SEED_WRIST), g, tws, L,
                                          z_sup, near, wrist, lines_free=seed_lines(pts, nrm, Ra, Rb, rng0))
                    if res is not None:
                        lev = 2 if res["wdrift"] < 2 else 3
                        res = dict(res, uang=axis_angle(res, h))
            k = f"br_{m}wa_{gname}"
            if res is None:
                out.update({f"{k}_found": 0.0, f"{k}_feas": 0.0, f"{k}_nstar": np.nan, f"{k}_dh": np.nan,
                            f"{k}_width": np.nan, f"{k}_drift": np.nan, f"{k}_wang": np.nan, f"{k}_uang": np.nan,
                            f"{k}_wdrift": np.nan})
                continue
            dh = float(gt_tree.query(np.r_[res["Pp"], res["Pm"]])[0].mean() * 1000) if gt_tree is not None else np.nan
            out.update({f"{k}_found": 1.0, f"{k}_feas": res["feas"],
                        f"{k}_nstar": res["nstar"] if np.isfinite(res["nstar"]) else np.nan, f"{k}_dh": dh,
                        f"{k}_width": res["width"], f"{k}_drift": float(res["drift"]), f"{k}_wang": res["wang"],
                        f"{k}_uang": res["uang"], f"{k}_wdrift": float(lev), f"{k}_pose": pose_of(res)})
    return out


# ------------------------------------------------------------------ v2 (nguoi dung yeu cau 19/11/2026, sau video so sanh VRB)
# (1) THU TU UU TIEN: search_wrist() cu loc goc co tay TRUOC, neu khong ung vien nao <= 30 do nam trong vung du doan thi
#     lay luon ung vien NGOAI vung (drift) thay vi noi goc len 60 do -> co tay lan at vung cham (vd am tra 2F-85: vung M1
#     dung, D_h 8 mm, nhung predw ra ngoai vung 27 mm, D_h 49 mm). search_wrist2: trong vung & <= 30 do -> trong vung &
#     <= 60 do -> trong vung, bo co tay -> ngoai vung & <= 30 -> ngoai vung & <= 60 -> bat ky.
# (2) CHON PHIA THEO VI TRI CO TAY: vat to / doi xung (hop, dia, bat, thu nhoi...) co nhieu cho cam hop ly, M1 hay dat
#     vung o phia khac cho nguoi cam (11/47 canh lech > 50 mm). Vung ngon cai va vung ngon khac tach thanh cum (do thi ban
#     kinh SIDE_LINK); gia thuyet grasp = cap (cum ngon cai, cum ngon khac) cach nhau <= SIDE_MAX_OPEN; chon cap co tam
#     GAN CO TAY NGUOI nhat (luc bat dau cam). Chi mot cum moi kenh -> khong doi. Tham so dat truoc, khong chinh theo test.
SIDE_LINK = D_KEEP
SIDE_MIN_PTS = 3
SIDE_MAX_OPEN = 0.15


def _clusters(pts, idx, r: float = SIDE_LINK, min_pts: int = SIDE_MIN_PTS) -> list:
    """Cum lien thong (canh: hai diem cach <= r) cua tap chi so idx; bo cum < min_pts diem (neu con cum khac)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.asarray(idx)
    if len(idx) <= 1:
        return [idx]
    P = cKDTree(pts[idx]).query_pairs(r, output_type="ndarray")
    A = coo_matrix((np.ones(len(P)), (P[:, 0], P[:, 1])), shape=(len(idx), len(idx)))
    n, lab = connected_components(A, directed=False)
    cl = [idx[lab == k] for k in range(n)]
    big = [c for c in cl if len(c) >= min_pts]
    return big or cl


def side_by_wrist(pts, Ra, Rb, wrist: np.ndarray):
    """-> (Ra', Rb', info): cap cum (ngon cai, ngon khac) co tam gan co tay nhat; info = so cum moi kenh, khoang cach tam
    -> co tay (m), changed (1 neu bo bot vung)."""
    A, B = _clusters(pts, Ra), _clusters(pts, Rb)
    info = dict(nA=len(A), nB=len(B), side_d=np.nan, changed=0)
    if len(A) == 1 and len(B) == 1:
        return Ra, Rb, info
    best = None
    for a in A:
        ca = pts[a].mean(0)
        for b in B:
            cb = pts[b].mean(0)
            if np.linalg.norm(ca - cb) > SIDE_MAX_OPEN:
                continue
            d = float(np.linalg.norm((ca + cb) / 2 - wrist))
            if best is None or d < best[0]:
                best = (d, a, b)
    if best is None:
        return Ra, Rb, info
    info.update(side_d=best[0], changed=int(len(best[1]) < len(Ra) or len(best[2]) < len(Rb)))
    return best[1], best[2], info


def _pick(cs: list, tws, L) -> dict:
    cs = cs[:N_PRE]
    pre = [score(gr, tws[:TWS_PRE], L) for gr in cs]
    order = sorted(range(len(cs)), key=lambda i: (-pre[i][0], pre[i][1]))[:TOP]
    full = [(score(cs[i], tws, L), cs[i]) for i in order]
    (fe, ns), best = max(full, key=lambda x: (x[0][0], -x[0][1]))
    return dict(best, feas=fe, nstar=ns)


def search_wrist2(pts, nrm, lines, g, tws, L, z_sup, near, wrist, lines_free):
    """Nhu search_wrist() nhung UU TIEN VUNG truoc goc co tay (xem (1)). drift = 1 neu ngoai vung, wdrift = 0 / 1 / 2."""
    cands = candidates_wrist(pts, lines, g, z_sup, wrist)
    free = candidates(pts, lines_free, g, z_sup)
    for gr in free:
        gr["wang"] = wrist_angle(gr, wrist)
    tree = cKDTree(near) if near is not None and len(near) else None
    for gr in cands + free:
        gr["dreg"] = float(tree.query(np.r_[gr["Pp"], gr["Pm"]])[0].mean()) if tree is not None else 0.0
    inr = [gr for gr in cands if gr["dreg"] <= D_KEEP]
    steps = [([gr for gr in inr if gr["wang"] <= WRIST_MAX_DEG[0]], 0, 0),
             ([gr for gr in inr if gr["wang"] <= WRIST_MAX_DEG[1]], 0, 1),
             ([gr for gr in free + cands if gr["dreg"] <= D_KEEP], 0, 2),
             ([gr for gr in cands if gr["wang"] <= WRIST_MAX_DEG[0]], 1, 0),
             ([gr for gr in cands if gr["wang"] <= WRIST_MAX_DEG[1]], 1, 1),
             (free + cands, 1, 2)]
    for cs, drift, lev in steps:
        if cs:
            return dict(_pick(cs, tws, L), drift=drift, wdrift=lev), len(cs)
    return None, 0


def bridge_wrist2(pts, nrm, pred: np.ndarray, y: np.ndarray, tws: np.ndarray, L: float, wrist: np.ndarray, seed: int = 0,
                  methods=("pred", "gt"), side: bool = True, tag: str = "w2") -> dict:
    """bridge_wrist() ban sua: thu tu uu tien (1) + (neu side) chon phia theo vi tri co tay (2). Cung dong ngau nhien voi
    bridge_wrist() (side=False -> cung ung vien, chi khac thu tu uu tien). Cot br_<cach><tag>_<gripper>_<do do> them wang,
    wdrift, drift, dreg (mm), nA / nB (so cum), side_d (m), side_changed; luon kem _pose."""
    tws = tws[PH.extreme_samples(tws, PH.MAX_TWS)]
    f = (pred[None] if pred.ndim == 2 else pred).mean(0)
    z_sup = float(pts[:, 2].min())
    gt_pts = pts[(y >= PH.THR).any(1)]
    gt_tree = cKDTree(gt_pts) if len(gt_pts) else None
    out = dict(br_gt_valid=float(y[:, 0].max() >= PH.THR and y[:, 1].max() >= PH.THR))
    for gi, (gname, g) in enumerate(GRIPPERS.items()):
        for mi, m in enumerate(METHODS):
            if m not in methods:
                continue
            assert m in ("pred", "gt"), "v2 chi cho cach co vung (pred / gt)"
            rng = np.random.default_rng([seed, gi, mi, 7])
            rng0 = np.random.default_rng([seed, gi, mi])
            k = f"br_{m}{tag}_{gname}"
            Ra = None
            if m == "pred":
                Ra, Rb = region(f[:, 0]), region(f[:, 1])
            elif out["br_gt_valid"] == 1:
                Ra, Rb = region(y[:, 0]), region(y[:, 1])
            info = dict(nA=np.nan, nB=np.nan, side_d=np.nan, changed=np.nan)
            res = None
            if Ra is not None:
                if side:
                    Ra, Rb, info = side_by_wrist(pts, Ra, Rb, wrist)
                near = pts[np.union1d(Ra, Rb)]
                res, _ = search_wrist2(pts, nrm, seed_lines(pts, nrm, Ra, Rb, rng, N_SEED_WRIST), g, tws, L, z_sup,
                                       near, wrist, seed_lines(pts, nrm, Ra, Rb, rng0))
            extra = {f"{k}_nA": info["nA"], f"{k}_nB": info["nB"], f"{k}_side_d": info["side_d"],
                     f"{k}_side_changed": info["changed"]}
            if res is None:
                out.update({f"{k}_found": 0.0, f"{k}_feas": 0.0, f"{k}_nstar": np.nan, f"{k}_dh": np.nan,
                            f"{k}_width": np.nan, f"{k}_drift": np.nan, f"{k}_wang": np.nan, f"{k}_wdrift": np.nan,
                            f"{k}_dreg": np.nan, **extra})
                continue
            dh = float(gt_tree.query(np.r_[res["Pp"], res["Pm"]])[0].mean() * 1000) if gt_tree is not None else np.nan
            out.update({f"{k}_found": 1.0, f"{k}_feas": res["feas"],
                        f"{k}_nstar": res["nstar"] if np.isfinite(res["nstar"]) else np.nan, f"{k}_dh": dh,
                        f"{k}_width": res["width"], f"{k}_drift": float(res["drift"]), f"{k}_wang": res["wang"],
                        f"{k}_wdrift": float(res["wdrift"]), f"{k}_dreg": res["dreg"] * 1000, f"{k}_pose": pose_of(res),
                        **extra})
    return out
