"""Do do vat ly cho truong cham (ke_hoach_huan_luyen.md muc 5): diem cham lay tu truong co tao duoc wrench nhiem vu?

Tu truong (N, 3) tren cac diem dau vao (he G, goc = khoi tam uoc luong):
  - moi kenh k (ngon cai / ngon khac / long ban tay), diem co truong >= THR gom theo o VOXEL (1 cm) -> mot diem cham:
    tam co trong so, phap tuyen trung binh (phap tuyen uoc luong, huong ra ngoai ve phia camera), suc chiu
    c = tong truong trong o (tran 1) x w_phan (ngon 1, long ban tay 0.5, nhu wrench.W_FINGER / W_PALM);
  - non ma sat N_EDGES canh, MU (wrench.primitives), luc can s cho tung mau TWS (wrench.required, quy hoach tuyen tinh);
  - ti le mau TWS kha thi va s trung vi tren mau kha thi (N/kg o mot diem cong suat 1).
Cung tap diem va mau TWS cho truong du doan va truong GT -> so sanh truc tiep.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from tws import wrench as W

THR, VOXEL, MAX_TWS, N_RAND = 0.2, 0.01, 16, 2
W_PART = (W.W_FINGER, W.W_FINGER, W.W_PALM)


def contacts_from_field(pts: np.ndarray, nrm: np.ndarray, field: np.ndarray, thr: float = THR,
                        voxel: float = VOXEL):
    """-> P (M, 3), N (M, 3) don vi, c (M,), kenh (M,)."""
    P, Nn, C, K = [], [], [], []
    for k in range(field.shape[1]):
        m = field[:, k] >= thr
        if not m.any():
            continue
        p, n, f = pts[m], nrm[m], field[m, k]
        key = np.floor(p / voxel).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        for g in range(inv.max() + 1):
            s = inv == g
            w = f[s]
            nn = (n[s] * w[:, None]).sum(0)
            if np.linalg.norm(nn) < 1e-9:
                continue
            P.append((p[s] * w[:, None]).sum(0) / w.sum())
            Nn.append(nn / np.linalg.norm(nn))
            C.append(min(1.0, float(w.sum())) * W_PART[k])
            K.append(k)
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    return np.array(P), np.array(Nn), np.array(C), np.array(K)


def extreme_samples(tws: np.ndarray, k: int = MAX_TWS, rng: np.random.Generator | None = None) -> np.ndarray:
    """Chi so mau TWS o bien tap (diem tua theo 32 huong co dinh) + bu ngau nhien toi k. lambda* do cac mau bien quyet
    dinh, nen lay mau ngau nhien deu se danh gia lambda* qua cao."""
    if len(tws) <= k:
        return np.arange(len(tws))
    ext = np.unique((tws @ W.directions(32, seed=1).T).argmax(0))[:k]
    rest = np.setdiff1d(np.arange(len(tws)), ext)
    rng = rng or np.random.default_rng(0)
    return np.r_[ext, rng.choice(rest, k - len(ext), replace=False)] if len(ext) < k else ext


def feasibility(P, Nn, c, tws: np.ndarray, L: float) -> dict:
    """tws (S, 6) = [F/m ; tau/(m L)] trong he G (cung goc voi P). -> ti le kha thi, s trung vi (mau kha thi),
    lambda* = 1 / max_t s(t): he so lon nhat de GWS (luc toi da 1 o diem cong suat 1) phu duoc moi wrench quan sat
    (0 neu co mau khong kha thi); lam_p90: ban ben vung 1 / p90(s) (bo 10% mau kho nhat)."""
    if not len(P) or not len(tws):
        return dict(feas=0.0 if len(tws) else np.nan, s_med=np.nan, n_contacts=len(P), lam=0.0, lam_p90=0.0)
    prim = W.primitives(P, Nn, L)
    s = np.array([W.required(prim, c, w) for w in tws])
    ok = np.isfinite(s)
    return dict(feas=float(ok.mean()), s_med=float(np.median(s[ok])) if ok.any() else np.nan, n_contacts=len(P),
                lam=float(1.0 / s.max()) if ok.all() else 0.0,
                lam_p90=float(1.0 / np.percentile(s, 90)) if np.isfinite(np.percentile(s, 90)) else 0.0)


def physics_metrics(pts, nrm, pred: np.ndarray, y: np.ndarray, tws: np.ndarray, L: float,
                    rng: np.random.Generator | None = None) -> dict:
    """pred (K, N, 3) hoac (N, 3); tws (S, 6). Mau du doan tot nhat theo kha thi va trung binh K mau; GT cung dieu kien."""
    tws = tws[extreme_samples(tws, MAX_TWS, rng)]
    pred = pred[None] if pred.ndim == 2 else pred
    g = feasibility(*contacts_from_field(pts, nrm, y)[:3], tws, L)
    ps = [feasibility(*contacts_from_field(pts, nrm, p)[:3], tws, L) for p in pred]
    best = max(range(len(ps)), key=lambda i: (ps[i]["feas"], -np.nan_to_num(ps[i]["s_med"], nan=np.inf)))
    mean = (lambda k: ps[0][k]) if len(ps) == 1 else (lambda k: float(np.mean([p[k] for p in ps])))
    return dict(phys_feas_gt=g["feas"], phys_s_gt=g["s_med"], phys_nc_gt=g["n_contacts"],
                phys_lam_gt=g["lam"], phys_lam90_gt=g["lam_p90"],
                phys_feas=mean("feas"), phys_lam=mean("lam"), phys_lam90=mean("lam_p90"),
                phys_feas_best=ps[best]["feas"], phys_s_best=ps[best]["s_med"], phys_nc=ps[best]["n_contacts"],
                phys_lam_best=max(p["lam"] for p in ps), phys_lam90_best=max(p["lam_p90"] for p in ps))


# ------------------------------------------------------------------ do do CAN SO DIEM (16/11/2026)
# Ly do: truong du doan loang (M2 mot view: ~33% diem >= THR, 799 o cham so voi GT 22.5) lam kha thi bi thoi phong vi
# nhieu diem cham thi de dong luc. O day moi kenh du doan chi giu dung so diem cua GT -> so sanh vi tri, khong so luong.

def topk_binary(field: np.ndarray, n) -> np.ndarray:
    """Truong (N, 3) -> nhi phan: kenh k giu n[k] diem co truong lon nhat (bang nhau thi chi so nho truoc)."""
    out = np.zeros(field.shape, np.float64)
    for k, m in enumerate(n):
        if m > 0:
            out[np.argsort(-field[:, k], kind="stable")[:int(m)], k] = 1.0
    return out


def physics_matched(pts, nrm, pred: np.ndarray, y: np.ndarray, tws: np.ndarray, L: float, seed: int = 0,
                    n_rand: int = N_RAND) -> dict:
    """pred (K, N, 3) hoac (N, 3). n_k = so diem GT >= THR o kenh k. GT nhi phan (diem >= THR), du doan = n_k diem lon
    nhat moi kenh, moc ngau nhien = n_k diem chon deu tren dam may (n_rand lan, hat giong `seed` theo doan). Ca ba deu
    nhi phan nen suc chiu moi o voxel = w_phan: kha thi chi con phu thuoc VI TRI + phap tuyen, cung so diem.
    m_hit = ti le diem chon trung diem GT (o so diem bang nhau: precision = recall); ngau nhien ~ n / N.
    Cung mau TWS bien nhu physics_metrics. Doan khong co diem GT nhin thay (m_n_gt = 0): bo khi tong hop."""
    tws = tws[extreme_samples(tws, MAX_TWS)]
    pred = pred[None] if pred.ndim == 2 else pred
    gt = y >= THR
    n = gt.sum(0)
    tot = int(n.sum())

    def run(f):
        r = feasibility(*contacts_from_field(pts, nrm, f)[:3], tws, L)
        r["hit"] = float((f.astype(bool) & gt).sum() / tot) if tot else np.nan
        return r

    g = run(gt.astype(np.float64))
    ps = [run(topk_binary(p, n)) for p in pred]
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_rand):
        f = np.zeros(y.shape, np.float64)
        for k, m in enumerate(n):
            if m:
                f[rng.choice(len(pts), int(m), replace=False), k] = 1.0
        rs.append(run(f))

    def avg(rows, key):
        return float(np.mean([r[key] for r in rows]))

    return dict(m_n_gt=tot, m_feas_gt=g["feas"], m_lam_gt=g["lam"], m_nc_gt=g["n_contacts"],
                m_feas=avg(ps, "feas"), m_lam=avg(ps, "lam"), m_nc=avg(ps, "n_contacts"), m_hit=avg(ps, "hit"),
                m_feas_best=max(r["feas"] for r in ps), m_lam_best=max(r["lam"] for r in ps),
                m_hit_best=max(r["hit"] for r in ps),
                m_feas_rand=avg(rs, "feas"), m_lam_rand=avg(rs, "lam"), m_nc_rand=avg(rs, "n_contacts"),
                m_hit_rand=avg(rs, "hit"))


# ------------------------------------------------------------------ do do 2 DIEM CHAM (gan gripper 2 ngon, 16/11/2026)
# Ly do: kha thi nhieu diem cham thuong cho phan tan (diem ngau nhien kha thi hon ca GT). Gripper 2 ngon chi co 2 ma:
# lay 1 ma tu kenh ngon cai, 1 ma tu kenh ngon khac; moi ma la mieng dem ban kinh PAD (W.patch -> co ma sat xoan).
R_PEAK, PAD, MAX_W, N_PAIR = 0.01, 0.01, 0.085, 8
COS_FC = float(1.0 / np.sqrt(1.0 + W.MU ** 2))           # cos(atan(mu)): goc nua non ma sat


def _neighbors(pts: np.ndarray) -> csr_matrix:
    """Ma tran ke (N, N): 1 neu hai diem cach nhau <= R_PEAK (ke ca chinh no)."""
    nb = cKDTree(pts).query_ball_point(pts, R_PEAK)
    rows = np.repeat(np.arange(len(pts)), [len(x) for x in nb])
    cols = np.concatenate([np.sort(x) for x in nb]).astype(np.int64)
    return csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(pts), len(pts)))


def jaw(pts, nrm, A: csr_matrix, f: np.ndarray):
    """Mot ma kep tu truong 1 kenh f (N,): dinh khoi luong lan can (A @ f), vi tri = tam co trong so trong ban kinh
    R_PEAK quanh dinh, phap tuyen = trung binh co trong so. None neu truong ~ 0."""
    if f.max() <= 1e-6:
        return None
    i = int(np.argmax(A @ f))
    nb = A.indices[A.indptr[i]:A.indptr[i + 1]]
    w = np.maximum(f[nb], 0.0)
    w = w if w.sum() > 0 else np.ones(len(nb))
    n = (nrm[nb] * w[:, None]).sum(0)
    n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-9 else nrm[i]
    return (pts[nb] * w[:, None]).sum(0) / w.sum(), n


def pair_eval(a, b, tws: np.ndarray, L: float) -> dict:
    """Hai ma (p, n) -> kha thi / lambda* voi TWS (moi ma cong suat 1, mieng dem PAD), doi dinh trong non ma sat,
    do mo (m) va do mo <= MAX_W. Thieu ma -> that bai."""
    if a is None or b is None:
        return dict(feas=0.0, lam=0.0, anti=0.0, width=np.nan, wok=0.0)
    P, Nn, c = W.patch(np.stack([a[0], b[0]]), np.stack([a[1], b[1]]), np.full(2, PAD), np.ones(2))
    r = feasibility(P, Nn, c, tws, L)
    d = b[0] - a[0]
    w = float(np.linalg.norm(d))
    u = d / max(w, 1e-9)
    anti = float((-a[1]) @ u >= COS_FC and b[1] @ u >= COS_FC)
    return dict(feas=r["feas"], lam=r["lam"], anti=anti, width=w, wok=float(w <= MAX_W))


def jaw_err_mm(a, b, g0, g1) -> float:
    """Sai so trung binh hai ma so voi hai ma GT (mm), lay cach ghep tot hon (hai ma gripper doi xung)."""
    if a is None or b is None or g0 is None or g1 is None:
        return np.nan
    e = min(np.linalg.norm(a[0] - g0[0]) + np.linalg.norm(b[0] - g1[0]),
            np.linalg.norm(a[0] - g1[0]) + np.linalg.norm(b[0] - g0[0]))
    return float(500.0 * e)


def antipodal_pair(pts, nrm, i: int):
    """Planner doi dinh thuan hinh hoc (khong biet nhiem vu): tu diem i chon j (do mo 2 PAD .. MAX_W) toi da hoa
    (-n_i) . u + n_j . u, u = huong i -> j."""
    d = pts - pts[i]
    w = np.linalg.norm(d, axis=1)
    ok = (w > 2 * PAD) & (w <= MAX_W)
    if not ok.any():
        return None, None
    u = d[ok] / w[ok, None]
    s = u @ (-nrm[i]) + (nrm[ok] * u).sum(1)
    j = np.flatnonzero(ok)[int(np.argmax(s))]
    return (pts[i], nrm[i]), (pts[j], nrm[j])


def physics_2f(pts, nrm, pred: np.ndarray, y: np.ndarray, tws: np.ndarray, L: float, seed: int = 0,
               n_pair: int = N_PAIR) -> dict:
    """pred (K, N, 3) hoac (N, 3). Ma 1 = kenh ngon cai, ma 2 = kenh ngon khac. So voi: GT (hop le khi ca hai kenh GT
    co diem >= THR: c2_valid), cap ngau nhien va planner doi dinh hinh hoc (n_pair cap, hat giong `seed`).
    c2_err* = sai so vi tri ma so voi GT (mm); *_best tren K mau la chon theo GT (oracle)."""
    tws = tws[extreme_samples(tws, MAX_TWS)]
    pred = pred[None] if pred.ndim == 2 else pred
    A = _neighbors(pts)
    valid = bool(y[:, 0].max() >= THR and y[:, 1].max() >= THR)
    g0, g1 = (jaw(pts, nrm, A, y[:, 0]), jaw(pts, nrm, A, y[:, 1])) if valid else (None, None)
    gt = pair_eval(g0, g1, tws, L) if valid else dict(feas=np.nan, lam=np.nan, anti=np.nan, width=np.nan, wok=np.nan)
    ps, pe = [], []
    for p in pred:
        a, b = jaw(pts, nrm, A, p[:, 0]), jaw(pts, nrm, A, p[:, 1])
        ps.append(pair_eval(a, b, tws, L))
        pe.append(jaw_err_mm(a, b, g0, g1))
    rng = np.random.default_rng(seed)
    rs, re_, aps, ape = [], [], [], []
    for _ in range(n_pair):
        i, j = rng.choice(len(pts), 2, replace=False)
        a, b = (pts[i], nrm[i]), (pts[j], nrm[j])
        rs.append(pair_eval(a, b, tws, L))
        re_.append(jaw_err_mm(a, b, g0, g1))
        a, b = antipodal_pair(pts, nrm, int(rng.integers(len(pts))))
        aps.append(pair_eval(a, b, tws, L))
        ape.append(jaw_err_mm(a, b, g0, g1))

    def avg(rows, k):
        return float(np.nanmean([r[k] for r in rows])) if any(np.isfinite(r[k]) for r in rows) else np.nan

    def m(x):
        return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan

    pe, re_, ape = np.array(pe), np.array(re_), np.array(ape)
    return dict(c2_valid=float(valid),
                c2_gt_feas=gt["feas"], c2_gt_lam=gt["lam"], c2_gt_anti=gt["anti"], c2_gt_width=gt["width"],
                c2_gt_wok=gt["wok"],
                c2_feas=avg(ps, "feas"), c2_lam=avg(ps, "lam"), c2_anti=avg(ps, "anti"), c2_wok=avg(ps, "wok"),
                c2_width=avg(ps, "width"), c2_err=m(pe), c2_feas_best=max(r["feas"] for r in ps),
                c2_err_best=float(np.nanmin(pe)) if np.isfinite(pe).any() else np.nan,
                c2_rand_feas=avg(rs, "feas"), c2_rand_lam=avg(rs, "lam"), c2_rand_anti=avg(rs, "anti"),
                c2_rand_wok=avg(rs, "wok"), c2_rand_err=m(re_),
                c2_ap_feas=avg(aps, "feas"), c2_ap_lam=avg(aps, "lam"), c2_ap_anti=avg(aps, "anti"),
                c2_ap_wok=avg(aps, "wok"), c2_ap_err=m(ape))
