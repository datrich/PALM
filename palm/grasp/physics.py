"""Vat ly cua truong diem cham quan trong (docs/05 muc 3).

Quy uoc (giong tws.build.contacts_at / tws.wrench):
  - diem cham p (N,3) trong he PHAN GOC cua vat, goc o khoi tam chung; n (N,3) phap tuyen NGOAI cua vat;
  - wrench nhiem vu w_hat = [F / m ; tau / (m L)] (6,), tren don vi khoi luong (m/s^2), cung he;
  - moi canh non ma sat co luc phap tuyen don vi (tws.wrench.primitives), MU = 0.5, 8 canh.
Phan bo luc trong mot khung: bai toan binh phuong toi thieu khong am co dieu chuan
    lambda* = argmin_{lambda >= 0} ||G lambda - w||^2 + eps ||D lambda||^2,   D = 1 / conf (diem kem tin cay chiu it luc)
-> luc phap tuyen tung diem f_j, phan luc s_j = f_j / sum f. Kha thi = nghiem KHONG dieu chuan co phan du nho.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog, nnls
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from tws import wrench as W

# ------------------------------------------------------------------ tham so mac dinh (docs/05 muc 3.5 - 3.7)
EPS = 1e-4            # dieu chuan tuong doi (phan du tuong doi ~ EPS)
FEAS_REL = 1e-3       # kha thi: ||G lambda - w|| <= FEAS_REL * ||w|| (nghiem khong dieu chuan)
PATCH_K = 4           # moi diem cham = vung tron ban kinh sigma (1 + PATCH_K diem), nhu bien the ("full", "patch")
R_CLUST = 0.010       # gom diem cham cung vung tay trong he vat (m)
MIN_FRAMES = 3        # cum co mat it nhat 3 khung moi tinh do quan trong
SIG_MIN, SIG_MAX, GAMMA = 0.003, 0.015, 1.0
I_MIN = 0.05          # loai cum I < I_MIN neu khong thiet yeu
ESS_RATIO = 1.5       # thiet yeu: bo cum lam khung mat kha thi, hoac luc toi thieu tang > 50 %
LOO_FRAMES = 8        # kiem tra thiet yeu tren toi da 8 khung cum gang nhieu nhat
GATE = 0.1            # heat chi lan sang diem co phap tuyen cung phia (n_x . n_k > GATE), nhu nhan M1


# ------------------------------------------------------------------ khoi luong (mat do deu, luoi kin)
def mass_properties(V: np.ndarray, F: np.ndarray):
    """Luoi tam giac kin, huong ngoai -> the tich, khoi tam, quan tinh quanh khoi tam TREN DON VI KHOI LUONG (3,3).
    Tich phan khoi da dien bang dinh ly phan ky, chia thanh tu dien voi goc (tuong duong Mirtich 1996)."""
    V = np.asarray(V, np.float64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0                 # the tich co dau tung tu dien (0, a, b, c)
    vol = float(v.sum())
    if abs(vol) < 1e-15:
        raise ValueError("luoi khong kin hoac the tich 0")
    if vol < 0:                                                         # mat huong vao trong: doi dau
        v, vol = -v, -vol
    com = (v[:, None] * (a + b + c)).sum(0) / (4.0 * vol)
    s = a + b + c
    C = (v[:, None, None] / 20.0 * (np.einsum("ni,nj->nij", a, a) + np.einsum("ni,nj->nij", b, b)
                                     + np.einsum("ni,nj->nij", c, c) + np.einsum("ni,nj->nij", s, s))).sum(0)
    C = C - vol * np.outer(com, com)                                   # mo men bac hai quanh khoi tam
    I = np.trace(C) * np.eye(3) - C
    return vol, com, I / vol


# ------------------------------------------------------------------ non ma sat
def expand(p, n, sigma, patch: bool = True, k: int = PATCH_K):
    """Diem cham -> diem dat luc; owner = chi so diem cham goc cua moi diem dat luc."""
    if not patch or k == 0:
        return p, n, np.arange(len(p))
    P, N, _ = W.patch(p, n, np.asarray(sigma, np.float64), np.ones(len(p)), k)
    return P, N, np.repeat(np.arange(len(p)), k + 1)


def grasp_matrix(p, n, L: float, sigma=None, patch: bool = True):
    """-> G (6, M*E), owner (M*E,) chi so diem cham cua tung bien (canh non)."""
    sigma = np.zeros(len(p)) if sigma is None else sigma
    P, N, own = expand(p, n, sigma, patch)
    prim = W.primitives(P, N, L)                                       # (M, E, 6), luc phap tuyen moi canh = 1
    E = prim.shape[1]
    return prim.reshape(-1, 6).T, np.repeat(own, E)


def reg_nnls(G: np.ndarray, w: np.ndarray, dinv2: np.ndarray, eps: float, iters: int = 60) -> np.ndarray:
    """argmin_{x >= 0} 1/2 ||G x - w||^2 + eps/2 sum x_i^2 / dinv2_i, giai qua bien doi ngau r = w - G x (6 chieu):
    x = dinv2 (G^T r)_+ / eps, r la cuc tieu cua ham loi phi(r) = |r|^2/2 + sum dinv2 (g_i.r)_+^2 / (2 eps) - w.r.
    Newton nua tron + tim buoc Armijo; moi buoc chi giai he 6 x 6."""
    def phi(r):
        s = np.maximum(G.T @ r, 0.0)
        return 0.5 * r @ r + 0.5 / eps * (dinv2 * s * s).sum() - w @ r

    r = np.array(w, np.float64)
    tol = 1e-12 * (1.0 + float(w @ w))
    for _ in range(iters):
        s = G.T @ r
        act = s > 0
        F = r + G[:, act] @ (dinv2[act] * s[act]) / eps - w
        if F @ F <= tol:
            break
        Ga = G[:, act]
        J = np.eye(6) + (Ga * (dinv2[act] / eps)) @ Ga.T
        step = np.linalg.solve(J, -F)
        f0, slope, t = phi(r), F @ step, 1.0
        while t > 1e-10 and phi(r + t * step) > f0 + 1e-4 * t * slope:
            t *= 0.5
        r = r + t * step
    return dinv2 * np.maximum(G.T @ r, 0.0) / eps


def distribute(p, n, w, L: float, conf=None, sigma=None, patch: bool = True, eps: float = EPS) -> dict:
    """Phan bo wrench w cho cac diem cham (mot khung). -> dict f (N,) luc phap tuyen, share (N,), feas, resid (tuong
    doi, nghiem khong dieu chuan), fmax = max f (luc can o diem gang nhieu nhat, tren don vi khoi luong)."""
    N = len(p)
    w = np.asarray(w, np.float64)
    wn = float(np.linalg.norm(w))
    if N == 0:
        return dict(f=np.zeros(0), share=np.zeros(0), feas=wn < 1e-9, resid=1.0 if wn > 1e-9 else 0.0, fmax=np.inf)
    G, own = grasp_matrix(p, n, L, sigma, patch)
    _, r0 = nnls(G, w, maxiter=50 * G.shape[1])
    resid = r0 / max(wn, 1e-9)
    conf = np.ones(N) if conf is None else np.clip(np.asarray(conf, np.float64), 1e-3, None)
    x = reg_nnls(G, w, (conf ** 2)[own], eps)
    f = np.bincount(own, weights=x, minlength=N)
    tot = f.sum()
    share = f / tot if tot > 0 else np.zeros(N)
    feas = bool(resid <= FEAS_REL)
    return dict(f=f, share=share, feas=feas, resid=float(resid), fmax=float(f.max()) if feas else np.inf)


def distribute_minmax(p, n, w, L: float, sigma=None, patch: bool = True) -> dict:
    """Cuc tieu luc phap tuyen lon nhat (quy hoach tuyen tinh): fmax = luc toi thieu THAT can o diem gang nhieu nhat
    (dung cho kiem tra thiet yeu). KHONG dung de do phan luc: nghiem co xu huong chia deu (vd. do day + hai ben ->
    1/3 moi diem) va khong duy nhat; HiGHS tra mot dinh."""
    N = len(p)
    G, own = grasp_matrix(p, n, L, sigma, patch)
    M = G.shape[1]
    c = np.r_[np.zeros(M), 1.0]
    Aeq = np.hstack([G, np.zeros((6, 1))])
    Aub = np.zeros((N, M + 1))
    Aub[own, np.arange(M)] = 1.0
    Aub[:, -1] = -1.0
    r = linprog(c, A_ub=Aub, b_ub=np.zeros(N), A_eq=Aeq, b_eq=w, bounds=[(0, None)] * (M + 1), method="highs")
    if r.status != 0:
        return dict(f=np.zeros(N), share=np.zeros(N), feas=False, fmax=np.inf)
    f = np.bincount(own, weights=r.x[:M], minlength=N)
    return dict(f=f, share=f / max(f.sum(), 1e-12), feas=True, fmax=float(r.x[-1]))


# ------------------------------------------------------------------ gom cum theo thoi gian
def cluster(pos: np.ndarray, finger: np.ndarray, r: float = R_CLUST) -> np.ndarray:
    """Gom cac diem cham (moi dong = mot diem cham o mot khung) thanh cum: cung vung tay (finger) va noi nhau trong
    ban kinh r (thanh phan lien thong). -> nhan cum (n,), 0..K-1."""
    lab = -np.ones(len(pos), np.int64)
    nxt = 0
    for fg in np.unique(finger):
        idx = np.flatnonzero(finger == fg)
        pr = cKDTree(pos[idx]).query_pairs(r, output_type="ndarray")
        g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(idx), len(idx))) if len(pr) else \
            coo_matrix((len(idx), len(idx)))
        k, cc = connected_components(g, directed=False)
        lab[idx] = cc + nxt
        nxt += k
    return lab


def sigma_of(I: np.ndarray, smin: float = SIG_MIN, smax: float = SIG_MAX, gamma: float = GAMMA) -> np.ndarray:
    return smin + (smax - smin) * (1.0 - np.clip(I, 0.0, 1.0)) ** gamma


def importance(frames: list, L: float, surf=None, patch: bool = True, eps: float = EPS, r: float = R_CLUST,
               min_frames: int = MIN_FRAMES, smin: float = SIG_MIN, smax: float = SIG_MAX, gamma: float = GAMMA,
               i_min: float = I_MIN, ess_ratio: float = ESS_RATIO, leave_one_out: bool = True,
               loo_frames: int = LOO_FRAMES, agg: str = "max2", infeas: str = "zero") -> dict:
    """frames: list dict(t, w (6,), p (n,3), n (n,3), finger (n,), conf (n,), sigma (n,)) cua mot doan.
    surf: (pts, nrm) be mat vat cung he (de chieu tam cum len mat), hoac None.
    -> dict: per-frame (t, feas, resid, fmax), cum (centers...), S (T, K) phan luc theo khung."""
    T = len(frames)
    sol = [distribute(fr["p"], fr["n"], fr["w"], L, fr.get("conf"), fr.get("sigma"), patch, eps) for fr in frames]
    rows = [(i, j) for i, fr in enumerate(frames) for j in range(len(fr["p"]))]
    if not rows:
        return dict(t=np.array([fr["t"] for fr in frames]), feas=np.array([s["feas"] for s in sol]),
                    resid=np.array([s["resid"] for s in sol]), fmax=np.array([s["fmax"] for s in sol]),
                    centers=_empty_centers(), S=np.zeros((T, 0)), label=np.zeros(0, np.int64))
    fi = np.array([a for a, _ in rows])
    cj = np.array([b for _, b in rows])
    pos = np.concatenate([fr["p"] for fr in frames])
    nrm = np.concatenate([fr["n"] for fr in frames])
    fg = np.concatenate([np.asarray(fr["finger"]) for fr in frames]).astype(np.int64)
    cf = np.concatenate([np.asarray(fr.get("conf", np.ones(len(fr["p"])))) for fr in frames]).astype(np.float64)
    sh = np.concatenate([s["share"] for s in sol])
    ff = np.concatenate([s["f"] for s in sol])
    feas_f = np.array([s["feas"] for s in sol])
    lab = cluster(pos, fg, r)
    K = int(lab.max()) + 1
    S = np.zeros((T, K))
    # khung khong kha thi: "zero" (dinh nghia GT) khong tinh phan luc; "soft" (duong nhan thuc: tiep xuc phia bi che bi
    # thieu) dung nghiem xap xi tot nhat, trong so max(0, 1 - phan du); "fallback": chi khi CA DOAN khong kha thi
    res_f = np.array([s["resid"] for s in sol])
    wf = feas_f.astype(float)
    if infeas == "soft" or (infeas == "fallback" and not feas_f.any()):
        wf = np.where(feas_f, 1.0, np.clip(1.0 - res_f, 0.0, 1.0))
    np.add.at(S, (fi, lab), wf[fi] * sh)
    present = np.zeros((T, K), bool)
    present[fi, lab] = True
    nfr = present.sum(0)
    srt = -np.sort(-S, axis=0)
    if agg == "max2":                                                   # gia tri lon thu hai (mac dinh)
        I = np.where(nfr >= min_frames, srt[min(1, T - 1)] if T > 1 else srt[0], 0.0)
    else:                                                               # "qXX": phan vi XX tren cac khung co mat (ben nhieu)
        q = float(agg[1:]) / 100
        I = np.array([np.quantile(S[present[:, k], k], q) if nfr[k] >= min_frames else 0.0 for k in range(K)])
    t_peak = np.array([frames[int(np.argmax(S[:, k]))]["t"] for k in range(K)])

    # tam cum: trung binh co trong so (conf x luc), chieu len mat vat
    wgt = cf * (ff + 1e-6)
    mu = np.zeros((K, 3))
    nk = np.zeros((K, 3))
    ext = np.zeros(K)
    for k in range(K):
        m = lab == k
        ww = wgt[m] / wgt[m].sum()
        mu[k] = (pos[m] * ww[:, None]).sum(0)
        v = (nrm[m] * ww[:, None]).sum(0)
        nk[k] = v / max(np.linalg.norm(v), 1e-12)
        ext[k] = float(np.linalg.norm(pos[m] - mu[k], axis=1).max())
    if surf is not None:
        sp, sn = surf
        tree = cKDTree(sp)
        for k in range(K):                                              # diem mat gan nhat cung phia phap tuyen
            d, ii = tree.query(mu[k], k=32)
            ok = sn[ii] @ nk[k] > GATE
            j = ii[np.flatnonzero(ok)[0]] if ok.any() else ii[0]
            mu[k], nk[k] = sp[j], sn[j] / max(np.linalg.norm(sn[j]), 1e-12)

    # thiet yeu: bo cum k o cac khung no gang nhieu nhat; luc toi thieu THAT (quy hoach tuyen tinh min-max)
    ess = np.zeros(K, bool)
    ratio = np.ones(K)
    if leave_one_out:
        base: dict = {}

        def req(i, keep=None):
            fr = frames[i]
            sg = fr.get("sigma")
            if keep is None:
                return distribute_minmax(fr["p"], fr["n"], fr["w"], L, sg, patch)["fmax"]
            if not len(keep):
                return np.inf
            return distribute_minmax(fr["p"][keep], fr["n"][keep], fr["w"], L,
                                     None if sg is None else np.asarray(sg)[keep], patch)["fmax"]

        for k in range(K):
            if nfr[k] < min_frames:
                continue
            cand = np.flatnonzero(present[:, k] & feas_f)
            cand = cand[np.argsort(-S[cand, k])][:loo_frames]
            worst = 1.0
            for i in cand:
                if i not in base:
                    base[i] = req(i)
                if not np.isfinite(base[i]):
                    continue
                r2 = req(i, np.flatnonzero(lab[fi == i] != k))
                if not np.isfinite(r2):
                    worst = np.inf
                    break
                worst = max(worst, r2 / max(base[i], 1e-9))
            ratio[k] = worst
            ess[k] = worst > ess_ratio
    sig = sigma_of(I, smin, smax, gamma)
    keep = (I >= i_min) | ess
    Imax = I.max() if K else 1.0
    cen = np.zeros(K, CENTER_DT)
    cen["mu"], cen["n"], cen["I"] = mu, nk, I
    cen["I_rel"] = I / Imax if Imax > 0 else 0.0
    cen["sigma"], cen["finger"], cen["t_peak"], cen["n_frames"] = sig, [int(fg[lab == k][0]) for k in range(K)], \
        t_peak, nfr
    cen["essential"], cen["loo_ratio"], cen["keep"], cen["extent"] = ess, np.minimum(ratio, 1e6), keep, ext
    order = np.argsort(-(cen["I"] + 10.0 * cen["keep"]))                 # giu truoc, roi theo I giam dan
    inv = np.empty(K, np.int64)
    inv[order] = np.arange(K)
    return dict(t=np.array([fr["t"] for fr in frames]), feas=feas_f, resid=np.array([s["resid"] for s in sol]),
                fmax=np.array([s["fmax"] for s in sol]), centers=cen[order], S=S[:, order], label=inv[lab],
                rows=np.c_[fi, cj])


CENTER_DT = np.dtype([("mu", "<f4", (3,)), ("n", "<f4", (3,)), ("I", "<f4"), ("I_rel", "<f4"), ("sigma", "<f4"),
                      ("finger", "i1"), ("t_peak", "<i4"), ("n_frames", "<i4"), ("essential", "?"),
                      ("loo_ratio", "<f4"), ("keep", "?"), ("extent", "<f4")])


def _empty_centers():
    return np.zeros(0, CENTER_DT)


# ------------------------------------------------------------------ heat
def heat(pts: np.ndarray, nrm: np.ndarray, centers: np.ndarray, only_keep: bool = True) -> np.ndarray:
    """H(x) = max_k I_k exp(-|x - mu_k|^2 / 2 sigma_k^2), chi o diem co phap tuyen cung phia (Euclid + cong phap
    tuyen, nhu nhan M1; lan trac dia de sau)."""
    H = np.zeros(len(pts))
    c = centers[centers["keep"]] if only_keep else centers
    if not len(c):
        return H
    tree = cKDTree(pts)
    for k in range(len(c)):
        s = float(c["sigma"][k])
        ii = np.asarray(tree.query_ball_point(c["mu"][k].astype(np.float64), 3 * s), np.int64)
        if not len(ii):
            continue
        d2 = ((pts[ii] - c["mu"][k]) ** 2).sum(1)
        g = float(c["I"][k]) * np.exp(-d2 / (2 * s * s)) * (nrm[ii] @ c["n"][k] > GATE)
        H[ii] = np.maximum(H[ii], g)
    return H
