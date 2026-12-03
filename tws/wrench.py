"""Wrench nhiem vu (TWS) tu chuyen dong vat va khong gian wrench cam nam (GWS) tu diem cham tay, khoi luong vat ao m.

TWS (quan tinh + trong luc, Newton - Euler): luc tay tac dung len vat F = m (a - g), mo men quanh khoi tam
tau = I alpha + omega x I omega (vat nhieu phan nhu ARCTIC: cong theo tung phan quanh khoi tam chung, luc noi o khop tu
triet tieu). Moi thu tinh tren DON VI khoi luong va bieu dien trong he phan goc cua vat dat o khoi tam:
    w_hat = [F / m ; tau / (m L)]    (m/s^2; L = ban kinh vat de mo men cung don vi voi luc)
nen TWS(m) = m * w_hat: kich thuoc ti le tuyen tinh voi m (du lieu khong co khoi luong that).

GWS: moi Gaussian hinh hoc chac (conf >= 0.5, tuc khe d <= TOUCH_MM; build.py --sweep thu them nguong khac) cua tay
tren vat la mot diem cham co ma sat, khong mo men xoan (non ma sat
xap xi N_EDGES canh, he so MU). Cong suat (luc phap tuyen toi da, tinh theo don vi "mot ngon tay") cua diem i:
    c_i = w_phan(i) * r_i * (1 + BETA * o_i)
    w_phan : ngon tay W_FINGER, long ban tay / phan khac W_PALM
    r_i    : 1 / so diem cung phia (n_i . n_j > SAME_COS, ke ca chinh no)      -> cac diem cung phia chia nhau
    o_i    : max_j max(0, -n_i . n_j)                                         -> co diem doi dien (luc kep) thi tang
GWS = tong Minkowski cac non da nhan c_i (moi diem chiu toi c_i * f_max luc phap tuyen), ham tua
    h(u) = f_max * sum_i c_i * max(0, max_k u . w_ik).
Luc can thiet: s(w) = min s sao cho w = sum lambda_ik w_ik, lambda >= 0, sum_k lambda_ik <= s c_i (quy hoach tuyen tinh);
voi khoi luong m, ngon tay can luc phap tuyen toi da F_req = m * s(w_hat) (N). Khong kha thi = diem cham hien tai khong
tao duoc wrench do (thieu diem cham / dung ban / vat khac do).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

G = 9.81
SG_WIN, SG_ORD = 11, 3
MU, N_EDGES, BETA, W_FINGER, W_PALM, SAME_COS, FIRM = 0.5, 8, 1.0, 1.0, 0.5, 0.8, 0.5
# conf cua Gaussian = exp(-(d / TAU_GAP_MM)^2) voi d = khe nho nhat (mm, <= 0 la lun) -> conf >= FIRM <=> d <= TOUCH_MM
TAU_GAP_MM = 2.0
TOUCH_MM = TAU_GAP_MM * float(np.sqrt(-np.log(FIRM)))      # 1.665 mm
SCHEMES = ("full", "part", "equal")          # day du / chi theo phan tay / bang nhau
# bien the danh gia GWS: (cach dat trong so, diem cham la diem / vung ban kinh sigma)
VARIANTS = (("full", "point"), ("full", "patch"), ("part", "patch"), ("equal", "patch"))
LIFT_M = 0.015                               # vat duoc nhac: diem thap nhat cao hon mat do >= 1.5 cm


def conf_at(touch_mm: float) -> float:
    """Nguong conf tuong duong 'khe d <= touch_mm' (khe toi da trong du lieu xuat la 4 mm)."""
    return float(np.exp(-(touch_mm / TAU_GAP_MM) ** 2))


# ------------------------------------------------------------------ dong hoc
def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tich quaternion (w, x, y, z), theo truc cuoi."""
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return np.concatenate([aw * bw - (av * bv).sum(-1, keepdims=True), aw * bv + bw * av + np.cross(av, bv)], -1)


def rigid_kinematics(T: np.ndarray, com: np.ndarray, fps: float):
    """T (n,4,4) phan -> the gioi, com (3,) he phan. -> p, a (vi tri / gia toc khoi tam), R, omega, alpha (the gioi)."""
    dt = 1.0 / fps
    p = T[:, :3, :3] @ com + T[:, :3, 3]
    a = savgol_filter(p, SG_WIN, SG_ORD, deriv=2, delta=dt, axis=0)
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat(scalar_first=True)
    q *= np.where(np.cumsum(np.r_[0, (q[1:] * q[:-1]).sum(1) < 0]) % 2 == 1, -1.0, 1.0)[:, None]   # lien tuc dau
    qs = savgol_filter(q, SG_WIN, SG_ORD, axis=0)
    qd = savgol_filter(q, SG_WIN, SG_ORD, deriv=1, delta=dt, axis=0)
    qdd = savgol_filter(q, SG_WIN, SG_ORD, deriv=2, delta=dt, axis=0)
    conj = qs * np.array([1, -1, -1, -1]) / (qs ** 2).sum(1, keepdims=True)
    omega = 2 * _qmul(qd, conj)[:, 1:]
    alpha = 2 * _qmul(qdd, conj)[:, 1:]
    return p, a, T[:, :3, :3], omega, alpha


def task_wrench(Ts: np.ndarray, coms: list, inertias: list, fracs: list, base: int, up: np.ndarray, fps: float,
                L: float):
    """Ts (n,P',4,4) cac phan cua vat, coms / inertias (quanh khoi tam phan, don vi khoi luong) / fracs (ti le khoi
    luong) theo phan, base: chi so phan goc. -> w_hat (n,6) he phan goc quanh khoi tam chung, c (n,3) khoi tam the gioi."""
    g = -G * np.asarray(up, np.float64)
    F, parts = 0.0, []
    for k in range(Ts.shape[1]):
        p, a, R, om, al = rigid_kinematics(Ts[:, k], coms[k], fps)
        parts.append((p, a, R, om, al))
        F = F + fracs[k] * (a - g)
    c = sum(fracs[k] * parts[k][0] for k in range(len(parts)))
    tau = 0.0
    for k, (p, a, R, om, al) in enumerate(parts):
        Iw = R @ inertias[k] @ R.transpose(0, 2, 1)
        tau = tau + fracs[k] * (np.cross(p - c, a - g) + np.einsum("nij,nj->ni", Iw, al)
                                + np.cross(om, np.einsum("nij,nj->ni", Iw, om)))
    Rb = Ts[:, base, :3, :3]
    w = np.concatenate([np.einsum("nji,nj->ni", Rb, F), np.einsum("nji,nj->ni", Rb, tau) / L], 1)
    return w, c


# ------------------------------------------------------------------ GWS
def weights(n: np.ndarray, finger: np.ndarray, scheme: str = "full") -> np.ndarray:
    """Cong suat c_i cua cac diem cham (n: phap tuyen ngoai cua vat, finger: 0-4 ngon, 5 long ban tay)."""
    if scheme == "equal":
        return np.ones(len(n))
    w = np.where(finger < 5, W_FINGER, W_PALM)
    if scheme == "part":
        return w
    d = n @ n.T
    r = 1.0 / (d > SAME_COS).sum(1)
    o = np.maximum(0.0, -d).max(1) if len(n) > 1 else np.zeros(len(n))
    return w * r * (1 + BETA * o)


def patch(p: np.ndarray, n: np.ndarray, sigma: np.ndarray, c: np.ndarray, k: int = 4):
    """Moi diem cham (tam p, phap tuyen n, ban kinh sigma) -> 1 + k diem tren vung tron ban kinh sigma (mat phang tiep
    tuyen), cong suat chia deu. Moi diem van khong co mo men xoan; vung co do rong nen tao duoc mo men qua ma sat."""
    a = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    th = 2 * np.pi * np.arange(k) / k
    off = np.cos(th)[None, :, None] * t1[:, None] + np.sin(th)[None, :, None] * t2[:, None]      # (N, k, 3)
    P = np.concatenate([p[:, None], p[:, None] + sigma[:, None, None] * off], 1).reshape(-1, 3)
    return P, np.repeat(n, k + 1, 0), np.repeat(c / (k + 1), k + 1)


def primitives(p: np.ndarray, n: np.ndarray, L: float) -> np.ndarray:
    """Diem p (N,3) quanh khoi tam, phap tuyen ngoai n (N,3) -> wrench canh non ma sat (N, N_EDGES, 6), luc phap tuyen
    moi canh = 1 (huong vao vat)."""
    nin = -n / np.linalg.norm(n, axis=1, keepdims=True)
    a = np.where(np.abs(nin[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(nin, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(nin, t1)
    th = 2 * np.pi * np.arange(N_EDGES) / N_EDGES
    f = nin[:, None] + MU * (np.cos(th)[None, :, None] * t1[:, None] + np.sin(th)[None, :, None] * t2[:, None])
    return np.concatenate([f, np.cross(p[:, None], f) / L], -1)


def support(U: np.ndarray, W: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Ham tua GWS (f_max = 1) tren cac huong U (D,6): sum_i c_i max(0, max_k u . W_ik)."""
    if not len(W):
        return np.zeros(len(U))
    return (c[None] * np.maximum(0.0, np.einsum("dj,nkj->dnk", U, W).max(-1))).sum(1)


def required(W: np.ndarray, c: np.ndarray, w: np.ndarray, dual: bool = False):
    """Luc phap tuyen toi da can o mot diem cong suat 1 (f_max) de tao wrench w; inf neu khong tao duoc.
    dual=True: tra them huong toi han u* (nghiem doi ngau, h(u*) = 1, u* . w = s): huong GWS yeu nhat so voi w."""
    N, K = W.shape[:2]
    if N == 0:
        return (np.inf, None) if dual else np.inf
    A_eq = np.c_[W.reshape(N * K, 6).T, np.zeros(6)]
    A_ub = np.zeros((N, N * K + 1))
    for i in range(N):
        A_ub[i, i * K:(i + 1) * K] = 1.0
        A_ub[i, -1] = -c[i]
    r = linprog(np.r_[np.zeros(N * K), 1.0], A_ub=A_ub, b_ub=np.zeros(N), A_eq=A_eq, b_eq=w,
                bounds=[(0, None)] * (N * K + 1), method="highs")
    s = float(r.x[-1]) if r.status == 0 else np.inf
    if not dual:
        return s
    return s, (np.asarray(r.eqlin.marginals, np.float64) if r.status == 0 else None)


# ------------------------------------------------------------------ bieu dien tap
def directions(n: int = 512, seed: int = 0) -> np.ndarray:
    """Huong co dinh trong R^6: 12 truc +- va (n - 12) huong ngau nhien."""
    U = np.random.default_rng(seed).normal(size=(n - 12, 6))
    return np.r_[np.eye(6), -np.eye(6), U / np.linalg.norm(U, axis=1, keepdims=True)]


def hull_support(U: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Ham tua cua bao loi cac mau X (S,6)."""
    return (X @ U.T).max(0)


def ellipsoid(X: np.ndarray, q: float = 0.95, eps: float = 1e-3):
    """Ellipsoid lech tam bao q mau: tam mu, hiep phuong sai S, he so k: {x : (x-mu)^T S^-1 (x-mu) <= k^2}."""
    mu = X.mean(0)
    S = np.cov(X.T) + eps * np.eye(X.shape[1])
    d2 = np.einsum("ni,ij,nj->n", X - mu, np.linalg.inv(S), X - mu)
    return mu, S, float(np.sqrt(np.quantile(d2, q)))


def ellipsoid_support(U: np.ndarray, mu: np.ndarray, S: np.ndarray, k: float) -> np.ndarray:
    return U @ mu + k * np.sqrt(np.einsum("di,ij,dj->d", U, S, U))


def inside(h: np.ndarray, U: np.ndarray, X: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """u . x <= h(u) voi moi u trong U. Chi la dieu kien CAN de x nam trong tap loi: voi so huong huu han, tap thoa man
    la mot da dien bao ngoai rong hon bao loi that. Kiem tra chinh xac: in_hull."""
    return ((X @ U.T) <= h[None] + tol).all(1)


def in_hull(P: np.ndarray, X: np.ndarray, U: np.ndarray | None = None) -> np.ndarray:
    """Chinh xac: x thuoc conv(P) <=> ton tai lambda >= 0, sum lambda = 1, P^T lambda = x (quy hoach tuyen tinh, HiGHS).
    U: loc truoc bang dieu kien can 'inside' (diem truot o day chac chan nam ngoai), chi giai LP cho diem con lai."""
    P, X = np.asarray(P, np.float64), np.asarray(X, np.float64)
    out = np.zeros(len(X), bool)
    cand = np.arange(len(X)) if U is None else np.flatnonzero(inside(hull_support(U, P), U, X))
    A, z = np.r_[P.T, np.ones((1, len(P)))], np.zeros(len(P))
    for i in cand:
        out[i] = linprog(z, A_eq=A, b_eq=np.r_[X[i], 1.0], bounds=(0, None), method="highs").status == 0
    return out
