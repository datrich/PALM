"""Hinh hoc dung chung cho giai doan 2: phap tuyen dinh, so vong quan tong quat, be mat mau (gop voxel TACH THEO PHAP
TUYEN), do thi trac dia tren be mat (diem) va heat Gaussian theo khoang cach trac dia."""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

VOX = 0.0015          # m: buoc gop diem be mat (GT va point cloud)
GRAPH_R = 0.004       # m: noi hai diem be mat cach nhau <= 4 mm ...
GRAPH_COS = -0.3      # ... va phap tuyen lech < ~107 do: noi qua canh 90 do (canh hop, vien), KHONG noi hai mat cua thanh mong (180 do)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """V (n,3), F (m,3) -> phap tuyen dinh don vi (trung binh co trong so dien tich mat ke)."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for c in range(3):
        np.add.at(n, F[:, c], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def outward_faces(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Dao chieu mat neu phap tuyen huong vao trong (luoi MANO ho o co tay: dung tam dinh, khong dung the tich)."""
    n = vertex_normals(V, F)
    return F if float(((V - V.mean(0)) * n).sum(1).mean()) > 0 else F[:, ::-1].copy()


def winding(V: np.ndarray, F: np.ndarray, Q: np.ndarray, chunk: int = 128) -> np.ndarray:
    """So vong quan tong quat (Jacobson 2013) cua diem Q (k,3) voi luoi (V, F): ~1 trong, ~0 ngoai, dung ca luoi ho.
    Goc khoi tam giac (Van Oosterom - Strackee): Omega = 2 atan2(a.(b x c), |a||b||c| + (a.b)|c| + (b.c)|a| + (c.a)|b|)."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    out = np.zeros(len(Q))
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk, None, :]
        a, b, c = A[None] - q, B[None] - q, C[None] - q
        la, lb, lc = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1), np.linalg.norm(c, axis=-1)
        det = np.einsum("qfi,qfi->qf", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("qfi,qfi->qf", a, b) * lc + np.einsum("qfi,qfi->qf", b, c) * la \
            + np.einsum("qfi,qfi->qf", c, a) * lb
        out[s:s + chunk] = np.arctan2(det, den).sum(1) / (2 * np.pi)
    return out


def voxel_bin(P: np.ndarray, N: np.ndarray, v: float = VOX, w: np.ndarray | None = None):
    """Gop diem theo voxel v, TACH theo huong phap tuyen: trong cung voxel, diem co phap tuyen nguoc chieu phap tuyen
    tham chieu (diem dau tien cua voxel) thanh nhom rieng -> hai mat cua thanh mong hon v khong triet tieu nhau.
    -> (P (k,3) trung binh, N (k,3) don vi, so diem moi nhom)."""
    key = np.floor(P / v).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    side = (N * N[first][inv]).sum(1) >= 0
    _, inv2 = np.unique(np.c_[key, side.astype(np.int64)], axis=0, return_inverse=True)
    inv2 = inv2.ravel()
    m = int(inv2.max()) + 1
    w = np.ones(len(P)) if w is None else w
    cnt = np.bincount(inv2, w, m)
    Pm = np.stack([np.bincount(inv2, P[:, k] * w, m) for k in range(3)], 1) / cnt[:, None]
    Nm = np.stack([np.bincount(inv2, N[:, k] * w, m) for k in range(3)], 1)
    nn = np.linalg.norm(Nm, axis=1)
    ok = nn > 1e-9
    return Pm[ok], Nm[ok] / nn[ok, None], np.bincount(inv2, minlength=m)[ok]


MLS_R, MLS_ROB, MLS_IT = 0.006, 0.002, 3


def mls(P: np.ndarray, N: np.ndarray, r: float = MLS_R, cos_min: float = 0.5, min_nb: int = 6, it: int = MLS_IT,
        s_rob: float = MLS_ROB, chunk: int = 8000):
    """Lam min point cloud (MLS bac 1, ben vung): moi diem chieu len mat phang cuc bo cua cac lan can <= 1.5 r CUNG PHIA
    (n_i . n_j >= cos_min: hai mat thanh mong, hai mat canh 90 do khong tron vao nhau).
    Mat phang (mu_i, n_i) uoc luong lap (IRLS). Vong 0: trong so Gauss 3D (sigma r/2), n = trung binh phap tuyen tung
    camera. Vong sau: Gauss theo khoang cach TIEP TUYEN (sigma r/2: diem nho ra van "thay" lop be mat chinh cach no vai mm)
    x Cauchy theo phan du e_ij = (p_j - mu_i) . n_i (1 / (1 + (e / s_rob)^2)) -> lop diem nho ra (nhieu D435, mep) khong
    keo / lam nghieng mat phang; n = PCA. Phap tuyen moi quay cung chieu cu. Diem < min_nb lan can giu nguyen.
    Tinh theo khoi `chunk` diem truy van (bo nho ~ chunk x so lan can). -> P', N'."""
    n = len(P)
    if n == 0 or r <= 0:
        return P, N
    tree = cKDTree(P)
    s2 = 2 * (r / 2) ** 2
    oP, oN = P.copy(), N.copy()
    for s0 in range(0, n, chunk):
        ids = np.arange(s0, min(n, s0 + chunk))
        m = len(ids)
        sm = cKDTree(P[ids]).sparse_distance_matrix(tree, 1.5 * r, output_type="ndarray")
        i, j = sm["i"].astype(np.int64), sm["j"].astype(np.int64)        # i: chi so cuc bo trong khoi (DA gom cap tu than)
        keep = (N[j] * N[ids[i]]).sum(1) >= cos_min
        i, j = i[keep], j[keep]
        dij = P[j] - P[ids[i]]
        d2 = (dij ** 2).sum(1)
        w = np.exp(-d2 / s2)
        for k_it in range(it + 1):
            W = np.bincount(i, w, m)
            mu = np.stack([np.bincount(i, w * P[j, k], m) for k in range(3)], 1) / W[:, None]
            if k_it == 0:
                nr = np.stack([np.bincount(i, w * N[j, k], m) for k in range(3)], 1)
            else:
                Q = P[j] - mu[i]
                C = np.zeros((m, 3, 3))
                for a in range(3):
                    for b in range(a, 3):
                        C[:, a, b] = C[:, b, a] = np.bincount(i, w * Q[:, a] * Q[:, b], m) / W
                nr = np.linalg.eigh(C)[1][:, :, 0]
            nr = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12)
            nr = np.where((nr * N[ids]).sum(1, keepdims=True) < 0, -nr, nr)
            if k_it < it:
                e = ((P[j] - mu[i]) * nr[i]).sum(1)
                tan2 = np.maximum(d2 - (dij * nr[i]).sum(1) ** 2, 0.0)
                w = np.exp(-tan2 / s2) / (1.0 + (e / s_rob) ** 2)
        ok = (np.bincount(i, minlength=m) - 1 >= min_nb)[:, None]
        Pi = P[ids]
        Pm = Pi - ((Pi - mu) * nr).sum(1, keepdims=True) * nr
        oP[ids], oN[ids] = np.where(ok, Pm, Pi), np.where(ok, nr, N[ids])
    return oP, oN


def sample_mesh(mesh: trimesh.Trimesh, v: float = VOX, cap: int = 90000, seed: int = 0):
    """Diem mau gan deu tren mat luoi (lay ngau nhien day roi gop voxel) + phap tuyen mat (huong ra ngoai)."""
    n = int(min(cap * 1.6, max(8000, 2.0 * mesh.area / v ** 2)))
    P, fi = trimesh.sample.sample_surface(mesh, n, seed=seed)
    P, N, _ = voxel_bin(P, mesh.face_normals[fi], v)
    if len(P) > cap:
        keep = np.random.default_rng(seed).choice(len(P), cap, replace=False)
        P, N = P[keep], N[keep]
    return P, N


def surface_graph(P: np.ndarray, N: np.ndarray, r: float = GRAPH_R, cos_min: float = GRAPH_COS):
    """Do thi be mat: canh giua hai diem cach <= r VA phap tuyen lech it (n_i . n_j >= cos_min); trong so = khoang cach.
    Duong ngan nhat tren do thi ~ khoang cach trac dia (di tren be mat, khong xuyen thanh)."""
    pr = cKDTree(P).query_pairs(r, output_type="ndarray")
    if len(pr) == 0:
        return coo_matrix((len(P), len(P))).tocsr()
    pr = pr[(N[pr[:, 0]] * N[pr[:, 1]]).sum(1) >= cos_min]
    w = np.linalg.norm(P[pr[:, 0]] - P[pr[:, 1]], axis=1) + 1e-9
    n = len(P)
    return coo_matrix((np.r_[w, w], (np.r_[pr[:, 0], pr[:, 1]], np.r_[pr[:, 1], pr[:, 0]])), shape=(n, n)).tocsr()


def geo_heat(G, src: np.ndarray, sigma: np.ndarray, mult: float = 3.0) -> np.ndarray:
    """Heat Gaussian theo khoang cach trac dia tu cac tam src (k,) voi sigma (k,) -> (k, n): exp(-g^2 / 2 sigma^2),
    = 0 ngoai mult*sigma hoac khong noi toi duoc."""
    if len(src) == 0:
        return np.zeros((0, G.shape[0]))
    D = dijkstra(G, directed=False, indices=np.asarray(src), limit=float(mult * np.max(sigma)))
    H = np.exp(-np.minimum(D, 1e3) ** 2 / (2 * np.asarray(sigma)[:, None] ** 2))
    H[~np.isfinite(D) | (D > mult * np.asarray(sigma)[:, None])] = 0.0
    return H
