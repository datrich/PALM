"""Mo hinh nhieu do sau kieu RealSense D435 ap len anh do sau sach (render), co seed -> tai lap duoc.

Thanh phan (tham so mac dinh cho D435 o 848x480, nhin vat o 0,5-1 m):
  1. Luong tu hoa do chenh lech: d = f B / z, lam tron 1/32 px (subpixel cua ASIC D4), z = f B / d.
  2. Nhieu truc: sigma(z) = z^2 s / (f B), s = 0.08 px; truong nhieu = 50 % doc lap tung diem + 50 % tuong quan
     khong gian (loc Gauss sigma 1.5 px, chuan hoa ve do lech chuan 1) -> giong nhieu khop cua so stereo.
  3. Mat diem o mep: diem co do sau nhay > EDGE_REL so voi lan can 1 px bi xoa voi xac suat P_EDGE.
  4. Bong che stereo: diem anh trai khong thay o anh phai (vat gan che nen phia sau) -> 0 (nhu D435 tra 0).
  5. Lo ngau nhien P_HOLE va goc nhin xien (bo qua o day vi mat do mo hinh khong co phap tuyen).
Do sau vao/ra: mm (uint16), 0 = khong co. Dung trong ham danh gia (khong ghi ra dia).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

F_DEPTH = 440.0          # px, tieu cu cam bien do sau D435 o 848x480 (HFOV ~87 do)
BASE = 0.050             # m
SUBPX = 0.08             # px, RMS khop stereo
DISP_Q = 1.0 / 32.0      # px
EDGE_REL, P_EDGE, P_HOLE = 0.03, 0.7, 0.005


def d435_noise(depth_mm: np.ndarray, seed: int, f_img: float = 615.0) -> np.ndarray:
    """depth_mm: anh do sau sach (H,W) uint16 mm theo camera mau (tieu cu f_img). Tra ve uint16 mm co nhieu."""
    rng = np.random.default_rng(seed)
    z = depth_mm.astype(np.float64) / 1000.0
    valid = z > 0
    fB = F_DEPTH * BASE
    # 2. nhieu truc (tinh theo do chenh lech o cam bien do sau)
    sig_d = SUBPX
    iid = rng.standard_normal(z.shape)
    cor = gaussian_filter(rng.standard_normal(z.shape), 1.5)
    cor /= cor.std() + 1e-12
    nd = sig_d * (np.sqrt(0.5) * iid + np.sqrt(0.5) * cor)
    d = np.where(valid, fB / np.maximum(z, 1e-6), 0.0) + nd
    # 1. luong tu hoa do chenh lech
    d = np.round(d / DISP_Q) * DISP_Q
    zn = np.where(valid & (d > 0), fB / np.maximum(d, 1e-9), 0.0)
    # 3. mep
    zp = np.pad(z, 1, mode="edge")
    jump = np.zeros_like(z, bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = zp[1 + dy:1 + dy + z.shape[0], 1 + dx:1 + dx + z.shape[1]]
        jump |= np.abs(nb - z) > EDGE_REL * np.maximum(z, 1e-6)
    zn[jump & (rng.random(z.shape) < P_EDGE)] = 0.0
    # 4. bong che stereo (anh phai nam ben phai anh trai, x_phai = x - disp): diem x bi che neu co x' > x voi
    #    disp(x') - (x' - x) > disp(x) + 0.5
    disp = np.where(valid, F_DEPTH * BASE / np.maximum(z, 1e-6), 0.0) * (f_img / F_DEPTH)   # quy ve px anh mau
    # M(x) = max_{s>=1} disp(x+s) - s, quet phai -> trai: M(x) = max(disp(x+1), M(x+1)) - 1
    M = np.full(disp.shape, -np.inf)
    for x in range(disp.shape[1] - 2, -1, -1):
        M[:, x] = np.maximum(disp[:, x + 1], M[:, x + 1]) - 1.0
    occ = M > disp + 0.5
    zn[occ & valid] = 0.0
    # 5. lo ngau nhien
    zn[rng.random(z.shape) < P_HOLE] = 0.0
    out = np.round(zn * 1000.0)
    return np.clip(out, 0, 65535).astype(np.uint16)


def sigma_z_mm(z_m: float) -> float:
    """Do lech chuan truc ly thuyet (mm) o khoang cach z (m)."""
    return 1000.0 * z_m ** 2 * SUBPX / (F_DEPTH * BASE)
