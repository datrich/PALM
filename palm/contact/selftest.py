"""Tu kiem toan tu vung cham tren ca tong hop (khong can du lieu): python -m palm.contact.selftest
Ngon tay gia = cau r = 8 mm (mot vung tay). Kiem: cham / ho mem tren mat phang, lun, tam mong bi an qua, coc thanh 4 mm
(ngon tren vien phai lan lien hai mat; ngon o thanh khong duoc ro sang mat ben kia), bat bien khi xoay + dich ca canh."""
from __future__ import annotations

import numpy as np
import trimesh

from palm.contact.geom import sample_mesh
from palm.contact.ops import Params, Surface, gaussians, heat

R_F = 0.008
FING = trimesh.creation.icosphere(subdivisions=3, radius=R_F)
REG = np.ones(len(FING.vertices), np.int64)            # ca cau = vung 1 (ngon tro)
GT, PRED = Params(), Params(tau_g=0.005, sigma_u=0.0)
fails = []


def surf(mesh):
    P, N = sample_mesh(mesh)
    return Surface(P, N, wind=(np.asarray(mesh.vertices), np.asarray(mesh.faces)))


def finger(center):
    return np.asarray(FING.vertices) + np.asarray(center), np.asarray(FING.faces)


def check(name, cond, info=""):
    print(f"[{'OK ' if cond else 'SAI'}] {name} {info}")
    if not cond:
        fails.append(name)


def heat_at(s, H, q, nrm):
    d, i = s.tree.query(q, k=16)
    good = i[(s.N[i] @ np.asarray(nrm)) > 0.7]
    return float(H[good[0]]) if len(good) else float("nan")


# 1) mat phang: hop 20 x 20 x 4 cm, mat tren z = 0.02
box = trimesh.creation.box(extents=[0.2, 0.2, 0.04])
sb = surf(box)
for gap, p0, p1 in ((0.002, 1.0, 1.0), (0.006, 0.0, np.exp(-(0.002 / 0.005) ** 2)), (0.012, 0.0, np.exp(-(0.008 / 0.005) ** 2))):
    H, F = finger([0.01, -0.02, 0.02 + R_F + gap])
    g0, g1 = gaussians(sb, H, F, REG, GT), gaussians(sb, H, F, REG, PRED)
    check(f"ho {gap * 1000:.0f} mm: p GT", abs(g0["p"][1] - p0) < 1e-6, f"(p = {g0['p'][1]:.3f}, ky vong {p0:.3f})")
    check(f"ho {gap * 1000:.0f} mm: p du doan (ho mem)", abs(g1["p"][1] - p1) < 0.05, f"(p = {g1['p'][1]:.3f}, ky vong {p1:.3f})")
H, F = finger([0.01, -0.02, 0.02 + R_F + 0.001])
g = gaussians(sb, H, F, REG, GT)
check("tam cham nam duoi ngon", np.linalg.norm(g["c"][1] - [0.01, -0.02, 0.02]) < 0.002, f"(lech {np.linalg.norm(g['c'][1] - [0.01, -0.02, 0.02]) * 1000:.2f} mm)")

# 2) lun 5 mm
H, F = finger([0.0, 0.0, 0.02 + R_F - 0.005])
g = gaussians(sb, H, F, REG, GT)
check("lun 5 mm: p = 1, do lun ~5 mm", g["p"][1] == 1 and abs(g["pen"][1] - 0.005) < 0.0015, f"(pen = {g['pen'][1] * 1000:.2f} mm, sigma = {g['sig'][1] * 1000:.1f} mm)")
check("lun 5 mm: tam o mat tren", abs(g["c"][1][2] - 0.02) < 0.0015 and g["n"][1][2] > 0.9, f"(z = {g['c'][1][2] * 1000:.1f} mm)")

# 3) tam mong 4 mm (mat tren z = +2 mm, mat duoi z = -2 mm): an 3 mm va an xuyen 7 mm
plate = trimesh.creation.box(extents=[0.2, 0.2, 0.004])
sp = surf(plate)
for sink in (0.003, 0.007):
    H, F = finger([0.0, 0.0, 0.002 + R_F - sink])
    g = gaussians(sp, H, F, REG, GT)
    check(f"tam mong, an {sink * 1000:.0f} mm: tam o MAT TREN (phap tuyen +z)", g["n"][1][2] > 0.9 and abs(g["c"][1][2] - 0.002) < 0.0015,
          f"(z = {g['c'][1][2] * 1000:.1f} mm, n_z = {g['n'][1][2]:.2f})")

# 4) coc thanh 4 mm: ong r 36..40 mm, cao 60 mm, vien phang z = +30 mm
cup = trimesh.creation.annulus(r_min=0.036, r_max=0.040, height=0.06)
zt = float(cup.bounds[1, 2])
sc = surf(cup)
H, F = finger([0.038, 0.0, zt + R_F - 0.002])          # ngon an 2 mm len vien
g = gaussians(sc, H, F, REG, GT)
Hm = heat(sc, [g])
h_out, h_in = heat_at(sc, Hm, [0.040, 0, zt - 0.002], [1, 0, 0]), heat_at(sc, Hm, [0.036, 0, zt - 0.002], [-1, 0, 0])
check("vien coc: lan lien sang mat NGOAI (2 mm duoi vien)", h_out > 0.2, f"(heat {h_out:.2f}, sigma {g['sig'][1] * 1000:.1f} mm)")
check("vien coc: lan lien sang mat TRONG (2 mm duoi vien)", h_in > 0.2, f"(heat {h_in:.2f})")
H, F = finger([0.040 + R_F - 0.002, 0.0, zt - 0.030])  # ngon an 2 mm vao mat ngoai, thap hon vien 30 mm
g = gaussians(sc, H, F, REG, GT)
Hm = heat(sc, [g])
h_out, h_in = heat_at(sc, Hm, [0.040, 0, zt - 0.027], [1, 0, 0]), heat_at(sc, Hm, [0.036, 0, zt - 0.030], [-1, 0, 0])
check("thanh coc: mat ngoai gan ngon nong", h_out > 0.3, f"(heat {h_out:.2f})")
check("thanh coc: KHONG ro sang mat trong ben kia thanh (4 mm)", h_in < 0.02, f"(heat {h_in:.3f})")

# 5) bat bien: xoay + dich ca canh (ca 2)
T = trimesh.transformations.random_rotation_matrix(np.random.default_rng(3).random(3))
T[:3, 3] = [0.3, -0.2, 0.5]
box2 = box.copy(); box2.apply_transform(T)
sb2 = Surface(sb.P @ T[:3, :3].T + T[:3, 3], sb.N @ T[:3, :3].T, wind=(np.asarray(box2.vertices), np.asarray(box2.faces)))
H, F = finger([0.0, 0.0, 0.02 + R_F - 0.005])
g1 = gaussians(sb, H, F, REG, GT)
g2 = gaussians(sb2, H @ T[:3, :3].T + T[:3, 3], F, REG, GT)
check("bat bien xoay + dich", abs(g1["p"][1] - g2["p"][1]) < 1e-9 and abs(g1["sig"][1] - g2["sig"][1]) < 1e-6
      and np.linalg.norm(g1["c"][1] @ T[:3, :3].T + T[:3, 3] - g2["c"][1]) < 1e-6)

# 6) v2: MLS + khoang cach toi mat phang cuc bo tren point cloud nhieu (mat phang z = 0, nhieu Gauss 1.5 mm theo z,
#    5 % diem nho ra +5 mm, phap tuyen nhieu ~15 do)
from palm.contact.geom import mls, voxel_bin   # noqa: E402
from palm.contact.ops import from_prep, prep, smooth_track   # noqa: E402

rng = np.random.default_rng(0)
xy = rng.uniform(-0.05, 0.05, (60000, 2))
z = rng.normal(0, 0.0015, 60000) + np.where(rng.random(60000) < 0.05, 0.005, 0.0)
Nn = np.c_[rng.normal(0, 0.25, (60000, 2)), np.ones(60000)]
Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
P0, N0, _ = voxel_bin(np.c_[xy, z], Nn)
P1, N1 = mls(P0, N0, 0.006)
in0 = (np.abs(P0[:, :2]) < 0.04).all(1)             # bo vien 1 cm (MLS o mep lech mot phia)
in1 = (np.abs(P1[:, :2]) < 0.04).all(1)
f0, f1 = (P0[in0, 2] > 0.004).mean(), (P1[in1, 2] > 0.004).mean()
check("MLS 6 mm: diem nho > 4 mm giam manh", f1 < 0.25 * f0, f"({f0 * 100:.1f} % -> {f1 * 100:.1f} %)")
a0, a1 = np.degrees(np.arccos(np.clip(N0[in0, 2], -1, 1))), np.degrees(np.arccos(np.clip(N1[in1, 2], -1, 1)))
check("MLS 6 mm: phap tuyen chinh hon", np.median(a1) < 0.5 * np.median(a0), f"(trung vi {np.median(a0):.1f} -> {np.median(a1):.1f} do)")
# thanh mong 4 mm: MLS khong tron hai mat (diem mat tren van o z > 0, mat duoi z < 0)
Pt, Nt = sp.P.copy(), sp.N.copy()
Pt2, _ = mls(Pt + rng.normal(0, 0.0007, Pt.shape), Nt, 0.006)
top, bot = Nt[:, 2] > 0.9, Nt[:, 2] < -0.9
check("MLS: hai mat thanh mong 4 mm khong tron vao nhau", np.median(Pt2[top, 2]) > 0.0015 and np.median(Pt2[bot, 2]) < -0.0015,
      f"(mat tren {np.median(Pt2[top, 2]) * 1000:.2f} mm, mat duoi {np.median(Pt2[bot, 2]) * 1000:.2f} mm)")
# ngon ho 7 mm tren mat phang nhieu: v1 (diem gan nhat) de bao cham nham, v2 (mat phang cuc bo tren MLS) khong
s_raw, s_v2 = Surface(P0, N0, graph=False), Surface(P1, N1, graph=False, plane=True)
nfp_raw = nfp_v2 = 0
for k in range(20):
    c = np.r_[rng.uniform(-0.03, 0.03, 2), R_F + 0.007]
    H, F = finger(c)
    nfp_raw += gaussians(s_raw, H, F, REG, GT)["p"][1] >= 0.5
    nfp_v2 += gaussians(s_v2, H, F, REG, GT)["p"][1] >= 0.5
check("ngon ho 7 mm: v2 it bao cham nham hon v1", nfp_v2 <= 1 and nfp_v2 < nfp_raw, f"(v1 {nfp_raw}/20, v2 {nfp_v2}/20)")
H, F = finger([0.0, 0.0, R_F + 0.001])
check("ngon ho 1 mm: v2 van bat cham", gaussians(s_v2, H, F, REG, GT)["p"][1] == 1.0)
H, F = finger([0.05 + R_F + 0.006, 0.0, 0.0])            # ngoai mep tam 6 mm theo ngang, ngang mat phang
pr = prep(s_v2, H, F)
check("v2: ngon ngoai mep be mat khong bi tinh cham", pr is None or from_prep(s_v2, pr, REG, GT)["p"][1] < 0.5)

# 7) lam muot theo thoi gian: tam nhay +-6 mm quanh diem co dinh -> trung vi gan diem do
pt = np.zeros((30, 1)); pt[5:25] = 1.0
ct = np.full((30, 1, 3), np.nan)
ct[5:25, 0] = np.array([0.01, 0.0, 0.0]) + rng.normal(0, 0.004, (20, 3))
ps, cs = smooth_track(pt, ct, np.ones(30, bool), 3)
e0, e1 = np.linalg.norm(ct[8:22, 0] - [0.01, 0, 0], axis=1).mean(), np.linalg.norm(cs[8:22, 0] - [0.01, 0, 0], axis=1).mean()
check("lam muot thoi gian: tam on dinh hon, bat/tat giu nguyen", e1 < 0.7 * e0 and (ps[:, 0] >= 0.5).sum() == 20,
      f"(lech TB {e0 * 1000:.1f} -> {e1 * 1000:.1f} mm)")
ct2 = ct.copy(); ct2[12, 0] = [0.08, 0.0, 0.0]                       # khung 12 pose hong (tam lech 7 cm), health thap
use = np.ones(30, bool); use[12] = False
_, cs2 = smooth_track(pt, ct2, use, 3)
check("lam muot: khung health thap lay tu khung lan can", np.linalg.norm(cs2[12, 0] - [0.01, 0, 0]) < 0.006,
      f"(lech {np.linalg.norm(cs2[12, 0] - [0.01, 0, 0]) * 1000:.1f} mm)")

print("\nKET QUA:", "TAT CA DAT" if not fails else f"{len(fails)} SAI: {fails}")
raise SystemExit(1 if fails else 0)
