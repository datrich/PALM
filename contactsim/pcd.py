"""Point cloud GT cua vat + nhan cham theo tung diem + khung xuong / huong co tay, cho moi khung.

- Point cloud: N_PTS diem lay mau xa nhat (FPS) tren 60k diem mau be mat cua tung phan vat (he phan, co phap tuyen).
  Cung mot tap diem o moi khung (phan vat cung, pose theo part_T); KHONG bo phan bi che vi dung lam ground truth.
- Ban nhieu: camera depth kieu RealSense D435 dat tai camera ego cua dataset (camera quay video task). Nhieu do sau doc
  tia nhin sigma_z = subpix * z^2 / (f * B), luong tu 1 mm, bo diem nhin sat mep (|cos| < 0.1, giam dan toi 0.3).
  Luu do lech do sau dz + mat na hop le; giu nguyen chi so diem nen nhan cham dung chung voi ban GT.
- Nhan cham: truong Gaussian (cong thuc splats.field) tai tung diem, 7 kenh = thumb, index, middle, ring, pinky, palm
  (theo tay trai / phai) va vat-vat, trong so conf; tu Gaussian hinh hoc (geo.npz) va cua sim (contacts.npz).
- Khung xuong: MANO 21 khop (16 khop J_regressor + 5 dau ngon); robot V2D: goc cac body tay noi voi body cha.
- Co tay (khung giai phau, chung cho nguoi va robot): goc = co tay, x = co tay -> goc ngon giua, z = phap tuyen long ban
  tay (huong ra phia long ban tay, tuc phia cam vat), y = z x x. Tay phai: y huong ve phia ngon ut; tay trai: ve ngon cai.
"""
from __future__ import annotations

import json
import zlib

import numpy as np
from scipy.spatial import cKDTree

from . import splats as S
from .assets import CACHE, Asset
from .datasets import DATA, MANO_DIR, Seq
from .hands import SIDES, mano_layer

N_PTS, LAB_MIN = 8192, 0.01                          # bo nhan < 1% mot cham chac
LAB_DTYPE = np.dtype([("t", "i4"), ("part", "i1"), ("side", "i1"), ("idx", "i2"), ("w", "f2", 7)])   # side -1: vat-vat
TIPS = [745, 317, 444, 556, 673]                       # dinh dau ngon MANO: cai, tro, giua, ap ut, ut -> khop 16..20
# khop smplx: 0 co tay, 1-3 tro, 4-6 giua, 7-9 ut, 10-12 ap ut, 13-15 cai
MANO_EDGES = np.array([(0, 13), (13, 14), (14, 15), (15, 16), (0, 1), (1, 2), (2, 3), (3, 17), (0, 4), (4, 5), (5, 6),
                       (6, 18), (0, 10), (10, 11), (11, 12), (12, 19), (0, 7), (7, 8), (8, 9), (9, 20)])
WRIST, INDEX1, MIDDLE1, PINKY1 = 0, 1, 4, 7
D435 = dict(baseline_m=0.050, focal_px=447.0, subpix=0.08, depth_unit_m=0.001, graze_lo=0.1, graze_hi=0.3, z_min_m=0.1)
CHUNK = 128


def cloud(key: str, n: int = N_PTS):
    """Diem + phap tuyen (he phan) cua mesh `key`, FPS tren diem mau be mat, cache ~/taskgrasp_ws/contacts/assets."""
    f = CACHE / f"{key}_pcd{n}.npz"
    if f.exists():
        z = np.load(f)
        return z["pts"], z["nrm"]
    a = Asset(key)
    P = a.surf_p.astype(np.float64)
    sel = np.zeros(n, np.int64)
    d = np.full(len(P), np.inf)
    sel[0] = int(np.argmin(P[:, 2]))
    for i in range(1, n):
        d = np.minimum(d, ((P - P[sel[i - 1]]) ** 2).sum(1))
        sel[i] = int(np.argmax(d))
    pts, nrm = a.surf_p[sel].astype(np.float32), a.surf_n[sel].astype(np.float32)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, pts=pts, nrm=nrm)
    return pts, nrm


def camera(seq: Seq):
    """Camera ego cua dataset (quay video task): K (3,3), X (n,4,4) the gioi -> camera. V2D dung camera ego TACO goc
    (cung he the gioi, lech 0 mm). Thieu khung cuoi thi lap lai khung cuoi cung co. HOT3D: hot3d_camera."""
    if seq.dataset == "hot3d":
        return hot3d_camera(seq.name, seq.n)
    if seq.dataset == "arctic":
        e = np.load(DATA / "arctic/raw_seqs" / f"{seq.name}.egocam.dist.npy", allow_pickle=True).item()
        R, t, K = np.asarray(e["R_k_cam_np"]), np.asarray(e["T_k_cam_np"])[..., 0], np.asarray(e["intrinsics"])
        X = np.tile(np.eye(4), (len(R), 1, 1))
        X[:, :3, :3], X[:, :3, 3] = R, t
    else:
        name = seq.extra["raw_motion_file"] if seq.dataset == "v2d" else seq.name
        E = DATA / "taco/Egocentric_Camera_Parameters" / name
        if not (E / "egocentric_frame_extrinsic.npy").exists():
            return None, None
        K, X = np.loadtxt(E / "egocentric_intrinsic.txt"), np.load(E / "egocentric_frame_extrinsic.npy")
    X = np.asarray(X, np.float64)[:seq.n]
    if len(X) < seq.n:
        X = np.concatenate([X, np.repeat(X[-1:], seq.n - len(X), 0)])
    return K, X


def hot3d_camera(name: str, n: int):
    """Camera ego HOT3D (chua tai video): pose kinh (ground_truth/headset_trajectory.csv, timestamp gan nhat voi truc thoi
    gian cua hot3d_load) x T_Device_Camera (camera_models.json; Aria: camera-rgb, Quest: camera-slam-left vi khong co
    camera mau). Mo hinh pinhole voi tieu cu cua mo hinh fisheye, tam anh o giua: chi de dung anh, khong khop tung
    pixel voi anh that. Anh Aria goc nam nghieng -> xoay quanh truc quang 0 / 90 / 180 / 270 do sao cho trong luc
    trung binh huong xuong anh (+y)."""
    from scipy.spatial.transform import Rotation
    from .datasets import HOT3D, hot3d_timestamps
    seq = HOT3D / "sequences" / name
    ts, device = hot3d_timestamps(name)
    ts = ts[:n]
    cam = next(c for c in json.loads((seq / "ground_truth/camera_models.json").read_text())
               if c["label"] == ("camera-rgb" if device == "aria" else "camera-slam-left"))
    p = cam["projectionParams"]
    f = float(p[0])                                    # Aria: f, cx, cy, ...; Quest: fx, fy, cx, cy, ...
    W, H = int(cam["imageWidth"]), int(cam["imageHeight"])
    Tdc = np.eye(4)
    Tdc[:3, :3] = Rotation.from_quat(cam["T_Device_Camera"]["quaternion_wxyz"], scalar_first=True).as_matrix()
    Tdc[:3, 3] = cam["T_Device_Camera"]["translation_xyz"]
    h = np.genfromtxt(seq / "ground_truth/headset_trajectory.csv", delimiter=",", skip_header=1)
    h = h[np.argsort(h[:, 1])]
    i = np.clip(np.searchsorted(h[:, 1], ts), 1, len(h) - 1)
    i = np.where(np.abs(h[i - 1, 1] - ts) < np.abs(h[i, 1] - ts), i - 1, i)
    Twd = np.tile(np.eye(4), (len(ts), 1, 1))
    Twd[:, :3, :3] = Rotation.from_quat(h[i, 5:9], scalar_first=True).as_matrix()
    Twd[:, :3, 3] = h[i, 2:5]
    X = np.linalg.inv(Twd @ Tdc)                       # the gioi -> camera
    down = -np.array([0.0, 0.0, 1.0] if device == "aria" else [0.0, 1.0, 0.0])
    g = np.einsum("nij,j->ni", X[:, :3, :3], down).mean(0)
    Q = [Rotation.from_euler("z", 90 * k, degrees=True).as_matrix() for k in range(4)]
    k = int(np.argmax([(q @ g)[1] for q in Q]))
    X[:, :3] = np.einsum("ij,njk->nik", Q[k], X[:, :3])
    if k % 2:
        W, H = H, W
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    if len(X) < n:
        X = np.concatenate([X, np.repeat(X[-1:], n - len(X), 0)])
    return K, X


def depth_noise(pts: np.ndarray, nrm: np.ndarray, T: np.ndarray, X: np.ndarray, rng: np.random.Generator):
    """pts, nrm (N,3) he phan; T (n,4,4) phan -> the gioi; X (n,4,4) the gioi -> camera. Tra ve dz (n,N) do lech do sau
    (m) va valid (n,N). Diem nhieu o he camera = p_c * (z + dz) / z."""
    c = D435
    dz, valid = np.zeros((len(T), len(pts)), np.float16), np.zeros((len(T), len(pts)), bool)
    for s in range(0, len(T), CHUNK):
        M = X[s:s + CHUNK] @ T[s:s + CHUNK]                               # phan -> camera
        pc = np.einsum("nij,vj->nvi", M[:, :3, :3], pts) + M[:, None, :3, 3]
        nc = np.einsum("nij,vj->nvi", M[:, :3, :3], nrm)
        z = pc[..., 2]
        sig = c["subpix"] * z ** 2 / (c["focal_px"] * c["baseline_m"])
        zn = np.round((z + rng.standard_normal(z.shape) * sig) / c["depth_unit_m"]) * c["depth_unit_m"]
        cos = np.abs(np.einsum("nvj,nvj->nv", nc, pc)) / (np.linalg.norm(pc, axis=-1) + 1e-12)
        drop = np.clip((c["graze_hi"] - cos) / (c["graze_hi"] - c["graze_lo"]), 0, 1)
        dz[s:s + CHUNK] = zn - z
        valid[s:s + CHUNK] = (rng.random(z.shape) >= drop) & (z > c["z_min_m"])
    return dz, valid


def noisy_points(pts: np.ndarray, M: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """Diem nhieu o he phan cho mot khung: M (4,4) phan -> camera, dz (N,)."""
    pc = pts @ M[:3, :3].T + M[:3, 3]
    return pts + (pc * (dz.astype(np.float64) / pc[:, 2])[:, None]) @ M[:3, :3]


def labels(sp: np.ndarray, clouds: list, n_pts: int = N_PTS) -> np.ndarray:
    """Gaussian (splats / geo) -> nhan thua tren point cloud: moi dong (khung, phan, tay, diem) co 7 kenh conf."""
    out = []
    for k, (pts, nrm) in enumerate(clouds):
        s = sp[(sp["part"] == k) & (sp["conf"] > 0)]
        if not len(s):
            continue
        ii = [np.asarray(x, np.int64) for x in cKDTree(pts).query_ball_point(s["c"], 3 * s["sigma"])]
        sid = np.repeat(np.arange(len(s)), [len(x) for x in ii])
        if not len(sid):
            continue
        ii = np.concatenate(ii)
        d2 = ((pts[ii] - s["c"][sid]) ** 2).sum(1)
        g = np.exp(-d2 / (2 * s["sigma"][sid] ** 2)) * s["conf"][sid] * (
            np.einsum("ij,ij->i", nrm[ii], s["n"][sid]) > S.GATE)
        side = np.where(s["side"] >= 0, s["side"], -1)[sid].astype(np.int64)
        u, inv = np.unique((s["t"][sid].astype(np.int64) * 3 + side + 1) * n_pts + ii, return_inverse=True)
        w = np.zeros((len(u), 7))
        np.add.at(w, (inv, s["finger"][sid]), g)
        r = np.zeros(len(u), LAB_DTYPE)
        r["t"], r["side"], r["idx"], r["part"], r["w"] = u // (3 * n_pts), (u // n_pts) % 3 - 1, u % n_pts, k, w
        out.append(r[w.max(1) > LAB_MIN])
    return np.concatenate(out) if out else np.zeros(0, LAB_DTYPE)


def mano_joints(seq: Seq) -> np.ndarray:
    """(n, 2, 21, 3): 16 khop J_regressor tren luoi da tao dang + 5 dau ngon (khop 16..20)."""
    J = np.zeros((seq.n, 2, 21, 3), np.float32)
    for s, side in enumerate(SIDES):
        R = mano_layer(MANO_DIR, side, True).J_regressor.numpy()
        V = seq.hands[side].verts
        J[:, s, :16] = np.einsum("jv,nvi->nji", R, V)
        J[:, s, 16:] = V[:, TIPS]
    return J


def anatomical_frame(wrist, index1, middle1, pinky1, side: int) -> np.ndarray:
    """(…,3) moi diem -> (…,4,4). Phap tuyen long ban tay = (tro - co tay) x (ut - co tay) voi tay phai, nguoc dau
    voi tay trai (tay guong)."""
    x = middle1 - wrist
    x /= np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
    zr = np.cross(index1 - wrist, pinky1 - wrist) * (1.0 if side == 1 else -1.0)
    z = zr - (zr * x).sum(-1, keepdims=True) * x
    z /= np.linalg.norm(z, axis=-1, keepdims=True) + 1e-12
    T = np.zeros(wrist.shape[:-1] + (4, 4))
    T[..., :3, 0], T[..., :3, 1], T[..., :3, 2], T[..., :3, 3], T[..., 3, 3] = x, np.cross(z, x), z, wrist, 1.0
    return T


def mano_wrist(J: np.ndarray) -> np.ndarray:
    return np.stack([anatomical_frame(J[:, s, WRIST], J[:, s, INDEX1], J[:, s, MIDDLE1], J[:, s, PINKY1], s)
                     for s in range(2)], 1)


def robot_skeleton(scene):
    """Tay robot: nut = goc body tay (co tay = mocap w_<side>) moi khung, canh = (body, body cha). Kem khung co tay
    giai phau tu goc body goc ngon tro / giua / ut, va pose co tay goc cua V2D."""
    import mujoco
    m, seq = scene.m, scene.seq
    nodes, side = [], []
    for s, sd in enumerate(SIDES):
        ids = [m.body(f"w_{sd}").id] + [b for b in range(m.nbody) if m.body(b).name.startswith(f"{sd}/")]
        nodes += ids
        side += [s] * len(ids)
    pos = {b: i for i, b in enumerate(nodes)}
    edges = np.array([(pos[b], pos[m.body_parentid[b]]) for b in nodes if m.body_parentid[b] in pos])
    d = mujoco.MjData(m)
    P = np.zeros((seq.n, len(nodes), 3), np.float32)
    for t in range(seq.n):
        scene.set_frame(d, t)
        P[t] = d.xpos[nodes]
    names = [m.body(b).name for b in nodes]

    def find(s, key):
        return next(i for i, nm in enumerate(names) if side[i] == s and nm.endswith(key))
    W = np.stack([anatomical_frame(P[:, find(s, f"w_{sd}")].astype(np.float64), P[:, find(s, "index_MCP_VL")],
                                   P[:, find(s, "middle_MCP_VL")], P[:, find(s, "pinky_MCP_VL")], s)
                  for s, sd in enumerate(SIDES)], 1)
    raw = np.tile(np.eye(4), (seq.n, 2, 1, 1))
    from scipy.spatial.transform import Rotation
    for s, sd in enumerate(SIDES):
        raw[:, s, :3, :3] = Rotation.from_quat(seq.robot[sd]["wrist_quat"], scalar_first=True).as_matrix()
        raw[:, s, :3, 3] = seq.robot[sd]["wrist_pos"]
    return P, edges, np.array(side, np.int8), names, W, raw


def seed(key: str) -> int:
    return zlib.crc32(key.encode())
