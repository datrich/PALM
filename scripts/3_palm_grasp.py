"""PALM (~/palm_reproduce: checkpoint M1 m1_A3v3g05_f1_s0 + cầu nối bridge_wrist2) cho các task Arena -> tư thế kẹp
2F-85 cho UR5e, để scripts/run_robot.py --palm gắn vào ĐUÔI DemoDiffusion (cách A, README palm_reproduce mục 5.4).
Chép từ ~/hocap_ws_sim/scripts/14_palm_grasp.py (cùng cách dựng đầu vào, cùng mô hình), khác: hỗ trợ task NHIỀU lần
cầm (tabletop_sort_cubes: 2 khối) -> mỗi đoạn khép của lịch gripper DemoDiffusion một tư thế PALM riêng.

KHÔNG dùng GT (pose / mesh / khối lượng vật của Arena, keypoint GT của tay PALM) làm đầu vào mô hình. Mọi đầu vào lấy từ
quan sát trong sim (giống rig thật):
  * tách vật (02/12): điểm ở frame đầu mà tới frame demo cuối đã trống (depth sâu hơn >= 1 cm: vật được dời đi), rồi cụm
    gần chỗ tay nắm. Trước đó chỉ lấy cụm gần chỗ tay nắm -> dính bàn phím (táo, task 10) / nhầm khối bên cạnh khi HaMeR
    lệch 6 cm (thằn lằn, task 9).
  * point cloud vật: ảnh depth 3 D435 ngoài ở frame demo đầu (~/arena_ws_sim/scripts/03_render_obs.py --depth), thêm nhiễu D435 như
    tws/inputs.noisy_view (sigma_z = 0,08 z^2 / (f B), lượng tử 1 mm, bỏ điểm nhìn sát mép); mặt bàn = RANSAC trên
    depth; tách vật = cụm điểm trên bàn gần chỗ tay nắm (keypoint HaMeR lúc khép), bỏ điểm sát tay người ở frame đầu.
  * pháp tuyến: PCA 16 điểm gần, định hướng về camera của view (= contact_data.estimate_normals).
  * hệ G: z lên (frame đế robot đã z lên, mặt bàn z = 0), gốc = khối tâm ước lượng `extrude` (inputs.com_estimates).
  * TWS: pose vật ước lượng = vật gắn cứng vào khung cổ tay quan sát (HaMeR) từ lúc khép tới lúc nhả:
    O(t) = W(t) W(t_g)^-1 O(t0) -> wrench.task_wrench (Newton-Euler trên đơn vị khối lượng), các khung đã nhấc >= 1,5 cm.
  * cổ tay lúc t_g: keypoint 0 (HaMeR) ở frame demo lúc khép (lịch gripper của DemoDiffusion, gripper_touch.npy).
  * nhãn y (chỉ để đo D_h, không vào mạng) = 0 -> D_h = nan; methods=("pred",) nên oracle gtw2 không chạy.
Định dạng mẫu M1 (cấu hình A3, = contact_data.ContactSet[i]): pts (2048,3), feat (2048,5) = [pháp tuyến, độ cao trên
mặt đỡ, act = 0], glob (1,) = [resting], tws (64,9) = [tws/9,81, g_dir], tws_mask (64,), fps_idx (848,).

Đọc: depth ở dữ liệu môi trường <data>/<task>/traj_0/depth/; keypoint HaMeR + lịch gripper ở work/<env>/<task>/.
Ra: work/<env>/<task>/traj_0/processed_3d/palm_grasp.json: {"found": tất cả lần cầm có tư thế, "grasps": [ {T_tcp_robot 4x4 cho
UR5e: z = hướng tiếp cận, y = trục kẹp, gốc = giữa 2 pad lúc MỞ; t_close_step; ...}, ... ]} + palm_input_g<k>.npz.

  $PALM_PYTHON scripts/3_palm_grasp.py --env arena --tasks arena_01_pick_and_place_maple_table ... [--device cuda]
"""
import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

PALM = Path(os.environ.get("PALM_REPRO", Path.home() / "palm_reproduce"))
sys.path.insert(0, str(PALM / "palm"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ddpalm import envs as E  # noqa: E402
from tws import contact_data as D  # noqa: E402
from tws import gripper_bridge as GB  # noqa: E402
from tws import inputs as I  # noqa: E402
from tws import wrench as W  # noqa: E402

CKPT = PALM / "checkpoints" / "m1_A3v3g05_f1_s0"
CALIB = PALM / "checks" / "data" / "calib" / "calib_2f85.json"
FPS = 15.0
N_POINTS, N_TWS = 2048, 64


# ------------------------------------------------------------------ point cloud từ depth
def backproject(dz, K, T, rng, max_d=2.0, step=1, extra=None):
    """Ảnh depth (khoảng cách tới mặt phẳng ảnh) -> điểm frame robot, nhiễu D435 dọc tia (như inputs.noisy_view)."""
    h, w = dz.shape
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = dz[::step, ::step]
    m = np.isfinite(z) & (z > 0.1) & (z < max_d)
    ex = None if extra is None else extra[::step, ::step][m]
    u, v, z = u[m].astype(float), v[m].astype(float), z[m].astype(float)
    c = I.D435
    sig = c["subpix"] * z ** 2 / (K[0, 0] * c["baseline_m"])
    zn = np.round((z + rng.standard_normal(len(z)) * sig) / c["depth_unit_m"]) * c["depth_unit_m"]
    pc = np.c_[(u - K[0, 2]) / K[0, 0] * zn, (v - K[1, 2]) / K[1, 1] * zn, zn]
    P = pc @ T[:3, :3].T + T[:3, 3]
    return P if extra is None else (P, ex)


def ransac_table(P, rng, iters=300, tol=0.004):
    """Mặt bàn: mặt phẳng gần nằm ngang có nhiều điểm nhất (frame robot z lên). -> độ cao z bàn (giả sử ngang)."""
    best, bz = -1, 0.0
    for _ in range(iters):
        a = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(a[1] - a[0], a[2] - a[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n[2]) < 0.98:
            continue
        k = int((np.abs((P - a[0]) @ n) < tol).sum())
        if k > best:
            best, bz = k, float(a[:, 2].mean())
    inl = np.abs(P[:, 2] - bz) < tol
    return float(np.median(P[inl, 2])), int(inl.sum())


def clusters(P, r=0.008):
    """Thành phần liên thông (bán kính r) -> nhãn cụm."""
    tree = cKDTree(P)
    pairs = tree.query_pairs(r, output_type="ndarray")
    lab = np.arange(len(P))

    def find(i):
        while lab[i] != i:
            lab[i] = lab[lab[i]]
            i = lab[i]
        return i
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            lab[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(len(P))])


def hand_segments_dist(P, kp):
    """Khoảng cách điểm tới khung xương tay (21 keypoint, các đốt theo thứ tự OpenPose)."""
    bones = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
             (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
    d = np.full(len(P), np.inf)
    for a, b in bones:
        A, B = kp[a], kp[b]
        ab = B - A
        t = np.clip(((P - A) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - (A + t[:, None] * ab), axis=1))
    return d


def fill_gaps(kp, ok):
    out = kp.copy()
    t = np.arange(len(kp))
    for j in range(kp.shape[1]):
        g = ok[:, j]
        for c in range(3):
            out[:, j, c] = np.interp(t, t[g], kp[g, j, c])
    return out


def wrist_frames(kp):
    """Khung cổ tay từ keypoint (x: cổ tay -> gốc ngón giữa, z: pháp tuyến lòng bàn tay), gốc = keypoint 0."""
    x = kp[:, 9] - kp[:, 0]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    z = np.cross(kp[:, 5] - kp[:, 0], kp[:, 17] - kp[:, 0])
    z -= (z * x).sum(1, keepdims=True) * x
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    T = np.tile(np.eye(4), (len(kp), 1, 1))
    T[:, :3, 0], T[:, :3, 1], T[:, :3, 2], T[:, :3, 3] = x, np.cross(z, x), z, kp[:, 0]
    return T


def smooth_T(T, sigma=1.5):
    """Làm mịn Gauss theo thời gian (vị trí + quaternion), như sim_replay (sigma = 1,5 khung)."""
    from scipy.ndimage import gaussian_filter1d
    q = Rot.from_matrix(T[:, :3, :3]).as_quat()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    out = T.copy()
    out[:, :3, :3] = Rot.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    out[:, :3, 3] = gaussian_filter1d(T[:, :3, 3], sigma, axis=0, mode="nearest")
    return out


# ------------------------------------------------------------------ M1
_MODEL = {}


def m1_predict(item, device):
    import torch
    from tws import train_contact as T
    if not _MODEL:
        c = json.loads((CKPT / "config.json").read_text())
        cfg = T.TrainCfg(**{k: tuple(v) if k == "datasets" else v for k, v in c["cfg"].items()})
        dev = torch.device(device)
        ck = torch.load(CKPT / "ckpt_best.pt", map_location=dev, weights_only=False)
        assert ck["hash"] == c["hash"], "checkpoint không khớp config.json"
        model = T.make_model(cfg).to(dev)
        model.load_state_dict(ck["ema"])
        model.eval()
        _MODEL.update(model=model, dev=dev, cfg=cfg, T=T)
    model, dev, cfg, T = _MODEL["model"], _MODEL["dev"], _MODEL["cfg"], _MODEL["T"]
    b = T.to_dev(D.collate([item]), dev)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda" and cfg.amp == "bf16"):
        return model.predict(b).float().clamp(0, 1).cpu().numpy()[0]          # (1, N, 3)


def pad_advance(width):
    """2F-85: tâm mặt trong pad tiến thêm theo hướng tiếp cận khi khép tới độ mở `width` (bảng hiệu chỉnh của PALM)."""
    tab = json.loads(CALIB.read_text())["table"]
    w = np.array([r["width"] for r in tab]); z = np.array([r["center"][2] for r in tab])
    o = np.argsort(w)
    return float(np.interp(width, w[o], z[o]) - z[np.argmax(w)])


# ------------------------------------------------------------------ một task
MOVED_M = 0.01


def load_cloud(ddir, rng):
    """Point cloud frame demo đầu (3 D435) + cờ `moved`: pixel mà ở frame demo CUỐI depth sâu hơn >= 1 cm (vật ở đó đã
    được dời đi, lộ mặt phía sau). Là quan sát camera (không GT); thiếu depth_end thì moved = None."""
    P, C, cams, M = [], [], [], []
    for n in ("cam1", "cam2", "cam3"):
        z = np.load(ddir / f"{n}.npz")
        T = z["T_robot_cam"].astype(float)
        if "depth_end" in z:
            d0, d1 = z["depth"], z["depth_end"]
            mv = (np.isfinite(d0) & (d0 > 0)) & (~(np.isfinite(d1) & (d1 > 0)) | (d1 - d0 > MOVED_M))
            p, m = backproject(d0, z["K"].astype(float), T, rng, extra=mv)
            M.append(m)
        else:
            p = backproject(z["depth"], z["K"].astype(float), T, rng)
        P.append(p); C.append(np.full(len(p), len(cams))); cams.append(T[:3, 3])
    return np.concatenate(P), np.concatenate(C), np.stack(cams), (np.concatenate(M) if len(M) == 3 else None)


def one_grasp(name, k, P, C, cam_pos, moved, kp, t_c, t_r, src, tcp_demo, pdir, args, rng):
    """Một lần cầm (bước robot t_c..t_r của lịch gripper DemoDiffusion) -> dict kết quả PALM."""
    n15 = len(kp)
    f_c, f_r = int(round(min(src[t_c], n15 - 1))), int(round(min(src[t_r], n15 - 1)))   # frame demo 15 Hz
    anchor = (kp[f_c, 4] + kp[f_c, [8, 12, 16, 20]].mean(0)) / 2      # chỗ tay nắm (như TCP của DemoDiffusion)
    base = dict(grasp=k, t_close_step=t_c, t_release_step=t_r, f_close_demo=f_c, f_release_demo=f_r)
    near = np.linalg.norm(P[:, :2] - anchor[:2], axis=1) < 0.6
    table_z, n_tab = ransac_table(P[near][rng.choice(near.sum(), min(near.sum(), 60000), replace=False)], rng)
    keep = near & (P[:, 2] > table_z + I.TABLE_EPS + 0.002) & (P[:, 2] < table_z + 0.5)
    keep &= hand_segments_dist(P, kp[0]) > 0.025                      # bỏ tay người ở frame đầu (nếu lọt vào ảnh)
    keep_all = keep.copy()
    if moved is not None:          # chỉ giữ vùng vật được dời: điểm đã trống sau demo + điểm cách chúng <= 1 cm (đáy vật,
        mv = keep & moved          # nơi mặt bàn lộ ra sâu hơn < 1 cm). Tách được vật chạm vật khác / vật đứng cạnh
        if mv.sum() >= 50:
            dm, _ = cKDTree(P[mv]).query(P[keep], distance_upper_bound=0.0101)
            k_idx = np.flatnonzero(keep); keep[k_idx[~np.isfinite(dm)]] = False

    def near_cluster(keep_):
        Q_, Cq_ = P[keep_], C[keep_]
        vox = np.unique(np.floor(Q_ / 0.002).astype(np.int64), axis=0, return_index=True)[1]   # voxel 2 mm cho phân cụm
        Q_, Cq_ = Q_[vox], Cq_[vox]
        lab = clusters(Q_)
        best, bd_ = None, np.inf
        for l in np.unique(lab):
            m_ = lab == l
            if m_.sum() < 50:
                continue
            d = float(np.linalg.norm(Q_[m_] - anchor, axis=1).min())
            if d < bd_:
                best, bd_ = l, d
        if best is None:
            return None, None, bd_
        return Q_[lab == best], Cq_[lab == best], bd_

    Q, Cq, bd = near_cluster(keep)
    seg = "moved"
    # vật được xoay / dựng TẠI CHỖ (task 5: cốc nằm -> dựng): frame cuối vật vẫn chiếm gần hết chỗ cũ, vùng "đã trống"
    # chỉ còn mẩu nhỏ (65 điểm, 2 cm) -> PALM nhận nhầm vật. Khi cụm theo thay đổi depth < 300 điểm, quay về cụm điểm trên
    # bàn gần chỗ tay nắm (không GT). Mọi task khác có >= 1000 điểm: không đổi (02/12/2026)
    if moved is not None and (Q is None or len(Q) < 300):
        Q2, Cq2, bd2 = near_cluster(keep_all)
        if Q2 is not None and bd2 <= 0.08:
            Q, Cq, bd, seg = Q2, Cq2, bd2, "near_anchor (vùng đã dời quá nhỏ: vật xoay tại chỗ)"
    if Q is None or bd > 0.08:
        return dict(base, found=0, reason=f"không tách được vật gần chỗ tay nắm (gần nhất {bd * 100:.1f} cm)")
    base["segmentation"] = seg
    # ---- pháp tuyến theo từng view (định hướng về camera của view), bỏ điểm nhìn sát mép như D435
    nrm = np.zeros_like(Q)
    for c in range(len(cam_pos)):
        s = Cq == c
        if s.sum() >= 8:
            nrm[s] = D.estimate_normals(Q[s], cam_pos[c], 16)
    ray = Q - cam_pos[Cq]
    cos = np.abs((nrm * ray).sum(1)) / np.linalg.norm(ray, axis=1)
    c = I.D435
    keep = rng.random(len(Q)) >= np.clip((c["graze_hi"] - cos) / (c["graze_hi"] - c["graze_lo"]), 0, 1)
    Q, nrm, Cq = Q[keep], nrm[keep], Cq[keep]
    # ---- hệ G: z lên, gốc = khối tâm ước lượng (extrude: vật tựa bàn)
    support_z = table_z
    ce = I.com_estimates(Q, support_z, True)
    com = ce[2] if np.isfinite(ce[2]).all() else ce[1]
    Qg = Q - com
    L = float(np.linalg.norm(Qg, axis=1).max())
    # ---- TWS: vật gắn cứng vào cổ tay quan sát từ lúc khép, tới lúc nhả
    Wt = smooth_T(wrist_frames(kp))
    O = np.tile(np.eye(4), (n15, 1, 1)); O[:, :3, 3] = com
    for t in range(f_c, n15):
        tt = min(t, f_r)
        O[t] = Wt[tt] @ np.linalg.inv(Wt[f_c]) @ O[f_c]
    ext = np.r_[Qg, np.c_[Qg[:, :2], np.full(len(Qg), support_z - com[2])]]
    C2 = np.cov(ext.T)
    Iu = np.trace(C2) * np.eye(3) - C2                                 # quán tính / khối lượng (phân bố điểm)
    w, _ = W.task_wrench(O[:, None], [np.zeros(3)], [Iu], [1.0], 0, np.array([0, 0, 1.0]), FPS, L)
    lifted = O[:, 2, 3] - com[2] > W.LIFT_M
    held = np.zeros(n15, bool); held[f_c:f_r + 1] = True
    held &= lifted
    held[: W.SG_WIN // 2] = held[n15 - W.SG_WIN // 2:] = False
    th = np.flatnonzero(held)
    if len(th):
        tws_full = w[th]
        g_dir = np.einsum("nji,j->ni", O[th, :3, :3], np.array([0, 0, -1.0]))    # trọng lực trong hệ vật (= G lúc t0)
    else:                                                                       # không thấy nhấc: chỉ giữ tĩnh
        tws_full, g_dir = np.array([[0, 0, W.G, 0, 0, 0.0]]), np.array([[0, 0, -1.0]])
    # ---- mẫu M1 (A3)
    sel = rng.choice(len(Qg), N_POINTS, replace=len(Qg) < N_POINTS)
    pts = Qg[sel].astype(np.float32)
    nn = nrm[sel].astype(np.float32)
    feat = np.c_[nn, pts[:, 2:3] - (support_z - com[2]), np.zeros((N_POINTS, 1))].astype(np.float32)
    j = rng.choice(len(tws_full), N_TWS, replace=len(tws_full) < N_TWS)
    item = dict(pts=pts, feat=feat, y=np.zeros((N_POINTS, 3), np.float32), glob=np.array([1.0], np.float32),
                fps_idx=D.fps_levels(pts), tws=np.c_[tws_full[j] / 9.81, g_dir[j]].astype(np.float32),
                tws_mask=np.ones(N_TWS, np.float32))
    pred = m1_predict(item, args.device)
    wrist = kp[f_c, 0] - com                                           # D_g = I lúc khép (vật chưa dời)
    seed = zlib.crc32(f"{name}/g{k}".encode())
    b = GB.bridge_wrist2(pts.astype(np.float64), nn.astype(np.float64), pred.astype(np.float64),
                         np.zeros((N_POINTS, 3)), tws_full, L, wrist, seed=seed, methods=("pred",), side=True, tag="w2")
    kk = "br_predw2_2f85"
    fin = lambda x: None if not np.isfinite(x) else float(x)
    res = dict(base, found=int(b[f"{kk}_found"]), feas=float(b[f"{kk}_feas"]), nstar_mg=fin(b[f"{kk}_nstar"]),
               width_m=fin(b[f"{kk}_width"]), wang_deg=fin(b[f"{kk}_wang"]),
               n_obj_pts=int(len(Q)), table_z=table_z, com_est=com.tolist(), L=L, n_tws=int(len(th)),
               obj_extent_cm=((Q.max(0) - Q.min(0)) * 100).round(1).tolist(), anchor_dist_cm=bd * 100,
               pred_max=[float(x) for x in pred[0].max(0)])
    np.savez_compressed(pdir / f"palm_input_g{k}.npz", **item, pred=pred, com=com, Q_robot=Q, tws_full=tws_full,
                        obj_T_est=O, wrist_T=Wt)
    if res["found"]:
        p = np.asarray(b[f"{kk}_pose"], float)
        c_g, ex, ez, wd = p[:3], p[3:6], p[6:9], p[9]
        ex /= np.linalg.norm(ex); ez -= (ez @ ex) * ex; ez /= np.linalg.norm(ez)
        Rt = np.stack([np.cross(ex, ez), ex, ez], 1)                   # UR5e TCP: x = y × z, y = trục kẹp, z = tiếp cận
        adv = pad_advance(wd)
        Tt = np.eye(4); Tt[:3, :3] = Rt; Tt[:3, 3] = c_g + com - adv * ez   # gốc TCP = giữa 2 pad lúc MỞ
        Tf = Tt.copy(); Tf[:3, :2] *= -1                                # đối xứng 180° quanh trục tiếp cận
        Rd = Rot.from_quat(tcp_demo[t_c, 3:]).as_matrix()
        dev = lambda R: np.degrees(np.arccos(np.clip((np.trace(Rd.T @ R) - 1) / 2, -1, 1)))
        if dev(Tf[:3, :3]) < dev(Tt[:3, :3]):
            Tt = Tf
        res.update(T_tcp_robot=Tt.tolist(), center_robot=(c_g + com).tolist(), pad_advance_m=adv,
                   approach_dir=ez.tolist(), dev_from_demo_tcp_deg=float(dev(Tt[:3, :3])),
                   dist_from_demo_tcp_cm=float(np.linalg.norm(Tt[:3, 3] - tcp_demo[t_c, :3]) * 100))
    return res


def run(env, task, args):
    ddir, tdir = E.data_dir(env, task), E.work_dir(env, task)
    rng = np.random.default_rng(zlib.crc32(tdir.name.encode()) + args.seed)
    pdir = tdir / "traj_0/processed_3d"
    # ---- keypoint quan sát + lịch gripper của DemoDiffusion (chỉ từ quan sát)
    obs = np.load(pdir / "obs_righthand_3d_keypoints.npz")
    kp = fill_gaps(obs["kp"].astype(float), obs["ok"].astype(bool))
    grip = np.load(pdir / "gripper_touch.npy")
    src = np.load(pdir / "time_warp_src.npy")
    tcp_demo = np.load(pdir / "tcp_pose.npy")
    e = np.flatnonzero(np.diff(np.r_[0, (grip > 0.5).astype(int), 0]))
    spans = [(int(a), int(b) - 1) for a, b in zip(e[::2], e[1::2])]
    out = dict(task=tdir.name, grasps=[],
               input_source="depth 3 D435 sim (nhiễu D435) + keypoint HaMeR + lịch gripper DemoDiffusion; không dùng GT")
    if not spans:
        out.update(found=0, reason="demo không có pha khép tay")
    else:
        P, C, cam_pos, moved = load_cloud(ddir / "traj_0/depth", rng)
        out["segmentation"] = "đổi depth frame đầu -> cuối (vật được dời) + cụm gần chỗ tay nắm" if moved is not None else "cụm gần chỗ tay nắm"
        for k, (t_c, t_r) in enumerate(spans):
            out["grasps"].append(one_grasp(tdir.name, k, P, C, cam_pos, moved, kp, t_c, t_r, src, tcp_demo, pdir, args, rng))
        out["found"] = int(all(g["found"] for g in out["grasps"]))
    (pdir / "palm_grasp.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=list(E.ENVS))
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for t in args.tasks:
        r = run(args.env, t, args)
        for g in r["grasps"]:
            if g["found"]:
                print(f"{t} lần cầm {g['grasp']}: PALM có tư thế | độ mở {g['width_m'] * 100:.1f} cm, N* {g['nstar_mg']} mg, "
                      f"feas {g['feas']:.2f}, {g['n_obj_pts']} điểm vật (bao {g['obj_extent_cm']} cm), {g['n_tws']} khung TWS | "
                      f"lệch TCP demo {g['dist_from_demo_tcp_cm']:.1f} cm / {g['dev_from_demo_tcp_deg']:.0f}°", flush=True)
            else:
                print(f"{t} lần cầm {g['grasp']}: PALM KHÔNG có tư thế (found=0) {g.get('reason', '')}", flush=True)
        if not r["grasps"]:
            print(f"{t}: {r.get('reason')}", flush=True)


if __name__ == "__main__":
    main()
