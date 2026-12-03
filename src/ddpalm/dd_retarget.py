"""Hàm retarget DemoDiffusion thuần numpy (tay người -> TCP UR5e + 2F-85), dùng bởi scripts/2_retarget.py.

Chuyển từ ~/hot3d_ws_sim/scripts/08_to_demodiffusion.py ngày 02/12/2026 (người dùng yêu cầu hot3d_ws_sim chỉ giữ dữ
liệu; bản gốc nén ở docs/history/hot3d_scripts_mo_hinh_cu_20261202.tar.gz). Giữ nguyên nội dung các hàm.
Keypoint 21 điểm theo thứ tự OpenPose / HaMeR (0 cổ tay, 1-4 cái, 5-8 trỏ, 9-12 giữa, 13-16 áp út, 17-20 út), mét,
frame đế robot, 15 Hz."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

CTRL_HZ = 15
UR5E_REACH = 0.85          # m, tầm với UR5e (tính từ trục vai)
UR5E_SHOULDER_Z = 0.1625   # m, vai cao hơn đế
GRIP_MAX = 0.085           # Robotiq 2F-85
DD_OFFSET = 0.062          # offset gốc của deploy/preprocess.py


def ema(x, a):
    y = np.zeros_like(x); y[0] = x[0]
    for t in range(1, len(x)):
        y[t] = a * x[t] + (1 - a) * y[t - 1]
    return y


def ema_zero_phase(x, a=0.35):
    return ema(ema(x, a)[::-1], a)[::-1]


def hand_frame(kp, mirror):
    """Frame tay theo deploy/preprocess.py: z = hướng (ngón cái + các ngón), x = pháp tuyến mặt phẳng, y = z × x."""
    A, B, C = kp[:, 0], kp[:, 4], kp[:, [8, 12, 16, 20]].mean(1)
    BA, CA = B - A, C - A
    z = BA + CA; z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
    x = np.cross(CA, BA) * (1 if mirror else -1); x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    y = np.cross(z, x)
    return np.stack([x, y, z], 2), A, B, C


def dd_original(kp_robot):
    """Tái hiện save_eef_gripper() của deploy/preprocess.py (EMA 0.1, offset 0.062, 2F-85)."""
    kp = np.stack([ema(kp_robot[:, i], 0.1) for i in range(21)], 1)
    R, A, B, C = hand_frame(kp, mirror=False)
    pos = A - np.einsum("tij,j->ti", R, [0, 0, DD_OFFSET])
    eef = np.concatenate([pos, Rot.from_matrix(R).as_quat()], 1)
    grip = 1 - np.clip(np.linalg.norm(B - C, axis=1) / GRIP_MAX, 0, 1)
    return eef, grip


def add_approach(g, R, touch, n_app=8, n_blend=6, dist=0.08):
    """Pha tiếp cận cho gripper 2 ngón: tay người hay ôm vật từ bên hông (ngón quệt vào vật nếu robot đi theo).
    n_app bước trước lần chạm đầu: TCP đi thẳng dọc trục tiếp cận z của pose kẹp, từ điểm lùi `dist` vào tới pose kẹp;
    n_blend bước trước đó: chuyển dần từ đường tay người sang điểm pre-grasp. Hướng giữ bằng hướng kẹp."""
    idx = np.where(touch)[0]
    if not len(idx):
        return g, R
    t0 = idx[0]; g = g.copy(); R = R.copy()
    Rg, pg = R[t0].copy(), g[t0].copy(); pre = pg - Rg[:, 2] * dist
    a0 = max(0, t0 - n_app); b0 = max(0, a0 - n_blend)
    for t in range(a0, t0):
        s_ = (t - (t0 - n_app)) / n_app
        g[t] = pre + np.clip(s_, 0, 1) * (pg - pre); R[t] = Rg
    if a0 > b0:
        from scipy.spatial.transform import Slerp
        for t in range(b0, a0):
            w = (t - b0 + 1) / (a0 - b0 + 1)
            g[t] = (1 - w) * g[t] + w * pre
            R[t] = Slerp([0, 1], Rot.from_matrix([R[t], Rg]))(w).as_matrix()
    return g, R


def time_warp(pos, quat, vmax, wmax):
    """Làm chậm đoạn nhanh: bước t kéo dài max(1, v/vmax, w/wmax) lần -> chỉ số nguồn (thực) cho lưới 15 Hz mới.
    Giữ nguyên đường đi; trả về mảng src (T_new,) để nội suy mọi tín hiệu."""
    v = np.linalg.norm(np.diff(pos, axis=0), axis=1) * CTRL_HZ
    r = Rot.from_quat(quat); w = (r[1:] * r[:-1].inv()).magnitude() * CTRL_HZ
    k = np.maximum(1.0, np.maximum(v / vmax, w / wmax))
    tau = np.r_[0, np.cumsum(k)]                      # thời gian mới (bước) tại mỗi mẫu nguồn
    return np.interp(np.arange(0, tau[-1] + 1e-9, 1.0), tau, np.arange(len(pos)))


def resample(src, pos=None, quat=None, binary=None):
    i0 = np.floor(src).astype(int); a = src - i0
    out = []
    if pos is not None:
        i1 = np.minimum(i0 + 1, len(pos) - 1); out.append(pos[i0] * (1 - a)[:, None] + pos[i1] * a[:, None])
    if quat is not None:
        from scipy.spatial.transform import Slerp
        out.append(Slerp(np.arange(len(quat)), Rot.from_quat(quat))(np.clip(src, 0, len(quat) - 1)).as_quat())
    if binary is not None:
        out.append(binary[np.clip(np.round(src).astype(int), 0, len(binary) - 1)])
    return out


def soft_cap(zrel, cap, knee=0.75):
    k = knee * cap
    out = zrel.copy(); m = zrel > k
    out[m] = k + (cap - k) * np.tanh((zrel[m] - k) / (cap - k))
    return out
