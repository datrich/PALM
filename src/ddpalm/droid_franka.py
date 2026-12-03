"""Franka "bóng" theo đúng mô hình IK của DROID (manimo robot_ik/franka/franka_arm.xml, site `pinch_site`) — numpy.

Pi-0 DROID chỉ hiểu trạng thái/hành động của Franka 7 bậc: joint_position (7) và joint_velocity chuẩn hoá
(delta khớp / 0.2 rad mỗi bước 15 Hz). Để dùng với UR5e (6 bậc), 09_demodiffusion_sim.py giữ một Franka ảo đặt
cùng gốc với UR5e: điểm chung giữa hai robot là pose điểm kẹp (pinch/TCP) trong frame robot.
  - retarget (TCP -> vận tốc khớp Franka): `velocity_ik` = phiên bản DLS của Cartesian6dVelocityEffector DROID.
  - hành động Pi-0 (vận tốc khớp Franka) -> TCP: `step` rồi `fk`.
  - đồng bộ trạng thái Franka với TCP thật của UR5e: `solve_ik`.
Frame pinch_site trùng hướng panda_link8 (đế 2F-85 xoay -90°, site xoay +90°), cách flange 0.1558 m theo z:
z = hướng tiếp cận, y = hướng kẹp (cùng quy ước với TCP UR5e và frame tay trong 08)."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

# (pos, quat wxyz) của từng body so với body cha; mọi khớp quay quanh trục z cục bộ
_CHAIN = [((0, 0, 0.333), (1, 0, 0, 0)),
          ((0, 0, 0), (0.707107, -0.707107, 0, 0)),
          ((0, -0.316, 0), (0.707107, 0.707107, 0, 0)),
          ((0.0825, 0, 0), (0.707107, 0.707107, 0, 0)),
          ((-0.0825, 0.384, 0), (0.707107, -0.707107, 0, 0)),
          ((0, 0, 0), (0.707107, 0.707107, 0, 0)),
          ((0.088, 0, 0), (0.707107, 0.707107, 0, 0))]
_PINCH = 0.107 + 0.007 + 0.0038 + 0.145      # link7 -> link8 -> base_mount -> base -> pinch_site (theo z)
LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
HOME = np.array([0.0, -np.pi / 5, 0.0, -4 * np.pi / 5, 0.0, 3 * np.pi / 5, 0.0])   # DROID reset pose
MAX_JOINT_DELTA = 0.2
MAX_LIN_DELTA = 0.075
MAX_ROT_DELTA = 0.15


def _T(pos, qwxyz):
    T = np.eye(4); T[:3, :3] = Rot.from_quat([qwxyz[1], qwxyz[2], qwxyz[3], qwxyz[0]]).as_matrix(); T[:3, 3] = pos
    return T


_STATIC = [_T(p, q) for p, q in _CHAIN]


def _rz(a):
    c, s = np.cos(a), np.sin(a); T = np.eye(4); T[:2, :2] = [[c, -s], [s, c]]
    return T


def fk_all(q):
    """-> (T_base_pinch 4x4, list trục z và gốc của 7 khớp trong frame base)."""
    T = np.eye(4); axes, origins = [], []
    for i in range(7):
        T = T @ _STATIC[i]
        axes.append(T[:3, 2].copy()); origins.append(T[:3, 3].copy())
        T = T @ _rz(q[i])
    T = T @ _T((0, 0, _PINCH), (1, 0, 0, 0))
    return T, axes, origins


def fk(q):
    return fk_all(q)[0]


def jacobian(q):
    T, axes, origins = fk_all(q)
    p = T[:3, 3]
    J = np.zeros((6, 7))
    for i in range(7):
        J[:3, i] = np.cross(axes[i], p - origins[i]); J[3:, i] = axes[i]
    return J, T


def pose_error(T_target, T_cur):
    dp = T_target[:3, 3] - T_cur[:3, 3]
    dr = Rot.from_matrix(T_target[:3, :3] @ T_cur[:3, :3].T).as_rotvec()
    return np.r_[dp, dr]


def _dls(J, e, lam):
    return J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)


def velocity_ik(q, T_target, nullspace_gain=0.025, lam=1e-2):
    """1 bước điều khiển DROID: pose mục tiêu -> joint_velocity chuẩn hoá (như create_action_dict(cartesian_position)).
    Delta Cartesian bị giới hạn 0.075 m / 0.15 rad, delta khớp bị giới hạn 0.2 rad (chia đều theo khớp vượt nhất)."""
    J, T = jacobian(q)
    e = pose_error(T_target, T)
    if np.linalg.norm(e[:3]) > MAX_LIN_DELTA: e[:3] *= MAX_LIN_DELTA / np.linalg.norm(e[:3])
    if np.linalg.norm(e[3:]) > MAX_ROT_DELTA: e[3:] *= MAX_ROT_DELTA / np.linalg.norm(e[3:])
    dq = _dls(J, e, lam)
    N = np.eye(7) - np.linalg.pinv(J) @ J
    dq += N @ (nullspace_gain * (0.0 - q))
    # tránh giới hạn khớp (giống minimum_distance_from_joint_position_limit=0.3)
    for i in range(7):
        if q[i] + dq[i] > UPPER[i] - 0.3 and dq[i] > 0: dq[i] *= max(0.0, (UPPER[i] - q[i]) / 0.3) * 0.95
        if q[i] + dq[i] < LOWER[i] + 0.3 and dq[i] < 0: dq[i] *= max(0.0, (q[i] - LOWER[i]) / 0.3) * 0.95
    m = np.abs(dq).max() / MAX_JOINT_DELTA
    if m > 1: dq /= m
    return dq / MAX_JOINT_DELTA


def step(q, joint_velocity):
    """Áp joint_velocity chuẩn hoá (đầu ra Pi-0) như manimo joint_velocity_to_delta."""
    v = np.asarray(joint_velocity, float)
    m = np.abs(v).max()
    if m > 1: v = v / m
    return np.clip(q + v * MAX_JOINT_DELTA, LOWER, UPPER)


def solve_ik(T_target, q0, iters=100, tol=(1e-3, 1e-2)):
    """IK lặp (DLS) không giới hạn bước, để đặt/đồng bộ trạng thái Franka bóng theo một TCP cho trước."""
    q = np.array(q0, float)
    for _ in range(iters):
        J, T = jacobian(q)
        e = pose_error(T_target, T)
        if np.linalg.norm(e[:3]) < tol[0] and np.linalg.norm(e[3:]) < tol[1]:
            break
        dq = _dls(J, e, 1e-3)
        dq += (np.eye(7) - np.linalg.pinv(J) @ J) @ (0.05 * (HOME - q))
        q = np.clip(q + np.clip(dq, -0.3, 0.3), LOWER, UPPER)
    return q


def pose_to_T(p7):
    """[x,y,z,qx,qy,qz,qw] -> 4x4."""
    T = np.eye(4); T[:3, :3] = Rot.from_quat(p7[3:]).as_matrix(); T[:3, 3] = p7[:3]
    return T
