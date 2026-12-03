"""UR5e + Robotiq 2F-85 (asset Isaac `Robots/UniversalRobots/ur5e/ur5e.usd`, variant Gripper=Robotiq_2f_85) — FK/IK numpy.

DH chuẩn UR5e, hiệu chỉnh với asset Isaac: base_link của asset = base DH xoay 180° quanh z (quy ước ROS), và
frame `base_link_0` (đế Robotiq) = frame 6 DH nhân hoán vị TFIX (sai số < 0.1 mm, đã đo trong sim).
TCP = điểm kẹp giữa 2 pad: base_link_0 + 0.13 m theo z (pad nằm z 0.09-0.16 m, mở 8.7 cm theo ±y).
Quy ước TCP: z = hướng tiếp cận, y = hướng kẹp (giống frame tay ở 08 và pinch_site DROID)."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

A = [0, -0.425, -0.3922, 0, 0, 0]
D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
RZ180 = np.diag([-1.0, -1.0, 1.0, 1.0])
TFIX = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])
TCP_OFFSET = 0.13
T_TCP = np.eye(4); T_TCP[2, 3] = TCP_OFFSET
LOWER = np.array([-2 * np.pi, -2 * np.pi, -np.pi, -2 * np.pi, -2 * np.pi, -2 * np.pi])
UPPER = -LOWER
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
GRIPPER_JOINTS = ["finger_joint", "right_outer_knuckle_joint", "left_inner_finger_joint", "right_inner_finger_joint",
                  "left_inner_finger_knuckle_joint", "right_inner_finger_knuckle_joint"]
GRIPPER_SIGNS = np.array([1, 1, -1, 1, -1, -1.0])   # các khớp ngón = dấu * finger_joint (thay cho mimic joint)
GRIPPER_CLOSED = 0.80                                 # rad finger_joint (0 = mở 8.5 cm)
# tư thế khởi đầu: khuỷu lên, kẹp hướng xuống, phía trước robot (+x)
HOME = np.array([0.0, -1.9, 1.9, -np.pi, -np.pi / 2, 0.0])


def fk_flange(q):
    T = RZ180.copy()
    for i in range(6):
        ct, st = np.cos(q[i]), np.sin(q[i]); ca, sa = np.cos(ALPHA[i]), np.sin(ALPHA[i])
        T = T @ np.array([[ct, -st * ca, st * sa, A[i] * ct], [st, ct * ca, -ct * sa, A[i] * st], [0, sa, ca, D[i]], [0, 0, 0, 1]])
    return T @ TFIX          # = pose base_link_0 (đế Robotiq) trong frame base_link


def joint_points(q):
    """Gốc các frame DH 1..6 (vai, khuỷu, cổ tay...) trong frame base_link — để loại nghiệm IK đâm xuống bàn."""
    T = RZ180.copy(); pts = []
    for i in range(6):
        ct, st = np.cos(q[i]), np.sin(q[i]); ca, sa = np.cos(ALPHA[i]), np.sin(ALPHA[i])
        T = T @ np.array([[ct, -st * ca, st * sa, A[i] * ct], [st, ct * ca, -ct * sa, A[i] * st], [0, sa, ca, D[i]], [0, 0, 0, 1]])
        pts.append(T[:3, 3].copy())
    return np.array(pts)


def config_penalty(q, table_z=0.0):
    """Phạt nghiệm xấu: khuỷu/cổ tay dưới mặt bàn, cánh tay trên chúc xuống (shoulder_lift ngoài [-pi, 0])."""
    P = joint_points(q)
    pen = 0.0
    if P[1, 2] < table_z + 0.08: pen += 1.0          # khuỷu
    if P[2:4, 2].min() < table_z + 0.045: pen += 1.0  # khớp wrist_1/wrist_2 (bán kính link ~4.5 cm)
    if not (-np.pi < q[1] < 0.0): pen += 0.5
    if q[2] < 0: pen += 0.05
    return pen


def fk(q):
    return fk_flange(q) @ T_TCP


def pose_error(T_target, T_cur):
    return np.r_[T_target[:3, 3] - T_cur[:3, 3], Rot.from_matrix(T_target[:3, :3] @ T_cur[:3, :3].T).as_rotvec()]


def jacobian(q, eps=1e-6):
    T0 = fk(q); J = np.zeros((6, 6))
    for i in range(6):
        dq = np.zeros(6); dq[i] = eps
        J[:, i] = pose_error(fk(q + dq), T0) / eps
    return J, T0


def ik_step(q, T_target, lam=1e-3, max_step=0.25, w_rot=1.0):
    J, T = jacobian(q)
    e = pose_error(T_target, T); e[3:] *= w_rot
    J = J.copy(); J[3:] *= w_rot
    dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
    m = np.abs(dq).max() / max_step
    if m > 1: dq /= m
    return np.clip(q + dq, LOWER, UPPER), e


def solve_ik(T_target, q0, iters=200, tol=(5e-4, 5e-3)):
    q = np.array(q0, float)
    for _ in range(iters):
        q, e = ik_step(q, T_target)
        if np.linalg.norm(e[:3]) < tol[0] and np.linalg.norm(e[3:]) < tol[1]:
            break
    e = pose_error(T_target, fk(q))
    return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))


def solve_ik_multi(T_target, seeds=None):
    """Thử nhiều seed, ưu tiên nghiệm đúng và khuỷu hướng lên (elbow > 0 với shoulder_lift < 0)."""
    if seeds is None:
        seeds = [HOME + np.r_[p, 0, 0, 0, 0, w] for p in np.linspace(-np.pi, np.pi, 13) for w in (0.0, np.pi / 2, -np.pi / 2)]
    best = None
    for s in seeds:
        q, ep, er = solve_ik(T_target, s)
        q = (q + np.pi) % (2 * np.pi) - np.pi if np.all(np.abs(q) < 2 * np.pi) else q   # gói về [-pi, pi)
        score = ep + 0.1 * er + config_penalty(q)
        if best is None or score < best[0]:
            best = (score, q, ep, er)
    return best[1], best[2], best[3]


def choose_branch(T_list, step_iters=4, max_step=0.15):
    """Chọn nghiệm IK đầu (nhánh) sao cho khi bám CẢ quỹ đạo T_list bằng ik_step thì ít lỗi + ít tư thế xấu nhất.
    UR5e 6 bậc không dư bậc -> nhánh được giữ suốt quỹ đạo, phải chọn ngay từ đầu. -> (q_init, info)."""
    seeds = [HOME + np.r_[p, l, 0, w1, w2, 0] for p in np.linspace(-np.pi, np.pi, 9) for l in (0.0, 0.8)
             for w1 in (0.0, np.pi) for w2 in (0.0, np.pi)]
    cands = []
    sols = [solve_ik(T_list[0], sd) for sd in seeds]
    tol = 0.01 if any(ep <= 0.01 and er <= 0.05 for _, ep, er in sols) else min(0.15, min(ep for _, ep, _ in sols) + 0.01)
    for q, ep, er in sols:
        if ep > tol or (tol == 0.01 and er > 0.05):
            continue
        q = (q + np.pi) % (2 * np.pi) - np.pi
        if any(np.abs(q - c).max() < 0.05 for c in cands):
            continue
        cands.append(q)
    best = None
    for q0 in cands:
        q = q0.copy(); err = 0.0; pen = config_penalty(q)
        for T in T_list[1:]:
            for _ in range(step_iters):
                q, _ = ik_step(q, T, max_step=max_step)
            err += np.linalg.norm(pose_error(T, fk(q))[:3]); pen += config_penalty(q)
        n = max(1, len(T_list) - 1)
        score = err / n + 0.05 * pen / n
        if best is None or score < best[0]:
            best = (score, q0, err / n, pen / len(T_list))
    if best is None:
        q, ep, er = solve_ik_multi(T_list[0])
        return q, dict(n_branches=0, mean_err=ep, penalty=config_penalty(q))
    return best[1], dict(n_branches=len(cands), mean_err=best[2], penalty=best[3])
