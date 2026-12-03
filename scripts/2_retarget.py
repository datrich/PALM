"""Bước 2 của mô hình: retarget động học từ keypoint QUAN SÁT (bước 1) -> đầu vào DemoDiffusion cho UR5e + 2F-85.

Chép từ ~/arena_ws_sim/scripts/06_retarget_obs.py (= retarget_observed() của ~/hocap_ws_sim/scripts/05_to_demodiffusion.py cũ, nay đã xoá khỏi hocap
+ hỗ trợ NHIỀU lần cầm). Chỉ đổi đường dẫn: đọc work/<env>/<task>/ (keypoint quan sát) và GT keypoint ở dữ liệu môi
trường (chỉ để báo sai số); ghi vào work/<env>/<task>/.
  * gripper: ngưỡng thích nghi trên độ mở tay (đầu ngón cái - trung bình 4 đầu ngón), giữ meta.n_grasps đoạn đóng dài nhất;
  * pha tiếp cận thẳng 8 cm (h8.add_approach) trước MỖI lần cầm;
  * giữa hai lần cầm: nhả -> giữ -> rút dọc trục tiếp cận -> min-jerk tới điểm tiếp cận của lần sau;
  * đầu/cuối: từ/về HOME của robot, nâng tránh bàn và tránh cổ tay chạm bàn.
Không dùng pose / mesh vật hay tiếp xúc GT.

  $ISAAC_PYTHON -I scripts/2_retarget.py --env arena --tasks arena_01_pick_and_place_maple_table ...
-> work/<env>/<task>/traj_0/processed_3d/{righthand_3d_keypoints, eef_pose, retarget_gripper_action,   (định dạng gốc)
                                          tcp_pose, gripper_touch, time_warp_src}.npy                  (UR5e)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / 'src'))
from ddpalm import dd_retarget as h8  # noqa: E402  (hàm retarget chuyển từ hot3d_ws_sim 08, 02/12/2026)
from ddpalm import envs as E  # noqa: E402


def fill_gaps(kp, ok):
    """kp (T,21,3), ok (T,21): nội suy tuyến tính theo thời gian từng keypoint qua chỗ không quan sát được."""
    out = kp.copy()
    t = np.arange(len(kp))
    for j in range(kp.shape[1]):
        good = ok[:, j]
        if good.sum() < 2:
            raise SystemExit(f'keypoint {j}: chỉ {good.sum()} frame quan sát được, không retarget được')
        for c in range(3):
            out[:, j, c] = np.interp(t, t[good], kp[good, j, c])
    return out


def spans_of(g):
    idx = np.flatnonzero(np.diff(np.r_[0, np.asarray(g) > 0.5, 0]))
    return list(zip(idx[::2], idx[1::2]))


def grip_from_aperture(a, n_grasps=1, min_run=4, delay=2):
    """Như hocap 05: đóng khi độ mở < lo + 40% (hi - lo); nhả khi vượt mức đang cầm + 30% (hi - lo); bỏ đoạn < min_run.
    Khác: giữ n_grasps đoạn đóng dài nhất (task nhiều lần cầm), thay vì 1."""
    lo, hi = np.percentile(a, 5), np.percentile(a, 90)
    if hi - lo < 0.015:
        return np.zeros(len(a)), dict(open_cm=hi * 100, closed_cm=lo * 100, note='tay gần như không khép: không phát hiện cầm')
    th_close = lo + 0.4 * (hi - lo)
    g = np.zeros(len(a)); state, t0 = 0.0, 0
    for t, x in enumerate(a):
        if state == 0.0 and x < th_close:
            state, t0 = 1.0, t
        elif state == 1.0 and x > min(np.median(a[t0:t + 1]) + 0.3 * (hi - lo), hi):
            state = 0.0
        g[t] = state
    spans = [(s, e) for s, e in spans_of(g) if e - s >= min_run]
    g[:] = 0
    keep = sorted(sorted(spans, key=lambda x: x[1] - x[0])[-n_grasps:])
    for s, e in keep:
        g[s:e] = 1
    g = np.r_[np.zeros(delay), g[:-delay]] * g
    return g, dict(open_cm=hi * 100, closed_cm=lo * 100, th_close_cm=th_close * 100, n_spans_found=len(spans),
                   n_spans_kept=len(keep))


def _blend(Ta, Tb, w):
    T = np.eye(4)
    T[:3, 3] = (1 - w) * Ta[:3, 3] + w * Tb[:3, 3]
    T[:3, :3] = Slerp([0, 1], Rot.from_matrix([Ta[:3, :3], Tb[:3, :3]]))(w).as_matrix()
    return T


def _min_jerk(Ta, Tb, w):
    return _blend(Ta, Tb, 10 * w ** 3 - 15 * w ** 4 + 6 * w ** 5)


def _gripper_zlow(origin, Rc, dx, ym, dz, w):
    """Điểm thấp nhất của 2F-85: 2 pad (±1.2 cm, từ 3.5 cm sau tới 3 cm trước TCP) và thân (±4.5 cm, 13-3 cm sau TCP)."""
    pads = np.array([[dx + sx * 0.012, ym + sy * (w / 2 + 0.01), dz + sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.035, 0.03)])
    body = np.array([[dx + sx * 0.045, ym + sy * 0.05, dz + sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.13, -0.03)])
    return float((origin + np.r_[pads, body] @ Rc.T)[:, 2].min())


def home_wrap(T, grip, n_app=8, n_home0=8, n_hold=8, n_ret=8, back=0.10, n_back=15):
    """Đầu: HOME -> điểm tiếp cận lần cầm đầu. Giữa 2 lần cầm: nhả, giữ, rút `back` dọc trục tiếp cận, min-jerk tới điểm
    tiếp cận lần sau. Cuối: nhả, giữ, rút, về HOME (thêm bước nếu clip ngắn). Lần cầm cuối kéo tới hết clip (task nhấc /
    giữ vật) thì giữ nguyên. Chỉ dùng quỹ đạo tay quan sát + mặt nạ gripper."""
    from ddpalm import robot as ROBOT
    from ddpalm import ur5e as U
    ROBOT.apply(U)
    Hm = U.fk(U.HOME)
    T, grip = T.copy(), grip.copy()
    spans = spans_of(grip)
    a0 = max(0, spans[0][0] - n_app) if spans else min(len(T) - 1, n_home0 + 12)
    pre = T[a0].copy()
    h = min(n_home0, max(0, a0 - 4))
    for t in range(a0):
        T[t] = Hm if t < h else _min_jerk(Hm, pre, (t - h + 1) / (a0 - h + 1))
    if not spans:
        last = T[-1].copy(); n0 = len(T)
        T = np.concatenate([T, np.repeat(T[-1:], n_back + 1, 0)]); grip = np.r_[grip, np.zeros(n_back + 1)]
        for t in range(n0, len(T)):
            T[t] = _min_jerk(last, Hm, min(1.0, (t - n0 + 1) / n_back))
        return T, grip
    for k, (s, e) in enumerate(spans):
        t1 = e - 1
        Te = T[t1].copy(); post = Te.copy(); post[:3, 3] -= Te[:3, 2] * back
        if k < len(spans) - 1:
            a_next = max(t1 + 1, spans[k + 1][0] - n_app)
            nxt = T[a_next].copy()
            avail = a_next - (t1 + 1)
            nh = min(n_hold, avail // 3); nr = min(n_ret, (avail - nh) // 2); nb = avail - nh - nr
            for i in range(nh):
                T[t1 + 1 + i] = Te
            for i in range(nr):
                T[t1 + 1 + nh + i] = _min_jerk(Te, post, (i + 1) / nr)
            last = post if nr else Te
            for i in range(nb):
                T[t1 + 1 + nh + nr + i] = _min_jerk(last, nxt, (i + 1) / (nb + 1))
            continue
        if e >= len(T) - 2:      # đang cầm tới cuối clip: không nhả, không về HOME
            break
        h1 = t1 + 1 + n_hold
        need = h1 + n_ret + n_back + 1
        if need > len(T):
            T = np.concatenate([T, np.repeat(T[-1:], need - len(T), 0)])
            grip = np.r_[grip, np.zeros(need - len(grip))]
        for t in range(t1 + 1, h1):
            T[t] = Te
        for t in range(h1, h1 + n_ret):
            T[t] = _min_jerk(Te, post, (t - h1 + 1) / n_ret)
        e0 = h1 + n_ret
        for t in range(e0, len(T)):
            T[t] = _min_jerk(post, Hm, min(1.0, (t - e0 + 1) / n_back))
    return T, grip


def floor_lift(T, clear=0.005):
    """Nâng TCP thẳng đứng để điểm thấp nhất của 2F-85 đang mở cách mặt bàn (z = 0) >= clear."""
    T = T.copy()
    for t in range(len(T)):
        z = _gripper_zlow(T[t, :3, 3], T[t, :3, :3], 0.0, 0.0, 0.0, 0.085 - 0.02)
        if z < clear:
            T[t, 2, 3] += clear - z
    return T


def wrist_lift(T, iters=6):
    """Bước nào tâm khớp cổ tay/mặt bích UR5e thấp hơn ROBOT.WRIST_CLEAR trên mặt bàn thì nâng TCP lên phần thiếu."""
    from ddpalm import robot as ROBOT
    from ddpalm import ur5e as U
    ROBOT.apply(U)
    T = T.copy()
    lack = np.zeros(len(T))
    for _ in range(iters):
        q, _ = U.choose_branch(list(T))
        lack = np.zeros(len(T))
        for t in range(len(T)):
            for _ in range(4):
                q, _ = U.ik_step(q, T[t], max_step=0.15)
            lack[t] = max(0.0, ROBOT.WRIST_CLEAR - float(U.joint_points(q)[2:6, 2].min()))
        if lack.max() < 2e-3:
            break
        lack = np.array([lack[max(0, t - 3):t + 4].max() for t in range(len(lack))])
        T[:, 2, 3] += h8.ema_zero_phase(lack[:, None], 0.5)[:, 0] + 0.003 * (lack > 0)
    return T, float(lack.max())


def retarget_observed(env, task, args):
    ddir, tdir = E.data_dir(env, task), E.work_dir(env, task)
    meta = json.loads((tdir / 'meta.json').read_text())
    pdir = tdir / 'traj_0/processed_3d'
    obs = np.load(pdir / 'obs_righthand_3d_keypoints.npz')
    ok = obs['ok'].astype(bool)
    kp_r = fill_gaps(obs['kp'], ok)
    side = meta['hand']
    n15 = len(kp_r)
    kps = np.stack([h8.ema_zero_phase(kp_r[:, i]) for i in range(21)], 1)
    R, A, B, C = h8.hand_frame(kps, mirror=side == 'left')
    g = (B + C) / 2
    grip, ginfo = grip_from_aperture(np.linalg.norm(B - C, axis=1), n_grasps=meta.get('n_grasps', 1))
    for s, e in spans_of(grip):              # pha tiếp cận thẳng trước MỖI lần cầm
        m = np.zeros(n15, bool); m[s:e] = True
        g, R = h8.add_approach(g, R, m)
    g = np.c_[g[:, :2], h8.soft_cap(g[:, 2].copy(), args.z_cap)]
    Tt = np.tile(np.eye(4), (n15, 1, 1)); Tt[:, :3, :3] = R; Tt[:, :3, 3] = g
    Tt, grip = home_wrap(Tt, grip)
    Tt = floor_lift(Tt)
    Tt, wrist_lack = wrist_lift(Tt)
    g = Tt[:, :3, 3]
    q = Rot.from_matrix(Tt[:, :3, :3]).as_quat()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    tcp = np.c_[g, q]
    eef_dd, grip_dd = h8.dd_original(kp_r)
    src = h8.time_warp(tcp[:, :3], tcp[:, 3:], args.vmax, args.wmax)
    tcp_w = np.concatenate(h8.resample(src, pos=tcp[:, :3], quat=tcp[:, 3:]), 1)
    grip_w = h8.resample(src, binary=grip)[0]
    np.save(pdir / 'righthand_3d_keypoints.npy', kp_r.astype(np.float64))
    np.save(pdir / 'eef_pose.npy', eef_dd)
    np.save(pdir / 'retarget_gripper_action.npy', grip_dd)
    np.save(pdir / 'tcp_pose.npy', tcp_w)
    np.save(pdir / 'gripper_touch.npy', grip_w)
    np.save(pdir / 'time_warp_src.npy', src)
    dist = np.linalg.norm(g - [0, 0, h8.UR5E_SHOULDER_Z], axis=1)
    reach = float(np.mean((dist > 0.30) & (dist < h8.UR5E_REACH) & (np.linalg.norm(g[:, :2], axis=1) > 0.20)))
    gt = np.load(ddir / 'traj_0/processed_3d/gt_righthand_3d_keypoints.npy')   # GT: chỉ báo sai số
    err = np.linalg.norm(kp_r - gt, axis=-1)
    for o in meta['objects']:
        o['pos_traj_15hz'] = h8.resample(np.minimum(src, n15 - 1), pos=np.array(o['pos_traj_demo_15hz']))[0].round(4).tolist()
    meta.update(input_source='HaMeR trên 3 D435 sim + triangulation RANSAC (dd_palm_ws scripts/1_hamer_keypoints.py); retarget động học, không dùng GT',
                n_steps=len(src), slowdown=round(len(src) / n15, 2))
    meta['checks'].update(reach=reach, grasp=dict(family='hand_kinematic', **ginfo), wrist_lack_after_lift_m=wrist_lack,
                          start_end='HOME (ROBOT.HOME)',
                          obs_kp_err_mm=dict(mean=float(err.mean() * 1000), p95=float(np.percentile(err, 95) * 1000),
                                             wrist_mean=float(err[:, 0].mean() * 1000)),
                          obs_valid_frac=float(ok.all(1).mean()), obs_kp_valid_frac=float(ok.mean()),
                          grip_closed_steps=int(grip.sum()))
    (tdir / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(f'{tdir.name}: keypoint quan sát {ok.mean():.0%} hợp lệ, lệch GT {err.mean() * 1000:.0f} mm (cổ tay {err[:, 0].mean() * 1000:.0f}) | '
          f'gripper đóng {int(grip.sum())}/{n15} bước, {ginfo.get("n_spans_kept", 0)}/{meta.get("n_grasps", 1)} lần cầm | '
          f'{n15} -> {len(src)} bước robot | tầm với {reach:.0%}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', required=True, choices=list(E.ENVS))
    ap.add_argument('--tasks', nargs='+', required=True)
    ap.add_argument('--z_cap', type=float, default=0.55)
    ap.add_argument('--vmax', type=float, default=0.5)
    ap.add_argument('--wmax', type=float, default=1.5)
    args = ap.parse_args()
    for t in args.tasks:
        retarget_observed(args.env, t, args)


if __name__ == '__main__':
    main()
