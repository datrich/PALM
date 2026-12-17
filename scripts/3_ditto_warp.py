"""Bước 3 (conda ditto): DITTO gốc, giai đoạn 2 (warp quỹ đạo vật sang cảnh robot), mỗi lần chạy k một seed.

  * Trajectory dựng lại từ bản ghi demo (Trajectory.from_hands23) với quỹ đạo đã tính ở bước 1 (cache _relative_trajectory_3d,
    _lifted_2D_trajectory: giai đoạn 1 offline chạy một lần như bài báo).
  * Hàm gốc: warp_3D_onto_live_frame (LoFTR + RANSAC, Step3DMethod.loftr_ransac, mask vật khung 0 của demo)
    -> T_warp, quỹ đạo vật trong frame camera live; warp_3D_hand_onto_live_frame -> vị trí tay demo ở cảnh live;
    warp_object_mask_onto_live_frame -> mask vật ở ảnh live (lọc grasp của Contact-GraspNet).
  * RANSAC thất bại: như DITTO gốc, dùng T_warp = I (warp vật) / không dời (warp tay) rồi chạy tiếp, robot vẫn chạy;
    ghi ransac_failed_traj / ransac_failed_hand vào warp_status.json để báo cáo.
  * Đổi sang frame đế robot bằng T_robot_cam của camera live (live/cam.json).
  * GT CHỈ để kiểm: cảnh robot đặt giống hệt demo nên T_warp đúng phải bằng I trong frame đế robot.

  $DITTO_PYTHON scripts/3_ditto_warp.py --env hocap [--tasks ...] [--runs 3]
Ra: work/<env>/<task>/ditto/{warp_run<k>.npz, warp_status.json, warp_run<k>.jpg}"""
import argparse
import json
import random
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from dittopalm import envs as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--env", required=True, choices=list(E.ENVS))
ap.add_argument("--tasks", nargs="*", default=None)
ap.add_argument("--runs", type=int, default=3)
args = ap.parse_args()
tasks = args.tasks or E.tasks_of(args.env)

import torch  # noqa: E402
from flow_control.servoing import fitting_ransac  # noqa: E402

RANSAC_FAIL = []
_run = fitting_ransac.Ransac.run


def _run_logged(self, *a, **k):
    try:
        return _run(self, *a, **k)
    except ValueError:
        RANSAC_FAIL.append(1)
        raise


fitting_ransac.Ransac.run = _run_logged
import casino  # noqa: E402
from DITTO.data import Hands23Dataset  # noqa: E402
from DITTO.trajectory import Trajectory  # noqa: E402


def project(K, P):
    p = (K @ P.T).T
    return p[:, :2] / p[:, 2:3]


def overlay(rgb, mask, K, traj, hand, path, title):
    im = rgb.copy()
    if mask is not None and mask.any():
        cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cnt, -1, (0, 255, 255), 2)
    uv = project(K, traj[:, :3, 3])
    for i in range(len(uv) - 1):
        cv2.line(im, tuple(map(int, uv[i])), tuple(map(int, uv[i + 1])), (255, 0, 0), 2)
    for i, T in enumerate(traj):
        o = T[:3, 3]
        for ax, col in zip(range(3), [(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
            a = project(K, np.stack([o, o + 0.04 * T[:3, ax]]))
            cv2.line(im, tuple(map(int, a[0])), tuple(map(int, a[1])), col, 1)
    h = project(K, hand[None])[0]
    cv2.circle(im, tuple(map(int, h)), 6, (255, 0, 255), 2)
    cv2.putText(im, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.imwrite(str(path), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))


for task in tasks:
    dd = E.ditto_dir(args.env, task)
    stat = {}
    st1 = json.loads((dd / "demo_status.json").read_text()) if (dd / "demo_status.json").exists() else {"ok": False, "fail": "chua_chay_buoc_1"}
    if not st1.get("ok"):
        for k in range(1, args.runs + 1):
            stat[f"run{k}"] = dict(ok=False, fail="ditto_demo_failed", demo_fail=st1.get("fail"), error=st1.get("error", ""))
        (dd / "warp_status.json").write_text(json.dumps(stat, indent=1, ensure_ascii=False))
        print(f"[3] {args.env}/{task}: bỏ qua (bước 1 hỏng: {st1.get('fail')})", flush=True)
        continue
    try:
        D = np.load(dd / "demo_traj.npz")
        live = dd / "live"
        cam = json.loads((live / "cam.json").read_text())
        rgb_live = cv2.cvtColor(cv2.imread(str(live / "rgb.png")), cv2.COLOR_BGR2RGB)
        depth_live = np.load(live / "depth.npy").astype(np.float64)
        Kl = np.array(cam["K"], float)
        intr_live = casino.pointcloud.Intrinsics(Kl[0, 0], Kl[1, 1], Kl[0, 2], Kl[1, 2])
        xyz_live = casino.pointcloud.get_xyz(depth_live, intr_live)
        Trl = np.array(cam["T_robot_cam"], float); Trd = D["T_robot_cam"]
        traj = Trajectory.from_hands23(Hands23Dataset(dd / "demo"), n_frames=E.N_FRAMES)
        traj._relative_trajectory_3d = D["relative"]
        traj._lifted_2D_trajectory = D["lifted"]
        assert np.allclose(traj.trajectory_3D, D["traj_cam"]), "quỹ đạo dựng lại khác bước 1"
    except Exception as e:  # noqa: BLE001
        for k in range(1, args.runs + 1):
            stat[f"run{k}"] = dict(ok=False, fail="exception", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:])
        (dd / "warp_status.json").write_text(json.dumps(stat, indent=1, ensure_ascii=False))
        print(f"[3] {args.env}/{task}: LỖI {e}", flush=True)
        continue
    for k in range(1, args.runs + 1):
        t0 = time.time()
        random.seed(k); np.random.seed(k); torch.manual_seed(k)
        s = dict(ok=False, seed=k)
        try:
            RANSAC_FAIL.clear()
            warped = traj.warp_3D_onto_live_frame(rgb_live, xyz_live)
            n1 = len(RANSAC_FAIL)
            hand_w = traj.warp_3D_hand_onto_live_frame(rgb_live, xyz_live)
            n2 = len(RANSAC_FAIL) - n1
            try:
                mask_live = np.asarray(traj.warp_object_mask_onto_live_frame(rgb_live)).astype(bool)
                if mask_live.ndim == 3:
                    mask_live = mask_live[0] if mask_live.shape[0] == 1 else mask_live[..., 0]
            except Exception as e:  # noqa: BLE001
                mask_live = np.zeros(rgb_live.shape[:2], bool)
                s["mask_error"] = f"{type(e).__name__}: {e}"
            T_warp = warped[0] @ np.linalg.inv(traj.trajectory_3D[0])
            Tw_r = Trl @ T_warp @ np.linalg.inv(Trd)
            s.update(ransac_failed_traj=n1, ransac_failed_hand=n2, mask_live_px=int(mask_live.sum()),
                     checks_gt=dict(T_warp_robot_t_cm=float(np.linalg.norm(Tw_r[:3, 3]) * 100),
                                    T_warp_robot_R_deg=E.rot_deg(Tw_r[:3, :3], np.eye(3)),
                                    note="cảnh robot giống hệt demo: T_warp đúng = I trong frame đế robot"))
            np.savez(dd / f"warp_run{k}.npz", traj_cam=warped, traj_robot=np.array([Trl @ T for T in warped]), T_warp_cam=T_warp,
                     T_warp_robot=Tw_r, hand_cam=hand_w[:3, 3], hand_robot=(Trl @ hand_w)[:3, 3], mask_live=mask_live,
                     frames=D["frames"], T_robot_cam_live=Trl)
            overlay(rgb_live, mask_live, Kl, warped, hand_w[:3, 3], dd / f"warp_run{k}.jpg",
                    f"warp run{k}: T_warp lệch I {s['checks_gt']['T_warp_robot_t_cm']:.1f} cm / {s['checks_gt']['T_warp_robot_R_deg']:.0f} deg")
            s["ok"] = True                         # RANSAC hỏng (n1 / n2 > 0): dùng I như DITTO gốc, không dừng
        except Exception as e:  # noqa: BLE001
            s.update(fail="exception", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:])
        s["sec"] = round(time.time() - t0, 1)
        stat[f"run{k}"] = s
        c = s.get("checks_gt", {})
        print(f"[3] {args.env}/{task} run{k}: " + ("OK" if s["ok"] else f"HỎNG {s['fail']}: {s.get('error', '')}")
              + (f" | RANSAC hỏng (vật {s['ransac_failed_traj']}, tay {s['ransac_failed_hand']}) -> dùng I như DITTO gốc"
                 if s.get("ransac_failed_traj") or s.get("ransac_failed_hand") else "")
              + (f" | kiểm GT: T_warp lệch I {c['T_warp_robot_t_cm']:.1f} cm / {c['T_warp_robot_R_deg']:.1f}°" if c else "")
              + f" | mask live {s.get('mask_live_px')} px | {s['sec']} s", flush=True)
    (dd / "warp_status.json").write_text(json.dumps(stat, indent=1, ensure_ascii=False))
