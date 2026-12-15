"""Môi trường dữ liệu (chỉ ĐỌC) và thư mục làm việc / kết quả của workspace mô hình.

Dữ liệu môi trường nằm ở workspace sim (không sửa từ đây):
  arena: ~/arena_ws_sim/human_data/<task>/   (task bàn trong sheet: IsaacLab-Arena + RoboLab)
  hocap: ~/hocap_ws_sim/human_data/<task>/   (HO-Cap)
  hot3d: ~/hot3d_ws_sim/human_data/<task>/   (HOT3D; 4 D435 bằng 09b_render_rig4.py, mới 5 task)
  mỗi task: meta.json, demo_video.mp4,
            traj_0/rig4/  quay 4 D435 theo rig PALM @ 30 Hz (03b_render_rig4.py / 06b_render_rig4.py): cams.json,
                          cam{0..3}/{rgb,depth,mask}/%05d, DONE  (bố cục render của PALM; cam0 = "cam1" = camera gửi Pi-0)
            traj_0/processed_3d/{demo_obj_pose.npy, demo_palm_skin.npz, gt_righthand_3d_keypoints.npy}
            (GT chỉ để dựng cảnh, quay demo, chấm điểm và kiểm tra; KHÔNG vào mô hình)
Ở workspace mô hình:
  work/<env>/<task>/      meta.json (chép từ dữ liệu)
     dd/calib/            cam<i>_{intrinsics,extrinsics}.npy (định dạng collect/camera_calibration của DemoDiffusion)
     dd/traj_0/processed_3d/  hamer_kp2d.npz, righthand_3d_keypoints.npy, eef_pose.npy, retarget_gripper_action.npy
     hamer_overlay.mp4, palm_grasp.json
  work/<env>/palm_sim/    thư mục dữ liệu cho các module PALM (như palm_sim của PALM): render/rig4/<task> -> dữ liệu,
                          clips/, meshes/, private_mano -> ~/palm_perc/private_mano, fit_mano/, target_id/, eval_obj/,
                          contact/, grasp/
  results/<env>/<task>/   demo_video.mp4 + {dd, dd_palm}/run<k>/{video.mp4, metrics.json, rollout.npz}
  results/<env>/summary.md, results/<env>/logs/
"""
import json
import os
import shutil
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
ENVS = {
    "arena": Path(os.environ.get("ARENA_DATA", Path.home() / "arena_ws_sim/human_data")),
    "hocap": Path(os.environ.get("HOCAP_DATA", Path.home() / "hocap_ws_sim/human_data")),
    "hot3d": Path(os.environ.get("HOT3D_DATA", Path.home() / "hot3d_ws_sim/human_data")),
}
MODES = {"dd": "DemoDiffusion", "dd_palm": "DemoDiffusion + PALM"}
RIG = "traj_0/rig4"


def data_dir(env, task):
    d = ENVS[env] / task
    if not (d / "meta.json").exists():
        raise SystemExit(f"không có dữ liệu {d}/meta.json (môi trường {env})")
    return d


def rig_dir(env, task):
    d = data_dir(env, task) / RIG
    if not (d / "DONE").exists():
        raise SystemExit(f"chưa quay 4 D435 cho {env}/{task}: thiếu {d}/DONE (03b_render_rig4.py / 06b_render_rig4.py)")
    return d


def cams_json(env, task):
    return json.loads((rig_dir(env, task) / "cams.json").read_text())


def work_dir(env, task, create=True):
    """Thư mục làm việc của mô hình cho một task; lần đầu thì chép meta.json từ dữ liệu."""
    w = WS / "work" / env / task
    if create:
        w.mkdir(parents=True, exist_ok=True)
        if not (w / "meta.json").exists():
            shutil.copy(data_dir(env, task) / "meta.json", w / "meta.json")
    return w


def dd_dir(env, task):
    """Thư mục traj_0 theo bố cục DemoDiffusion (processed_3d/...)."""
    d = work_dir(env, task) / "dd" / "traj_0"
    (d / "processed_3d").mkdir(parents=True, exist_ok=True)
    return d


def palm_data(env):
    """Thư mục dữ liệu cho các module PALM (vai trò palm_sim của PALM), một thư mục mỗi env."""
    return WS / "work" / env / "palm_sim"


def results_dir(env, task=None):
    return WS / "results" / env / (task or "")


def tasks_of(env):
    if not ENVS[env].exists():
        return []
    return sorted(p.name for p in ENVS[env].iterdir() if (p / "meta.json").exists() and (p / RIG / "DONE").exists())


def load_meta(env, task):
    return json.loads((work_dir(env, task) / "meta.json").read_text())
