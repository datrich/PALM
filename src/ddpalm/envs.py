"""Môi trường dữ liệu (chỉ ĐỌC) và thư mục làm việc / kết quả của workspace mô hình.

Dữ liệu môi trường nằm ở workspace sim (không sửa từ đây):
  arena: ~/arena_ws_sim/human_data/<task>/   (task bàn trong sheet: IsaacLab-Arena + RoboLab)
  hocap: ~/hocap_ws_sim/human_data/<task>/   (HO-Cap)
  hot3d: ~/hot3d_ws_sim/human_data/<task>/   (HOT3D, task đã lọc ở outputs/tasks; tay MANO GT)
  mỗi task: meta.json, demo_video.mp4, traj_0/cams/ (ảnh 3 D435 + calib.json), traj_0/depth/ (depth 3 D435),
            traj_0/processed_3d/{demo_obj_pose.npy, demo_palm_skin.npz (hot3d: demo_hand_mesh.npz), gt_righthand_3d_keypoints.npy}
            (GT chỉ để dựng cảnh, quay demo, chấm điểm và kiểm tra; KHÔNG vào mô hình)
Ở workspace mô hình:
  work/<env>/<task>/      đầu vào / sản phẩm trung gian của mô hình, đúng định dạng task DemoDiffusion:
                          meta.json (chép từ dữ liệu, có thêm số đo của bước retarget) + traj_0/processed_3d/
                          {obs_righthand_3d_keypoints.npz, righthand_3d_keypoints.npy, eef_pose.npy,
                           retarget_gripper_action.npy, tcp_pose.npy, gripper_touch.npy, time_warp_src.npy,
                           palm_grasp.json, palm_input_g<k>.npz} + hamer_overlay.mp4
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
MODES = {"dd": "DemoDiffusion", "dd_palm": "DemoDiffusion + PALM ở đuôi"}


def data_dir(env, task):
    d = ENVS[env] / task
    if not (d / "meta.json").exists():
        raise SystemExit(f"không có dữ liệu {d}/meta.json (môi trường {env})")
    return d


def work_dir(env, task, create=True):
    """Thư mục làm việc của mô hình cho một task; lần đầu thì chép meta.json từ dữ liệu."""
    w = WS / "work" / env / task
    if create:
        (w / "traj_0/processed_3d").mkdir(parents=True, exist_ok=True)
        if not (w / "meta.json").exists():
            shutil.copy(data_dir(env, task) / "meta.json", w / "meta.json")
    return w


def results_dir(env, task=None):
    return WS / "results" / env / (task or "")


def tasks_of(env):
    if not ENVS[env].exists():
        return []
    return sorted(p.name for p in ENVS[env].iterdir() if (p / "meta.json").exists() and (p / "traj_0/cams").exists())


def load_meta(env, task):
    return json.loads((work_dir(env, task) / "meta.json").read_text())
