"""Đường dẫn dữ liệu (chỉ ĐỌC), thư mục làm việc / kết quả, và vài phép biến đổi dùng chung của workspace DITTO (+ PALM).

Dữ liệu môi trường (không sửa từ đây), như ~/dd_palm_ws:
  hocap: ~/hocap_ws_sim/human_data/<task>/   hot3d: ~/hot3d_ws_sim/human_data/<task>/   (arena: ~/arena_ws_sim/...)
  mỗi task: meta.json, demo_video.mp4, traj_0/rig4/{cams.json, cam{0..3}/{rgb/%05d.jpg, depth/%05d.png (mm), mask}, DONE}
            (cams.json["cams"][k] ứng với thư mục cam{k}; obj_pixels[f][k] = số pixel vật chính, mask render GT)
Ở workspace này:
  work/<env>/<task>/meta.json                 chép từ dữ liệu
  work/<env>/<task>/ditto_cam/                camera demo RIÊNG của DITTO (scripts/2b_render_demo_cam.py): demo tay
                                              quay lại bằng 1 camera lệch 20° so với camera live; cams.json, cam0/{rgb,depth,mask},
                                              DONE, preview.jpg, demo_cam.mp4. Tách khỏi rig4 (DD / PALM không dùng;
                                              rig4 chỉ dùng cho PALM và để so / kiểm)
  work/<env>/<task>/ditto/demo/               bản ghi demo theo bố cục DITTO (rgb/%05d.png, depth/%05d.npy (m, NaN = không có),
                                              intrinsics.yaml, config.yaml, images.np.npz, time_steps.yaml, hands23/, sam_refined/)
  work/<env>/<task>/ditto/demo_traj.npz       quỹ đạo vật DITTO (frame camera demo + frame đế robot), tay ở t_start
  work/<env>/<task>/ditto/live/               ảnh RGB-D camera D435 ngoài của cảnh robot (t = 0), cam.json
  work/<env>/<task>/ditto/warp_run<k>.npz     T_warp, quỹ đạo vật đã warp, tay đã warp, mask vật live (lần chạy k)
  work/<env>/<task>/ditto/grasp_ditto_run<k>.json   tư thế gắp Contact-GraspNet đã chọn (cách `ditto`)
  work/<env>/<task>/palm_grasp.json           PALM gốc (scripts/5_palm.py; kết quả có thể chép từ dd_palm_ws, xem work/PALM_NGUON.md)
  work/<env>/palm_sim/                        dữ liệu cho các module PALM (~/palm_reproduce): render/rig4/<task> -> dữ liệu, clips/,
                                              meshes/, private_mano -> ~/palm_perc/private_mano, fit_mano/, target_id/, eval_obj/, contact/
  results/<env>/<task>/{ditto, ditto_palm}/run<k>/{video.mp4, metrics.json, rollout.npz}
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
ENVS = {
    "arena": Path(os.environ.get("ARENA_DATA", Path.home() / "arena_ws_sim/human_data")),
    "hocap": Path(os.environ.get("HOCAP_DATA", Path.home() / "hocap_ws_sim/human_data")),
    "hot3d": Path(os.environ.get("HOT3D_DATA", Path.home() / "hot3d_ws_sim/human_data")),
}
MODES = {"ditto": "DITTO", "ditto_palm": "DITTO + PALM"}
RIG = "traj_0/rig4"
FPS = 30.0
N_FRAMES = 11          # DITTO config.TIME_STEPS (10 bước)


def data_dir(env, task):
    d = ENVS[env] / task
    if not (d / "meta.json").exists():
        raise SystemExit(f"không có dữ liệu {d}/meta.json (môi trường {env})")
    return d


def rig_dir(env, task):
    d = data_dir(env, task) / RIG
    if not (d / "DONE").exists():
        raise SystemExit(f"chưa quay 4 D435 cho {env}/{task}: thiếu {d}/DONE")
    return d


def cams_json(env, task):
    return json.loads((rig_dir(env, task) / "cams.json").read_text())


def work_dir(env, task, create=True):
    w = WS / "work" / env / task
    if create:
        w.mkdir(parents=True, exist_ok=True)
        if not (w / "meta.json").exists():
            shutil.copy(data_dir(env, task) / "meta.json", w / "meta.json")
    return w


def ditto_dir(env, task):
    d = work_dir(env, task) / "ditto"
    d.mkdir(parents=True, exist_ok=True)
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


def demo_cam_dir(env, task):
    return work_dir(env, task, create=False) / "ditto_cam"


def demo_cam(env, task):
    """Camera demo của DITTO (scripts/2b_render_demo_cam.py) -> dict(name, src (thư mục có rgb/%05d.jpg, depth/%05d.png mm),
    K, W, H, T_robot_cam, info). Phải có DONE và được đặt theo đúng camera live hiện tại (live/cam.json)."""
    d = demo_cam_dir(env, task)
    if not (d / "DONE").exists():
        raise SystemExit(f"chưa render camera demo DITTO cho {env}/{task}: thiếu {d}/DONE (scripts/2b_render_demo_cam.py)")
    cj = json.loads((d / "cams.json").read_text())
    live = work_dir(env, task, create=False) / "ditto" / "live" / "cam.json"
    if live.exists() and not np.allclose(json.loads(live.read_text())["T_robot_cam"], cj["live_T_robot_cam"], atol=1e-6):
        raise SystemExit(f"camera demo {d} được đặt theo camera live KHÁC camera live hiện tại ({live}): render lại bước 2b")
    pl = cj["placement"]
    return dict(name="ditto_cam", src=d / "cam0", K=cj["K"], W=int(cj["W"]), H=int(cj["H"]), T_robot_cam=cj["cams"][0]["T_robot_cam"],
                info=dict(axis_angle_to_live_deg=pl["axis_angle_to_live_deg"], azimuth_offset_deg=pl["azimuth_offset_deg"],
                          kind=pl["kind"], move_from_live_m=pl["move_from_live_m"], in_view=pl["in_view"],
                          obj_px_median=cj["obj_px_median"], obj_seen_frac=cj["obj_seen_frac"]))


def T_robot_cam(rig, k):
    c = rig["cams"][k]
    return np.array(c.get("T_robot_cam", c["T_world_cam"]), float)


# ------------------------------------------------------------------ biến đổi
def interp_T(Ta, Tb, s):
    from scipy.spatial.transform import Rotation as Rot, Slerp
    T = np.eye(4)
    T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
    T[:3, :3] = Slerp([0, 1], Rot.from_matrix([Ta[:3, :3], Tb[:3, :3]]))(s).as_matrix()
    return T


def pose_at(frames, poses, f):
    """Pose vật ở khung 30 Hz f từ các khung mốc DITTO (frames tăng dần, poses [n, 4, 4]); ngoài khoảng thì giữ đầu / cuối."""
    frames = np.asarray(frames, float)
    if f <= frames[0]:
        return np.array(poses[0])
    if f >= frames[-1]:
        return np.array(poses[-1])
    i = int(np.searchsorted(frames, f, side="right") - 1)
    s = (f - frames[i]) / max(1e-9, frames[i + 1] - frames[i])
    return interp_T(poses[i], poses[i + 1], s)


def rot_deg(Ra, Rb):
    from scipy.spatial.transform import Rotation as Rot
    return float(np.degrees(np.linalg.norm(Rot.from_matrix(Ra @ Rb.T).as_rotvec())))


def font(size=14):
    """Phông có dấu tiếng Việt cho nhãn ảnh / video (phông mặc định của PIL không có dấu)."""
    from PIL import ImageFont
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()
