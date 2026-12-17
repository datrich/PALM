"""Bước 2 (Isaac): dựng cảnh robot (giống hệt cảnh demo, robot ở HOME), đặt camera D435 NGOÀI cho DITTO và chụp RGB-D ở t = 0.

Camera live là một D435 ngoài, đặt cao phía sau hoặc chếch đế robot, nhìn chéo xuống bàn khoảng
40–50°, sao cho thấy được vật tương tác trên bàn (bài DITTO: ZED2i trên cột của đế di động, khác góc với camera quay demo).
  * Nội tham = rig D435 (640x480, K của cams.json). Depth = distance_to_image_plane (lý tưởng, như depth rig4 của demo).
  * Ứng viên: camera cách gốc đế 0,40 / 0,60 / 0,80 m (ngang) theo phương vị 180° (ngay sau đế), 150 / 210°, 135 / 225°,
    120 / 240° (chếch); góc nhìn xuống 45°, 40°, 50°; nhìn vào tâm các vật tay chạm trong demo (pose đầu, GT CHỈ để đặt camera).
    Hợp lệ: vật chính và mọi vật tay chạm nằm TRỌN trong khung (không pixel nào trong dải 3 px sát mép ảnh) và mỗi vật tay
    chạm thấy >= 100 px. Trong các ứng viên hợp lệ, chọn cái đầu tiên theo thứ tự ưu tiên (bán kính nhỏ trước, nhìn xuống
    45° trước, rồi phương vị theo thứ tự trên) mà pixel vật chính >= 80 % ứng viên hợp lệ tốt nhất. Không có ứng viên hợp lệ
    -> lấy ứng viên nhiều pixel vật chính nhất (ghi cờ). Mask render CHỈ để đặt camera; không vào mô hình.
  $ISAAC: python scripts/2_live_snapshot.py --env hocap --task <task>
Ra: work/<env>/<task>/ditto/live/{rgb.png, depth.npy (m, NaN = không có), cam.json}; ảnh so camera demo ↔ live: ditto_cam/preview.jpg (bước 2b)"""
import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--env", required=True, choices=["arena", "hocap", "hot3d"])
ap.add_argument("--task", required=True)
ap.add_argument("--radii", type=float, nargs="+", default=[0.40, 0.60, 0.80], help="m, khoảng cách ngang camera -> gốc đế robot")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.enable_cameras = True
args.headless = True
app = AppLauncher(args).app


def _die(*exc):
    import traceback
    traceback.print_exception(*exc); sys.stdout.flush(); os._exit(1)


sys.excepthook = _die
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from dittopalm import envs as E  # noqa: E402
from dittopalm import scene as SC  # noqa: E402

RIG = E.cams_json(args.env, args.task)
K = np.array(RIG["K"], float); W, H = int(RIG.get("W", 640)), int(RIG.get("H", 480))
S = SC.Scene(args.env, args.task, semantic=True)
S.add_camera("live", K, W, H, data_types=["rgb", "distance_to_image_plane", "semantic_segmentation"])
S.reset()
meta = S.meta
idx_touch = [i for i, o in enumerate(meta["objects"]) if o.get("main") or o.get("touched")]
i_main = next(i for i, o in enumerate(meta["objects"]) if o.get("main"))
P0 = S.start_poses[:, :3]
tgt = P0[idx_touch].mean(0)
tgt[2] = max(tgt[2], 0.0)
AZ = [180, 150, 210, 135, 225, 120, 240]
PITCH = [45, 40, 50]


def pose_of(az, pitch, r):
    a = np.radians(az)
    eye = np.array([r * np.cos(a), r * np.sin(a), 0.0])
    d = np.linalg.norm(eye[:2] - tgt[:2])
    eye[2] = tgt[2] + d * np.tan(np.radians(pitch))
    T = np.eye(4); T[:3, :3] = SC.look_R(eye, tgt); T[:3, 3] = eye
    return T


def render(T):
    S.set_camera_pose("live", T)
    for _ in range(4):
        S.sim.step(render=True)
    return S.grab("live", "rgb"), S.grab("live", "depth"), S.grab("live", "semantic")


RADII = list(args.radii)
B = 3
edge = np.ones((H, W), bool); edge[B:-B, B:-B] = False
cands = []
for r in RADII:
    for pitch in PITCH:
        for az in AZ:
            T = pose_of(az, pitch, r)
            _, _, lab = render(T)
            px = [int((lab == i + 1).sum()) for i in range(len(meta["objects"]))]
            cut = [int(((lab == i + 1) & edge).sum()) for i in range(len(meta["objects"]))]
            ok = all(cut[i] == 0 and px[i] >= 100 for i in idx_touch + [i_main])
            cands.append(dict(radius=r, az=az, pitch=pitch, eye=T[:3, 3].round(3).tolist(), main_px=px[i_main], ok=ok,
                              touched_px={meta["objects"][i]["name"]: px[i] for i in idx_touch},
                              edge_px={meta["objects"][i]["name"]: cut[i] for i in idx_touch}))
            print(f"[2] ứng viên r {r:.2f} az {az:3d}° nhìn xuống {pitch}°: vật chính {px[i_main]} px, vật chạm "
                  f"{[px[i] for i in idx_touch]}, sát mép {[cut[i] for i in idx_touch]} -> {'hợp lệ' if ok else 'loại'}",
                  flush=True)
valid = [c for c in cands if c["ok"]]
if valid:
    best = max(c["main_px"] for c in valid)
    order = sorted(valid, key=lambda c: (RADII.index(c["radius"]), PITCH.index(c["pitch"]) > 0, AZ.index(c["az"]),
                                         PITCH.index(c["pitch"])))
    pick = next(c for c in order if c["main_px"] >= 0.8 * best)
else:
    pick = max(cands, key=lambda c: c["main_px"])
T = pose_of(pick["az"], pick["pitch"], pick["radius"])
rgb, depth, lab = render(T)
out = E.ditto_dir(args.env, args.task) / "live"
out.mkdir(parents=True, exist_ok=True)
Image.fromarray(rgb).save(out / "rgb.png")
np.save(out / "depth.npy", depth.astype(np.float32))
info = dict(env=args.env, task=args.task, camera="D435 ngoài (pinhole K của rig4, 640x480), cố định, chụp lúc robot ở HOME",
            K=K.tolist(), W=W, H=H, T_robot_cam=T.tolist(), az_deg=pick["az"], pitch_deg=pick["pitch"], radius_m=pick["radius"],
            fully_in_frame=bool(pick["ok"]),
            target=tgt.round(4).tolist(), main_px=pick["main_px"], touched_px=pick["touched_px"], candidates=cands,
            depth_valid_frac=float(np.isfinite(depth).mean()))
(out / "cam.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
print(f"[2] {args.env}/{args.task}: chọn r {pick['radius']:.2f} m, az {pick['az']}°, nhìn xuống {pick['pitch']}°, mắt {np.round(T[:3, 3], 2)}, "
      f"vật chính {pick['main_px']} px, trọn khung {pick['ok']} -> {out}", flush=True)
os._exit(0)
