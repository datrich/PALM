"""DD bước 2: save_eef_gripper GỐC của DemoDiffusion (src/ddpalm/dd_orig.py nạp nguyên văn từ collect/hamer/preprocess.py)
trên righthand_3d_keypoints.npy của bước 1:
  EMA alpha 0,1 từng toạ độ; z = (cổ tay -> ngón cái) + (cổ tay -> trung bình 4 đầu ngón); x = -(CA x BA); y = z x x;
  vị trí = cổ tay - 0,062 m theo z; gripper = 1 - clip(|ngón cái - 4 ngón| / 0,085, 0, 1)
  -> eef_pose.npy (T, 7: xyz + quaternion xyzw), retarget_gripper_action.npy (T,).
Chỉnh sửa duy nhất (người dùng chốt): tay trái đổi dấu trục x (x = +(CA x BA)), vị trí giữ nguyên.
Lịch gripper nhị phân như deploy/demodiffusion.py (> 0,2 -> khép) do runner tính; ở đây chỉ in để xem.

  $HAMER_PYTHON scripts/2_dd_retarget.py --env arena --tasks arena_04_lift_object ...   (CPU; cần numpy, scipy, sklearn)
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from ddpalm import dd_orig  # noqa: E402
from ddpalm import envs as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--env", required=True, choices=list(E.ENVS))
ap.add_argument("--tasks", nargs="+", required=True)
ap.add_argument("--gripper_threshold", type=float, default=0.2, help="như argparse của deploy/demodiffusion.py (chỉ để in)")
args = ap.parse_args()

for task in args.tasks:
    wdir = E.work_dir(args.env, task)
    tdir = E.dd_dir(args.env, task)
    meta = json.loads((wdir / "meta.json").read_text())
    ns = dd_orig.load(wdir / "dd" / "calib", left_hand=meta["hand"] == "left")
    with contextlib.redirect_stdout(io.StringIO()):            # bản gốc in độ mở từng khung
        ns["save_eef_gripper"](str(tdir))
    eef = np.load(tdir / "processed_3d" / "eef_pose.npy")
    g = np.load(tdir / "processed_3d" / "retarget_gripper_action.npy")
    gb = (g > args.gripper_threshold).astype(int)
    sw = np.flatnonzero(np.diff(gb)) + 1
    gt = np.load(E.data_dir(args.env, task) / "traj_0/processed_3d/gt_righthand_3d_keypoints.npy")   # GT: chỉ để báo
    m = min(len(gt), len(eef))
    R = Rot.from_quat(eef[:m, 3:]).as_matrix()
    wrist = eef[:m, :3] + R[:, :, 2] * 0.062                        # cổ tay (bỏ lệch 6,2 cm) so với cổ tay GT
    err = np.linalg.norm(wrist - gt[:m, 0], axis=1)
    ev = {e[0]: e[2] for e in meta.get("demo_events", []) if len(e) >= 3}
    rep = dict(n=len(eef), close_frac=float(gb.mean()), switches=sw.tolist(), wrist_err_mean_mm=float(err.mean() * 1000),
               wrist_err_p95_mm=float(np.percentile(err, 95) * 1000), gripper_min=float(g.min()), gripper_max=float(g.max()))
    meta.setdefault("checks_model", {})["dd_retarget"] = rep
    (wdir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[2] {task}: {len(eef)} bước 15 Hz | gripper {g.min():.2f}..{g.max():.2f}, khép (> {args.gripper_threshold}) "
          f"{gb.mean():.0%} bước, đổi trạng thái ở bước {sw.tolist()}"
          + (f" (demo: cầm {ev.get('grasp')}, thả {ev.get('release')})" if ev else "")
          + f" | cổ tay lệch GT {rep['wrist_err_mean_mm']:.0f} mm (p95 {rep['wrist_err_p95_mm']:.0f})", flush=True)
