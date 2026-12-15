"""Nạp NGUYÊN VĂN các hàm của DemoDiffusion gốc (~/demodiffusion, commit ad9cacc) để gọi từ repo này, không chép / sửa code.

Nguồn: demodiffusion/collect/hamer/preprocess.py. File gốc không import được (dòng `CALIBRATION_PATH = # PATH ...` và
`DEFAULT_DATA_ROOT = # PATH ...` để trống cho người dùng tự điền), nên ở đây đọc mã nguồn, điền hai hằng số đó, rồi chỉ
biên dịch các hàm cần:
  triangulate_with_ransac  (100 vòng RANSAC, ngưỡng chiếu lại 25 px; đọc keypoint theo thứ tự `y, x = kp`)
  exponential_moving_average, save_eef_gripper (alpha 0,1; z = cái + 4 ngón; x = -(CA x BA); vị trí = cổ tay - 6,2 cm
                                                theo z; gripper = 1 - |cái - 4 ngón| / 0,085)
  load_intrinsics, load_transforms (đọc cam<i>_intrinsics.npy / cam<i>_extrinsics.npy như bản gốc)
và rmat_to_quat từ collect/hamer/transformations.py. quat_to_rmat gốc gọi `R.from_quat(quat, degrees=...)`, scipy hiện tại
không nhận tham số đó (TypeError) -> dùng `R.from_quat(quat).as_matrix()` (cùng phép tính; `degrees` không có nghĩa với
quaternion).

Chỉnh sửa DUY NHẤT (người dùng chốt 13/12/2026): tay trái thì giữ nguyên vị trí keypoint, chỉ đổi dấu trục x:
  `x_axis = -np.cross(vec_CA, vec_BA)` -> `x_axis = -_XSIGN * np.cross(vec_CA, vec_BA)`, _XSIGN = +1 tay phải, -1 tay trái
(với tay trái tích có hướng đổi chiều; đổi dấu x giữ mu tay ở cùng một phía của gripper như tay phải). Thay thế được kiểm
đúng 1 chỗ; không khớp thì báo lỗi (code gốc đổi).
"""
import ast
import importlib.util
import os
from pathlib import Path

import numpy as np

DD = Path(os.environ.get("DEMODIFFUSION_DIR", Path.home() / "demodiffusion"))
SRC = DD / "demodiffusion/collect/hamer/preprocess.py"
FUNCS = ("load_intrinsics", "load_transforms", "triangulate_with_ransac", "exponential_moving_average", "save_eef_gripper")
X_ORIG = "x_axis = -np.cross(vec_CA, vec_BA)"


def load(calib_dir: str, left_hand: bool = False) -> dict:
    """-> namespace có các hàm gốc; CALIBRATION_PATH = calib_dir."""
    s = SRC.read_text()
    for a in ("CALIBRATION_PATH = # PATH TO CAMERA CALIBRATION", "DEFAULT_DATA_ROOT = # PATH TO HUMAN DATA"):
        assert s.count(a) == 1, f"code gốc DemoDiffusion đã đổi: không thấy '{a}'"
        s = s.replace(a, a.split("=")[0] + "= None")
    assert s.count(X_ORIG) == 1, f"code gốc DemoDiffusion đã đổi: không thấy '{X_ORIG}'"
    s = s.replace(X_ORIG, "x_axis = -_XSIGN * np.cross(vec_CA, vec_BA)")
    tree = ast.parse(s)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS]
    keep += [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("MAX_GRIPPER_WIDTH", "CAMERA_IDS")
                                                                         for t in n.targets)]
    assert {n.name for n in keep if isinstance(n, ast.FunctionDef)} == set(FUNCS)
    spec = importlib.util.spec_from_file_location("dd_transformations", SRC.parent / "transformations.py")
    tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
    from sklearn.utils import check_random_state
    from scipy.spatial.transform import Rotation
    ns = dict(np=np, os=os, check_random_state=check_random_state, quat_to_rmat=lambda q: Rotation.from_quat(q).as_matrix(), rmat_to_quat=tr.rmat_to_quat,
              CALIBRATION_PATH=str(calib_dir), _XSIGN=-1.0 if left_hand else 1.0)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SRC), "exec"), ns)
    return ns


def write_calib(calib_dir, cams_json: dict):
    """cams.json (rig4) -> cam<i>_intrinsics.npy (3x3) / cam<i>_extrinsics.npy (3x4, camera -> thế giới = frame đế robot),
    i = 1..4, đúng định dạng collect/camera_calibration của DemoDiffusion (load_transforms / triangulate_with_ransac
    nghịch đảo ma trận này để có thế giới -> camera)."""
    os.makedirs(calib_dir, exist_ok=True)
    K = np.array(cams_json["K"], float)
    for i, c in enumerate(cams_json["cams"]):
        np.save(os.path.join(calib_dir, f"cam{i + 1}_intrinsics.npy"), K)
        np.save(os.path.join(calib_dir, f"cam{i + 1}_extrinsics.npy"), np.array(c["T_world_cam"], float)[:3, :4])
