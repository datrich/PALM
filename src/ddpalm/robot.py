"""UR5e + Robotiq 2F-85 tự lắp (~/dd_palm_ws/scripts/00_build_robot.py) — đường dẫn USD và động học tương ứng.

Động học UR5e ở ddpalm.ur5e (chuyển từ hot3d_sim.ur5e của ~/hot3d_ws_sim ngày 02/12/2026). Asset tự lắp gắn đế gripper trùng mặt bích,
trục tiếp cận = trục ra mặt bích, nên khác asset Isaac (gripper bị bẻ 90°) ở hai hằng số, ghi đè trong tiến trình
bằng `apply(U)`:
  TFIX  frame DH 6 -> đế gripper: Rz(+90°) (đo trong sim, sai 0,00 mm ở 4 tư thế)
  HOME  cùng pose TCP với HOME cũ (kẹp hướng xuống, trước robot 35 cm, cao 53 cm), giải IK cho TFIX mới
  config_penalty  thêm phạt liên tục khi khớp cổ tay / mặt bích xuống dưới mặt bàn + 6 cm: gripper giờ thẳng trục
        nên cổ tay nằm ngay sau gripper; với kẹp ngang sát bàn, choose_branch phải chọn nhánh "cổ tay lên"
"""
import os
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
USD = Path(os.environ.get("ROBOT_USD", WS / "assets/robot/ur5e_robotiq_2f85.usd"))
TFIX = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
HOME = np.array([0.0, -1.7853, 1.2906, -1.0761, -np.pi / 2, np.pi])
WRIST_CLEAR = 0.06   # m trên mặt bàn: bán kính link cổ tay UR5e ~4,5 cm + 1,5 cm


def apply(U):
    """Ghi đè hằng số của module ddpalm.ur5e (đã import) cho asset tự lắp. Trả về U."""
    if not USD.exists():
        raise SystemExit(f"thiếu {USD}: chạy ~/env_isaacsim6/bin/python ~/dd_palm_ws/scripts/00_build_robot.py trước")
    U.TFIX = TFIX.copy()
    U.HOME = HOME.copy()
    if not getattr(U, "_ddpalm_penalty", False):
        base = U.config_penalty

        def config_penalty(q, table_z=0.0):
            P = U.joint_points(q)          # gốc frame DH 1..6; [2:6] = các khớp cổ tay + mặt bích
            return base(q, table_z) + 10.0 * float(np.clip(table_z + WRIST_CLEAR - P[2:6, 2], 0.0, None).sum())

        U.config_penalty = config_penalty
        U._ddpalm_penalty = True
    return U
