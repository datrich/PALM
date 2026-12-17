"""UR5e + Robotiq 2F-85 tự lắp — đường dẫn USD, hằng số động học và cấu hình gripper liên động (mimic).

Phần robot TỰ CHỨA, không import gì từ repo khác (bản chép từ ~/dd_palm_ws: src/ddpalm/robot.py, src/ddpalm/ur5e.py ->
dittopalm/ur5e.py, scripts/00_build_robot.py), để tái hiện được mà không cần dd_palm_ws. Dựng USD (assets/robot/ur5e_robotiq_2f85.usd):
$ISAAC_PYTHON scripts/00_build_robot.py.

Asset tự lắp gắn đế gripper trùng mặt bích, trục tiếp cận = trục ra mặt bích, nên khác asset Isaac (gripper bị bẻ 90°) ở hai
hằng số, ghi đè trong tiến trình bằng `apply(U)`:
  TFIX  frame DH 6 -> đế gripper: Rz(+90°) (đo trong sim, sai 0,00 mm ở 4 tư thế)
  HOME  tư thế khớp đưa TCP về kẹp hướng xuống, trước robot 35 cm, cao 53 cm (giải IK cho TFIX)
  config_penalty  thêm phạt liên tục khi khớp cổ tay / mặt bích xuống dưới mặt bàn + 6 cm: gripper thẳng trục nên cổ tay nằm
        ngay sau gripper; với kẹp ngang sát bàn, choose_branch phải chọn nhánh "cổ tay lên"

Gripper 2F-85: như gripper thật, một động cơ kéo cả hai ngón -> hai ngón luôn cùng góc. USD giữ PhysxMimicJointAPI trên 5 khớp
ngón (bám finger_joint, gearing ±1). Chỉ finger_joint có PD; 5 khớp kia actuator độ cứng 0. Thông số giống runner dd_palm_ws:
effort 10 N·m (như cfg UR10e + 2F-85 của Isaac Lab), armature 0,005 kg·m² mọi khớp ngón (armature nhỏ hơn làm mimic nổ khi
gripper bị ép vào bàn).
"""
import os
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
USD = Path(os.environ.get("ROBOT_USD", WS / "assets/robot/ur5e_robotiq_2f85.usd"))
TFIX = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
HOME = np.array([0.0, -1.7853, 1.2906, -1.0761, -np.pi / 2, np.pi])
WRIST_CLEAR = 0.06   # m trên mặt bàn: bán kính link cổ tay UR5e ~4,5 cm + 1,5 cm

GRIP_DRIVE = "finger_joint"
GRIP_EFFORT = 10.0        # N·m, giới hạn mô-men finger_joint
GRIP_STIFFNESS = 1000.0   # PD finger_joint (damping = stiffness / 100)
GRIP_ARMATURE = 0.005     # kg·m² (như dd_palm_ws; nhỏ hơn thì mimic nổ khi gripper bị ép vào bàn)
GRIP_Q_LIMIT = 1.0        # rad: khớp ngón ngoài [-1, 1] = mô phỏng gripper đã nổ


def apply(U):
    """Ghi đè hằng số của module dittopalm.ur5e (đã import) cho asset tự lắp. Trả về U."""
    if not USD.exists():
        raise SystemExit(f"thiếu {USD}: chạy $ISAAC_PYTHON {WS}/scripts/00_build_robot.py trước")
    U.TFIX = TFIX.copy()
    U.HOME = HOME.copy()
    if not getattr(U, "_robot_penalty", False):
        base = U.config_penalty

        def config_penalty(q, table_z=0.0):
            P = U.joint_points(q)          # gốc frame DH 1..6; [2:6] = các khớp cổ tay + mặt bích
            return base(q, table_z) + 10.0 * float(np.clip(table_z + WRIST_CLEAR - P[2:6, 2], 0.0, None).sum())

        U.config_penalty = config_penalty
        U._robot_penalty = True
    return U


def gripper_joints():
    """(khớp dẫn động, [5 khớp mimic]) theo thứ tự dittopalm.ur5e.GRIPPER_JOINTS."""
    from dittopalm import ur5e as U
    assert U.GRIPPER_JOINTS[0] == GRIP_DRIVE
    return GRIP_DRIVE, list(U.GRIPPER_JOINTS[1:])


def gripper_actuators(effort=GRIP_EFFORT, stiffness=GRIP_STIFFNESS, armature=GRIP_ARMATURE):
    """Actuator Isaac Lab cho 2F-85: PD chỉ trên finger_joint; 5 khớp mimic có actuator độ cứng 0 (để Isaac Lab không cảnh
    báo thiếu actuator, và không có PD nào kéo riêng từng ngón). Đặt đích cho các khớp mimic không có tác dụng."""
    from isaaclab.actuators import ImplicitActuatorCfg
    drive, passive = gripper_joints()
    return {"gripper": ImplicitActuatorCfg(joint_names_expr=[drive], effort_limit_sim=effort, velocity_limit_sim=3.0,
                                           stiffness=stiffness, damping=stiffness / 100, armature=armature),
            "gripper_mimic": ImplicitActuatorCfg(joint_names_expr=passive, effort_limit_sim=1.0, velocity_limit_sim=3.0,
                                                 stiffness=0.0, damping=0.0, armature=armature)}


def prepare_gripper(stage, robot_path="/World/ur5e", pad_material=None):
    """Sửa prim gripper sau khi spawn (trước sim.reset): gỡ ArticulationRoot lồng của gripper (gripper là nhánh của
    articulation UR5e), KIỂM mỗi khớp ngón (trừ finger_joint) còn PhysxMimicJointAPI (thiếu -> AssertionError), gắn vật liệu
    ma sát cho pad (inner_finger) nếu có. KHÔNG gỡ mimic. Trả về danh sách khớp mimic đã kiểm."""
    from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade
    drive, passive = gripper_joints()
    seen = []
    for pr in Usd.PrimRange(stage.GetPrimAtPath(robot_path)):
        if "/Gripper" not in str(pr.GetPath()):
            continue
        if pr.HasAPI(UsdPhysics.ArticulationRootAPI):
            pr.RemoveAPI(UsdPhysics.ArticulationRootAPI); pr.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        if pr.IsA(UsdPhysics.RevoluteJoint) and pr.GetName() != drive:
            assert any(a.startswith("PhysxMimicJointAPI") for a in pr.GetAppliedSchemas()), f"khớp {pr.GetPath()} thiếu mimic"
            seen.append(pr.GetName())
        if pad_material is not None and pr.HasAPI(UsdPhysics.RigidBodyAPI) and ("inner_finger" in pr.GetName()):
            UsdShade.MaterialBindingAPI.Apply(pr).Bind(pad_material, UsdShade.Tokens.strongerThanDescendants, "physics")
    assert sorted(seen) == sorted(passive), f"khớp mimic tìm thấy {seen} != {passive}"
    return seen


def gripper_ok(q_grip):
    """False nếu góc khớp ngón NaN hoặc ra ngoài [-GRIP_Q_LIMIT, GRIP_Q_LIMIT] (mimic nổ)."""
    q = np.asarray(q_grip, float)
    return bool(np.isfinite(q).all() and np.abs(q).max() <= GRIP_Q_LIMIT)
