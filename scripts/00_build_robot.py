"""Lắp UR5e + Robotiq 2F-85 thành một file USD riêng, khớp gắn gripper đặt đúng hướng.

  ~/env_isaacsim6/bin/python scripts/00_build_robot.py      # -> assets_usd/robot/ur5e_robotiq_2f85.usd

Lý do: variant `Gripper=Robotiq_2f_85` của `ur5e.usd` trong Isaac 6.0 có `robot_gripper_joint.localRot0` lệch 180°
so với pose vẽ sẵn, nên khi Play PhysX bẻ gripper 90° sang hông wrist_3 (xem scripts/10_view_robot.py).

Ở đây:
  * tay   = Isaac `Robots/UniversalRobots/ur5e/ur5e.usd`, Gripper=None (không dùng variant gripper)
  * kẹp   = Isaac `Robots/Robotiq/2F-85/Robotiq_2F_85_edit.usd`, Physics=Physx_Mimic (cùng file variant dùng),
            tham chiếu ở /ur5e/Gripper -> /ur5e/Gripper/Robotiq_2F_85/...
  * khớp  = FixedJoint mới wrist_3_link -> base_link gripper, gốc trùng mặt bích, trục tiếp cận gripper (+z) = trục ra
            mặt bích (wrist_3 +z), quay +90° quanh trục đó (như pose vẽ sẵn của Isaac)
  * gỡ ArticulationRoot / khớp nối world của gripper (gripper là nhánh của articulation UR5e)
File ra được flatten: không còn phụ thuộc variant/compose của Isaac lúc chạy (mesh nằm trong file; texture/MDL vẫn là
đường dẫn gốc). Khớp mimic giữ nguyên như asset; run_robot.py chỉ dẫn động finger_joint, 5 khớp kia bám theo qua mimic."""
import argparse
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(WS / "assets/robot/ur5e_robotiq_2f85.usd"))
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

ROOT = get_assets_root_path() + "/Isaac/Robots"
UR5E = f"{ROOT}/UniversalRobots/ur5e/ur5e.usd"
GRIP = f"{ROOT}/Robotiq/2F-85/Robotiq_2F_85_edit.usd"
Q_MOUNT = Gf.Quatf(float(np.sqrt(0.5)), 0.0, 0.0, float(np.sqrt(0.5)))   # wrist_3 -> gripper: +90° quanh z

ctx = omni.usd.get_context()
ctx.new_stage()
st = ctx.get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)
robot = st.DefinePrim("/ur5e", "Xform")
st.SetDefaultPrim(robot)
robot.GetReferences().AddReference(UR5E)
robot.GetVariantSets().GetVariantSet("Gripper").SetVariantSelection("None")
for _ in range(10):
    app.update()
# Gripper=None chỉ còn "over" rỗng (trạng thái khớp = 0) dưới /ur5e/Gripper: vô hại, gripper thật tham chiếu ở dưới
assert not st.GetPrimAtPath("/ur5e/Gripper/Robotiq_2F_85").IsDefined(), "variant Gripper=None vẫn còn gripper"

# đặt gripper đúng pose vẽ sẵn: T_world_gripper = T_world_wrist3 @ Rz(90)
xc = UsdGeom.XformCache()
T_w3 = xc.GetLocalToWorldTransform(st.GetPrimAtPath("/ur5e/wrist_3_link"))
T_mount = Gf.Matrix4d().SetRotate(Gf.Quatd(Q_MOUNT))
T_g = T_mount * T_w3                                     # Gf: hàng-vector, nhân ngược
# file Robotiq có defaultPrim /Robotiq_2F_85 chứa articulation /Robotiq_2F_85/Robotiq_2F_85 -> tham chiếu ở /ur5e/Gripper
# (giống variant gốc) để đường dẫn vẫn là /ur5e/Gripper/Robotiq_2F_85/base_link
g = st.GetPrimAtPath("/ur5e/Gripper")
g.GetReferences().AddReference(GRIP)
vs = g.GetVariantSets()
vs.GetVariantSet("Physics").SetVariantSelection("Physx_Mimic")   # giống variant Gripper của ur5e.usd
for _ in range(10):
    app.update()
base = "/ur5e/Gripper/Robotiq_2F_85/base_link"
# đặt xform của /ur5e/Gripper sao cho base_link (world) = T_g; Gf: world = local * parent
xc = UsdGeom.XformCache()
gx = UsdGeom.Xformable(g)
M = xc.GetLocalToWorldTransform(st.GetPrimAtPath(base)) * xc.GetLocalToWorldTransform(g).GetInverse()   # base trong khung Gripper
gx.ClearXformOpOrder()
gx.AddTransformOp().Set(M.GetInverse() * T_g)

# gripper là nhánh của articulation tay: bỏ root articulation và khớp nối world của nó
removed = []
for pr in Usd.PrimRange(g):
    if pr.HasAPI(UsdPhysics.ArticulationRootAPI):
        pr.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        pr.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        removed.append(f"ArticulationRoot {pr.GetPath()}")
    if pr.IsA(UsdPhysics.Joint):
        j = UsdPhysics.Joint(pr)
        if not j.GetBody0Rel().GetTargets() or not j.GetBody1Rel().GetTargets():
            pr.SetActive(False)
            removed.append(f"world joint {pr.GetPath()}")
assert st.GetPrimAtPath(base).HasAPI(UsdPhysics.RigidBodyAPI), base
Tb = UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath(base))
print("BASE_ERR_MM", float((Tb.ExtractTranslation() - T_g.ExtractTranslation()).GetLength() * 1000), "ROT_OK", Gf.IsClose(Tb.ExtractRotationMatrix(), T_g.ExtractRotationMatrix(), 1e-5), flush=True)

joints = st.GetPrimAtPath("/ur5e/joints")
# ghi đè robot_gripper_joint của asset (localRot0 lệch 180°) bằng giá trị đúng
mount = UsdPhysics.FixedJoint.Define(st, "/ur5e/joints/robot_gripper_joint")
mount.CreateBody0Rel().SetTargets([Sdf.Path("/ur5e/wrist_3_link")])
mount.CreateBody1Rel().SetTargets([Sdf.Path(base)])
mount.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0)); mount.CreateLocalRot0Attr().Set(Q_MOUNT)
mount.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0)); mount.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
mount.CreateExcludeFromArticulationAttr().Set(False)
mount.CreateJointEnabledAttr().Set(True)          # variant Gripper=None tắt khớp này (jointEnabled = false)
print("MOUNT", mount.GetLocalRot0Attr().Get(), mount.GetBody0Rel().GetTargets(), mount.GetBody1Rel().GetTargets(), flush=True)
robot.SetCustomDataByKey("arena_ws_sim", {"built_by": "scripts/00_build_robot.py", "ur5e": UR5E, "gripper": GRIP,
                                          "mount": "wrist_3_link -> Robotiq base_link, Rz(+90deg), no offset"})

out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
flat = st.Flatten()
flat.Export(str(out))
print("REMOVED", removed, flush=True)
print(f"ROBOT_USD {out} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)
app.close()
