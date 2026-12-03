"""Chạy 1 task trên UR5e + Robotiq 2F-85 trong Isaac Lab có vật lý: DemoDiffusion (dd) hoặc DemoDiffusion + PALM ở đuôi
(dd_palm). Dùng chung cho ba môi trường dữ liệu: arena (~/arena_ws_sim, task bàn của sheet), hocap (~/hocap_ws_sim) và
hot3d (~/hot3d_ws_sim, task HOT3D đã lọc).

Gộp từ ~/arena_ws_sim/scripts/04_dd_sim.py và ~/hocap_ws_sim/scripts/06_demodiffusion_sim.py (bản 02/12); chỉ còn PHA
ROBOT. Pha demo (video tay người, ảnh / depth 3 D435) là dữ liệu, render ở workspace sim.
  * Cảnh: arena = USD nền thật (bàn) + vật Arena/RoboLab; hocap / hot3d = bàn hộp theo meta.tables_robot + vật tô màu
    (màu = meta.objects[].display_color nếu có, không thì bảng màu theo thứ tự, như lúc quay demo).
    Asset cảnh phải đủ (kiểm mọi đường dẫn @...@ lúc khởi động, thiếu là DỪNG): ảnh gửi Pi-0 phải giống video demo.
  * Camera ngoài: đặt ĐÚNG theo hiệu chuẩn lúc quay demo (<data>/traj_0/cams/calib.json) -> cùng góc nhìn với demo.
  * Mỗi 8 bước gửi Pi-0: ảnh cam ngoài (--pi0_cam) + ảnh D435 cổ tay 224x224, 7 khớp Franka bóng, gripper, prompt,
    10 hành động retarget (work/<env>/<task>/traj_0/processed_3d/tcp_pose.npy, gripper_touch.npy), time.
  * --palm: PALM (palm_grasp.json của scripts/3_palm_grasp.py) sửa pose TCP DemoDiffusion ra lệnh quanh mỗi lần cầm
    (src/ddpalm/control.py: PalmTail / PalmChain). PALM không có tư thế -> tính HỎNG (fail = palm_no_pose), robot vẫn
    chạy DD dự phòng để có video.
  * Khâu thả ReleaseGuard (cả dd và dd_palm): cánh tay khoá cứng tới khi càng mở hết rồi mới rút.
  * Chấm: arena = điều kiện success của chính env (meta.success); hocap / hot3d = giống demo (nhấc >= 50%, lệch cuối < 5 cm).

  source ~/dd_palm_ws/env.sh
  python scripts/run_robot.py --env arena --task arena_01_pick_and_place_maple_table [--palm] [--seed 1 --run 1] [--gui]
Ra: results/<env>/<task>/<dd|dd_palm>/run<k>/{video.mp4, metrics.json, rollout.npz}"""
import argparse
import json
import os
import subprocess
import sys
import time

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--env", required=True, choices=["arena", "hocap", "hot3d"])
ap.add_argument("--task", required=True)
ap.add_argument("--palm", action="store_true", help="gắn PALM vào đuôi DemoDiffusion (cách A, README palm_reproduce 5.4)")
ap.add_argument("--run", type=int, default=1, help="số thứ tự lần chạy -> thư mục run<k>")
ap.add_argument("--seed", type=int, default=None, help="mặc định = --run")
ap.add_argument("--time_denoise", type=float, default=0.2)
ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--prompt", default="")
ap.add_argument("--pi0_cam", type=int, default=1, choices=[1, 2, 3], help="camera ngoài gửi cho Pi-0")
ap.add_argument("--d435", default=os.environ.get("D435_USD", os.path.expanduser("~/d435_import/d435_1/completed435ros.usd")))
ap.add_argument("--width", type=int, default=640); ap.add_argument("--height", type=int, default=360)
ap.add_argument("--no_video", action="store_true")
ap.add_argument("--gui", action="store_true")
ap.add_argument("--grip_stiffness", type=float, default=1000.0,
                help="N·m/rad. Bản HOT3D 100: khi ngón chạm vật cách đích ~0.03 rad -> chỉ ~3 N·m, vật xoay/trượt trong tay")
ap.add_argument("--grip_effort", type=float, default=5.0,
                help="giới hạn mô-men mỗi khớp ngón 2F-85 (N·m); 20 ép má kẹp lún 5-15 mm vào vật nhẹ; 5 + vhacd_fine: lún <= 3,5 mm")
ap.add_argument("--obj_depen", type=float, default=0.5, help="max_depenetration_velocity của vật (m/s)")
ap.add_argument("--obj_collision", choices=["vhacd_fine", "sdf", "convexDecomposition", "convexHull"], default="vhacd_fine",
                help="vhacd_fine = V-HACD 64 khối, voxel 2M, shrinkWrap (bám sát mesh)")
ap.add_argument("--sdf_res", type=int, default=256)
ap.add_argument("--out", default="")
AppLauncher.add_app_launcher_args(ap)
if "--gui" in sys.argv and not any(a in sys.argv for a in ("--viz", "--visualizer")):
    sys.argv += ["--viz", "kit"]
args = ap.parse_args()
args.enable_cameras = True
if not args.gui:
    args.headless = True
app = AppLauncher(args).app


def _die(*exc):            # Isaac không tự thoát khi có exception -> tiến trình treo giữ GPU tới hết timeout
    import traceback
    traceback.print_exception(*exc); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)


def stop(msg):
    print(msg, flush=True); os._exit(1)


sys.excepthook = _die


import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402

from ddpalm import droid_franka as F  # noqa: E402
from ddpalm import ur5e as U  # noqa: E402
from ddpalm import envs as E  # noqa: E402
from ddpalm import robot as ROBOT  # noqa: E402
from ddpalm.control import PalmChain, ReleaseGuard, grip_spans  # noqa: E402

ROBOT.apply(U)   # asset UR5e + 2F-85 tự lắp (scripts/00_build_robot.py): TFIX, HOME tương ứng
DD = os.environ.get("DEMODIFFUSION_DIR", os.path.expanduser("~/demodiffusion"))
sys.path.insert(0, os.path.join(DD, "demodiffusion/deploy/openpi/packages/openpi-client/src"))

CTRL_HZ = 15
PHYS_DT = 1 / 120
SUB = int(round(1 / (CTRL_HZ * PHYS_DT)))
OPEN_LOOP = 8
HORIZON = 10
FULL_DIM = 32
CAM_RGB = "Geometry/base_link/camera_bottom_screw_frame/camera_link/camera_color_frame/camera_color_optical_frame/Camera_rgb"

ddir = E.data_dir(args.env, args.task)                 # dữ liệu môi trường (chỉ đọc)
wdir = E.work_dir(args.env, args.task)                 # đầu vào mô hình
pdir = wdir / "traj_0/processed_3d"
meta = json.loads((wdir / "meta.json").read_text())
if not (pdir / "tcp_pose.npy").exists():
    stop(f"thiếu {pdir}/tcp_pose.npy: chạy scripts/1_hamer_keypoints.py rồi 2_retarget.py")
tcp = np.load(pdir / "tcp_pose.npy")
grip_demo = np.load(pdir / "gripper_touch.npy")
N = len(tcp)
prompt = args.prompt or meta["prompt"]
mode = "dd_palm" if args.palm else "dd"
seed = args.run if args.seed is None else args.seed
out = args.out or str(E.results_dir(args.env, args.task) / mode / f"run{args.run}")
palm_g = None
if args.palm:
    pj = pdir / "palm_grasp.json"
    if not pj.exists():
        stop(f"thiếu {pj}: chạy scripts/3_palm_grasp.py")
    palm_g = json.loads(pj.read_text())
os.makedirs(out, exist_ok=True)
fdir = os.path.join(out, "frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
np.random.seed(seed)
print(f"[run] {args.env}/{args.task} | {mode} run{args.run} seed {seed} | {N} bước @ {CTRL_HZ} Hz | prompt: '{prompt}'", flush=True)


def check_asset_paths(usds):
    """Mọi file (layer USD, MDL, texture) mà USD cảnh tham chiếu phải tồn tại và không nằm trong /tmp; nếu không DỪNG
    (lỗi 02/12: cache /tmp/Assets bị dọn -> renderer âm thầm bỏ vật liệu, ảnh gửi Pi-0 khác hẳn video demo).
    Dùng UsdUtils.ComputeAllDependencies (đọc được cả usda lẫn usdc nhị phân)."""
    from pxr import UsdUtils
    bad = set()
    for u in usds:
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(u)
        for p in unresolved:
            bad.add(f"{u}: thiếu {p}")
        for p in [l.realPath for l in layers] + list(assets):
            if str(p).startswith("/tmp/"):
                bad.add(f"{u}: trỏ vào /tmp: {p} (chạy ~/arena_ws_sim/scripts/01b_fix_asset_paths.py)")
    if bad:
        stop("[run] DỪNG: asset của cảnh bị thiếu, ảnh render sẽ sai màu/vật liệu so với demo:\n  " + "\n  ".join(sorted(bad)[:20]))


IS_ARENA = "background_usd" in meta
check_asset_paths(([meta["background_usd"]] if IS_ARENA else []) + [o["usd"] for o in meta["objects"]])

# ------------------------------------------------------------------ cảnh (world = frame đế robot, mặt bàn z = 0)
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYS_DT, device="cuda:0"))
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
floor_z = float(meta["floor_z_robot"])
sim_utils.GroundPlaneCfg().func("/World/floor", sim_utils.GroundPlaneCfg(), translation=(0, 0, floor_z))
sim_utils.DomeLightCfg(intensity=700.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=700.0))
sim_utils.DistantLightCfg(intensity=1500.0, angle=1.0).func("/World/sun", sim_utils.DistantLightCfg(intensity=1500.0, angle=1.0),
                                                            orientation=tuple(Rot.from_euler("xy", [0.4, 0.5]).as_quat()))


def gf(M):
    return Gf.Matrix4d(*np.asarray(M, float).T.reshape(-1).tolist())


SCENE = None
if IS_ARENA:   # nền thật (bàn ...): giữ frame world của nguồn dưới /World/background, đặt vào frame đế robot
    bgp = stage.DefinePrim("/World/background", "Xform")
    bgp.GetReferences().AddReference(meta["background_usd"])
    UsdGeom.Xformable(bgp).AddTransformOp().Set(gf(np.linalg.inv(np.array(meta["T_world_robot"]))))
    SCENE = json.load(open(os.path.join(os.path.dirname(meta["background_usd"]), "scene.json")))
else:          # hocap / hot3d: bàn hộp theo meta (như lúc quay demo)
    for i, tb in enumerate(meta["tables_robot"]):
        cx, cy, cz = tb["center"]; sx, sy = tb["size_xy_world"]; q = tuple(Rot.from_euler("z", tb["yaw"]).as_quat())
        top = sim_utils.CuboidCfg(size=(sx, sy, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                                  physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.8),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.58, 0.42), roughness=0.7))
        top.func(f"/World/table{i}", top, translation=(cx, cy, cz - 0.02), orientation=q)
        h = cz - 0.04 - floor_z
        leg = sim_utils.CuboidCfg(size=(max(0.05, sx - 0.2), max(0.05, sy - 0.2), h),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.3, 0.25)))
        leg.func(f"/World/table{i}_base", leg, translation=(cx, cy, floor_z + h / 2), orientation=q)
ped = sim_utils.CuboidCfg(size=(0.2, 0.2, -floor_z), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.22)))
ped.func("/World/pedestal", ped, translation=(0, 0, floor_z / 2 - 0.001))

# ------------------------------------------------------------------ robot (sửa asset gripper: bỏ mimic, PD từng ngón)
grip_act = dict(effort_limit_sim=args.grip_effort, velocity_limit_sim=3.0, stiffness=args.grip_stiffness, damping=args.grip_stiffness / 100)
robot = Articulation(ArticulationCfg(
    prim_path="/World/ur5e",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ROBOT.USD),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False, solver_position_iteration_count=16,
                                                                   solver_velocity_iteration_count=1)),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={**dict(zip(U.JOINTS, U.HOME.tolist())), **{j: 0.0 for j in U.GRIPPER_JOINTS}}),
    actuators={"arm": ImplicitActuatorCfg(joint_names_expr=U.JOINTS, stiffness=4000.0, damping=200.0, effort_limit_sim=1000.0,
                                          velocity_limit_sim=3.14),
               "gripper": ImplicitActuatorCfg(joint_names_expr=U.GRIPPER_JOINTS, **grip_act)}))
fric = UsdShade.Material.Define(stage, "/World/Looks/pad_friction")
pm = UsdPhysics.MaterialAPI.Apply(fric.GetPrim()); pm.CreateStaticFrictionAttr(1.5); pm.CreateDynamicFrictionAttr(1.2)
for pr in Usd.PrimRange(stage.GetPrimAtPath("/World/ur5e")):
    if "/Gripper" not in str(pr.GetPath()):
        continue
    if pr.HasAPI(UsdPhysics.ArticulationRootAPI):
        pr.RemoveAPI(UsdPhysics.ArticulationRootAPI); pr.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    if pr.IsA(UsdPhysics.RevoluteJoint):
        for a in list(pr.GetAppliedSchemas()):
            if a.startswith("PhysxMimicJointAPI"):
                pr.RemoveAppliedSchema(a)
        UsdPhysics.DriveAPI.Apply(pr, "angular")
    if pr.HasAPI(UsdPhysics.RigidBodyAPI) and ("inner_finger" in pr.GetName()):
        UsdShade.MaterialBindingAPI.Apply(pr).Bind(fric, UsdShade.Tokens.strongerThanDescendants, "physics")

# ------------------------------------------------------------------ vật (động, có vật lý)
_ovr = E.WS / "configs" / f"{args.env}_collision_overrides.json"   # kiểu collision riêng từng vật (mã uid)
COLL_OVR = {k: v for k, v in json.loads(_ovr.read_text()).items() if not k.startswith("_")} if _ovr.exists() else {}
PALETTE = [(0.9, 0.3, 0.3), (0.3, 0.7, 0.95), (0.4, 0.85, 0.45), (0.95, 0.8, 0.2)]   # màu vật HO-Cap (như lúc quay demo)


def set_collision(mp, coll):
    if coll == "keep":
        pass
    elif coll in ("convexHull", "convexDecomposition"):
        UsdPhysics.MeshCollisionAPI.Apply(mp).CreateApproximationAttr().Set(coll)
    elif coll == "vhacd_fine":   # V-HACD mặc định phình/lõm so với mesh -> ngón 2F-85 lọt vào vật. Tách mịn + shrinkWrap.
        UsdPhysics.MeshCollisionAPI.Apply(mp).CreateApproximationAttr().Set("convexDecomposition")
        cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mp)
        cd.CreateMaxConvexHullsAttr().Set(64); cd.CreateHullVertexLimitAttr().Set(64)
        cd.CreateVoxelResolutionAttr().Set(2000000); cd.CreateErrorPercentageAttr().Set(2.0)
        cd.CreateShrinkWrapAttr().Set(True); cd.CreateMinThicknessAttr().Set(0.001)
    elif coll == "sdf":
        UsdPhysics.MeshCollisionAPI.Apply(mp).CreateApproximationAttr().Set("sdf")
        PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(mp).CreateSdfResolutionAttr().Set(args.sdf_res)
    pc = PhysxSchema.PhysxCollisionAPI.Apply(mp)
    pc.CreateContactOffsetAttr().Set(0.004); pc.CreateRestOffsetAttr().Set(0.0)


def usd_kinematic(usd):
    """Vật cố định (fixed asset của Arena: khối lỗ, đế bánh răng) được xuất thành rigid body kinematic: đặt đúng pose,
    không thả rơi 3 mm, không ghi vận tốc."""
    st_ = Usd.Stage.Open(usd)
    return any(pr.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(pr).GetKinematicEnabledAttr().Get()
               for pr in st_.Traverse())


objs = []
for i, o in enumerate(meta["objects"]):
    M = np.array(o["T_robot_obj_start"])
    o["kinematic"] = usd_kinematic(o["usd"])
    if o["kinematic"]:
        print(f"[run] {o['name']}: vật cố định (kinematic)", flush=True)
    ro = RigidObject(RigidObjectCfg(
        prim_path=f"/World/obj{i}",
        spawn=sim_utils.UsdFileCfg(usd_path=o["usd"], rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16, max_depenetration_velocity=args.obj_depen)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple((M[:3, 3] + [0, 0, 0.0 if o["kinematic"] else 0.003]).tolist()),
                                                  rot=tuple(Rot.from_matrix(M[:3, :3]).as_quat().tolist()))))
    coll = COLL_OVR.get(o["uid"], args.obj_collision)
    if IS_ARENA:     # giữ collision của nguồn; mesh dùng convexDecomposition thì tách mịn
        for mp in Usd.PrimRange(stage.GetPrimAtPath(f"/World/obj{i}")):
            if not mp.HasAPI(UsdPhysics.CollisionAPI):
                continue
            is_cd = mp.HasAPI(UsdPhysics.MeshCollisionAPI) and \
                UsdPhysics.MeshCollisionAPI(mp).GetApproximationAttr().Get() == "convexDecomposition"
            set_collision(mp, coll if (is_cd or o["uid"] in COLL_OVR) else "keep")
    else:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/World/obj{i}/mesh"))
        if mesh:
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*o.get("display_color", PALETTE[i % len(PALETTE)]))])
            set_collision(mesh.GetPrim(), coll)
    if o["uid"] in COLL_OVR:
        print(f"[run] collision {o['name']} ({o['uid']}): {coll} (configs/{_ovr.name})", flush=True)
    objs.append((o, ro))

# ------------------------------------------------------------------ camera D435: 3 ngoài (đúng hiệu chuẩn lúc quay demo) + cổ tay


def add_d435(name):
    """Reference D435; trả về (transform op của rig, T_rig_cam USD). Override chỉ ở layer stage."""
    rig = stage.DefinePrim(f"/World/{name}", "Xform")
    rig.GetReferences().AddReference(args.d435)
    for pr in Usd.PrimRange(rig):
        if pr.GetName() == "ActionGraph":
            pr.SetActive(False)                      # graph ROS 2 (crash khi headless)
        elif pr.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(pr).CreateCollisionEnabledAttr(False)
    cam = UsdGeom.Camera(stage.GetPrimAtPath(f"/World/{name}/{CAM_RGB}"))
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05 if name == "cam_wrist" else 0.02, 20.0))
    op = UsdGeom.Xformable(rig).AddTransformOp()
    op.Set(gf(np.eye(4)))
    T = np.array(UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    return op, T


def place_d435(rig, eye, R_cv):
    op, T_rig_cam = rig
    T_cam = np.eye(4); T_cam[:3, :3] = R_cv @ np.diag([1.0, -1.0, -1.0]); T_cam[:3, 3] = eye
    op.Set(gf(T_cam @ np.linalg.inv(T_rig_cam)))


def look_R(eye, tgt, up=(0, 0, 1.0)):
    z = tgt - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x) + 1e-9
    return np.stack([x, np.cross(z, x), z], 1)          # R_world_cam (OpenCV)


rigs = {n: add_d435(n) for n in ("cam1", "cam2", "cam3", "cam_wrist")}
cams = {n: Camera(CameraCfg(prim_path=f"/World/{n}/{CAM_RGB}", update_period=0, height=args.height, width=args.width,
                            data_types=["rgb"], spawn=None)) for n in rigs}
CALIB = json.loads((ddir / "traj_0/cams/calib.json").read_text())
for n in ("cam1", "cam2", "cam3"):
    Tc = np.array(CALIB[n]["T_robot_cam"])
    place_d435(rigs[n], Tc[:3, 3], Tc[:3, :3])


def wrist_cam_pose(T_tcp):
    """D435 cổ tay (kiểu DROID): trên đế gripper, lệch 9 cm về -x TCP, nhìn dọc hướng tiếp cận về đầu ngón."""
    R = T_tcp[:3, :3]
    eye = T_tcp[:3, 3] + R @ np.array([-0.09, 0.0, -0.11])
    tg = T_tcp[:3, 3] + R @ np.array([0.0, 0.0, 0.04])
    return eye, look_R(eye, tg, up=-R[:, 0])


sim.reset()
dev = sim.device
jid = [robot.joint_names.index(n) for n in U.JOINTS]
gid = [robot.joint_names.index(n) for n in U.GRIPPER_JOINTS]
ib = robot.body_names.index("base_link_0")


def robot_q():
    return robot.data.joint_pos.torch[0, jid].cpu().numpy().astype(float)


def set_targets(q_arm, grip):
    tg = robot.data.joint_pos_target.torch.clone() if hasattr(robot.data, "joint_pos_target") else robot.data.joint_pos.torch.clone()
    tg[0, jid] = torch.tensor(q_arm, dtype=tg.dtype, device=dev)
    tg[0, gid] = torch.tensor(U.GRIPPER_SIGNS * U.GRIPPER_CLOSED * float(grip), dtype=tg.dtype, device=dev)
    robot.set_joint_position_target_index(target=tg)


def physics(n, render_last=True):
    for k in range(n):
        robot.write_data_to_sim()
        sim.step(render=render_last and k == n - 1)
        robot.update(PHYS_DT)
        for _, ro in objs: ro.update(PHYS_DT)


def rgb(cam):
    cam.update(dt=PHYS_DT * SUB)
    return cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)


def put_objects(poses):
    for (o, ro), M in zip(objs, poses):
        p = np.r_[M[:3, 3], Rot.from_matrix(M[:3, :3]).as_quat()]
        ro.write_root_pose_to_sim_index(root_pose=torch.tensor([p], dtype=torch.float32, device=dev))
        if not o.get("kinematic"):
            ro.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), dtype=torch.float32, device=dev))


def label(img, text):
    im = Image.fromarray(img); ImageDraw.Draw(im).text((8, 6), text, fill=(255, 255, 0)); return np.asarray(im)


def grid(views):
    return np.concatenate([np.concatenate(views[:2], 1), np.concatenate(views[2:], 1)], 0)


def encode(frames_dir, path):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(CTRL_HZ), "-i", os.path.join(frames_dir, "%05d.png"),
                    "-c:v", "libvpx-vp9", "-crf", "34", "-b:v", "0", "-row-mt", "1", "-cpu-used", "4", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", path], check=True)
    for f in os.listdir(frames_dir): os.remove(os.path.join(frames_dir, f))


def to7(T):
    return np.r_[T[:3, 3], Rot.from_matrix(T[:3, :3]).as_quat()]


q0 = torch.zeros((1, robot.num_joints), device=dev); q0[0, jid] = torch.tensor(U.HOME, dtype=torch.float32, device=dev)
robot.write_joint_position_to_sim_index(position=q0)
set_targets(U.HOME, 0.0)
physics(30)
P = robot.data.body_link_pose_w.torch[0, ib].cpu().numpy()
Tsim = np.eye(4); Tsim[:3, :3] = Rot.from_quat(P[3:]).as_matrix(); Tsim[:3, 3] = P[:3]
Tfk = U.fk_flange(robot_q())
err = np.linalg.norm(Tsim[:3, 3] - Tfk[:3, 3])
err_deg = np.degrees(np.linalg.norm(Rot.from_matrix(Tsim[:3, :3] @ Tfk[:3, :3].T).as_rotvec()))
print(f"[run] FK numpy vs sim (đế gripper): {err * 1000:.2f} mm, {err_deg:.2f}°", flush=True)
if not (err < 5e-3 and err_deg < 1.0):
    stop("[run] DỪNG: mô hình UR5e numpy không khớp asset")

start = [np.array(o["T_robot_obj_start"]) for o, _ in objs]
for (o, _), M in zip(objs, start):
    if not o["kinematic"]:
        M[2, 3] += 0.003                            # như init_state: thả từ 3 mm trên pose đầu (vật cố định thì không)
put_objects(start)
physics(int(1.0 / PHYS_DT), render_last=False)   # vật ổn định trên bàn


def obj_poses():
    return np.stack([ro.data.root_pose_w.torch[0].cpu().numpy() for _, ro in objs])


start_poses = obj_poses()

# ------------------------------------------------------------------ đưa robot tới pose đầu, nối Pi-0
q_init, info = U.choose_branch([F.pose_to_T(x) for x in tcp])
print(f"[run] nhánh IK UR5e: {info['n_branches']} nhánh, bám thử {info['mean_err'] * 100:.1f} cm", flush=True)
qa = U.HOME.copy()
n_move = int(2.0 * CTRL_HZ)
for k in range(1, n_move + 1):
    s = 0.5 - 0.5 * np.cos(np.pi * k / n_move)
    set_targets(qa + s * (q_init - qa), 0.0); physics(SUB, render_last=False)

from openpi_client import image_tools, websocket_client_policy  # noqa: E402
import socket  # noqa: E402

# client openpi chờ server VÔ HẠN -> server chết thì lần chạy treo tới timeout (02/12: mất 40 phút/lần). Chờ tối đa 120 s.
for _ in range(60):
    try:
        socket.create_connection((args.host, args.port), timeout=2).close(); break
    except OSError:
        time.sleep(2)
else:
    print(f"[run] DỪNG: không kết nối được server Pi-0 {args.host}:{args.port} sau 120 s", flush=True)
    os._exit(3)
client =websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
print(f"[run] đã kết nối Pi-0 {args.host}:{args.port}", flush=True)


def tcp_actual():
    return U.fk(robot_q())


def floor_lift(T, clear=0.005):
    """Giới hạn vùng làm việc: nâng TCP thẳng đứng để điểm thấp nhất của 2F-85 (2 pad ±1,2 cm, từ 3,5 cm sau tới 3 cm
    trước TCP, ngón mở 8,5 cm; thân ±4,5 cm, 3-13 cm sau TCP) cách mặt bàn >= clear."""
    R, p = T[:3, :3], T[:3, 3]
    w = 0.085 - 0.02
    pads = [[sx * 0.012, sy * (w / 2 + 0.01), sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.035, 0.03)]
    body = [[sx * 0.045, sy * 0.05, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.13, -0.03)]
    z = float((p + np.array(pads + body) @ R.T)[:, 2].min())
    if z < clear:
        T = T.copy(); T[2, 3] += clear - z
    return T


guard = ReleaseGuard()
palm = None
palm_fallback = False
if palm_g is not None:
    spans = grip_spans(grip_demo)
    if not palm_g.get("found") or len(palm_g.get("grasps", [])) != len(spans):
        palm_fallback = True
        print("[run] PALM không có tư thế kẹp (found=0): DD + PALM tính là HỎNG; robot chạy DemoDiffusion dự phòng để quay video",
              flush=True)
    else:
        palm = PalmChain(palm_g["grasps"], [a for a, _ in spans])
        for k, tl in enumerate(palm.tails):
            print(f"[run] PALM ở đuôi, lần cầm {k}: khép tại bước {tl.t_c}, rẽ sang tư thế PALM từ bước {tl.t_b}; "
                  f"TCP PALM {np.round(tl.Tg[:3, 3], 3)}, độ mở {palm_g['grasps'][k]['width_m'] * 100:.1f} cm", flush=True)

place_d435(rigs["cam_wrist"], *wrist_cam_pose(tcp_actual())); physics(1)
pi0_cam = f"cam{args.pi0_cam}"
qF = F.solve_ik(tcp_actual(), F.HOME, iters=300)
log = dict(tcp_target=[], tcp_actual=[], grip_cmd=[], obj=[], q=[], qF=[], infer_ms=[], chunks=[], q_grip=[], hold=[])
chunk, k_chunk = None, OPEN_LOOP
q_cmd = robot_q()
q_hold = None
grip_now = 0.0
T_last = tcp_actual()
t_wall = time.time()
for t in range(N):
    if k_chunk >= OPEN_LOOP:
        k_chunk = 0
        # trạng thái cho X: với PALM, đưa TCP thật về hệ của X (bỏ hiệu chỉnh của PALM ở bước trước)
        qF = F.solve_ik(tcp_actual() @ (np.linalg.inv(palm.Delta) if palm else np.eye(4)), qF, iters=30)
        img_ext, img_wrist = rgb(cams[pi0_cam]), rgb(cams["cam_wrist"])
        obs = {"observation/exterior_image_1_left": image_tools.convert_to_uint8(image_tools.resize_with_pad(img_ext, 224, 224)),
               "observation/wrist_image_left": image_tools.convert_to_uint8(image_tools.resize_with_pad(img_wrist, 224, 224)),
               "observation/joint_position": qF.astype(np.float64),
               "observation/gripper_position": np.array([np.clip(robot.data.joint_pos.torch[0, gid[0]].item() / U.GRIPPER_CLOSED, 0, 1)]),
               "prompt": prompt}
        acts = np.zeros((HORIZON, FULL_DIM)); qs = qF.copy()
        for i in range(HORIZON):
            j = min(t + 1 + i, N - 1)
            v = F.velocity_ik(qs, F.pose_to_T(tcp[j])); acts[i, :7] = v; qs = F.step(qs, v)
            acts[i, 7] = grip_demo[min(t + i, N - 1)]
        obs["retargeted_actions"] = acts; obs["time"] = float(args.time_denoise)
        t0 = time.time()
        chunk = np.asarray(client.infer(obs)["actions"])[:, :8]
        log["infer_ms"].append((time.time() - t0) * 1000); log["chunks"].append(chunk)
    a = chunk[k_chunk]; k_chunk += 1
    grip_cmd = 1.0 if a[7] > 0.5 else 0.0
    qF = F.step(qF, a[:7])
    T_tgt = F.fk(qF)
    if palm is not None:
        log.setdefault("tcp_x", []).append(to7(T_tgt)); log.setdefault("grip_x", []).append(grip_cmd)
        T_tgt, grip_cmd = palm(t, T_tgt, grip_cmd)
    qg_frac = robot.data.joint_pos.torch[0, gid].cpu().numpy() / U.GRIPPER_CLOSED
    T_tgt, grip_cmd = guard(t, T_tgt, grip_cmd, qg_frac, T_last)
    q_prev = q_cmd.copy()
    if guard.hold:
        # chờ càng mở: KHOÁ CỨNG lệnh khớp tại lệnh lúc bắt đầu nhả (không giải IK lại -> TCP không trôi, vật không bị quệt)
        if q_hold is None:
            q_hold = q_cmd.copy()
        q_cmd = q_hold.copy()
        T_tgt = T_last
    else:
        q_hold = None
        T_tgt = floor_lift(T_tgt)          # gripper không xuống dưới mặt bàn + 5 mm
        for _ in range(3):                 # cổ tay/mặt bích cách mặt bàn >= ROBOT.WRIST_CLEAR, nếu không nâng TCP
            q = robot_q()
            for _ in range(4):
                q, _ = U.ik_step(q, T_tgt, max_step=0.15)
            lack = ROBOT.WRIST_CLEAR - float(U.joint_points(q)[2:6, 2].min())
            if lack <= 0:
                break
            T_tgt = T_tgt.copy(); T_tgt[2, 3] += lack + 0.003
        dq = q - q_prev; m = np.abs(dq).max() / 0.2
        q_cmd = q_prev + (dq / m if m > 1 else dq)
    for s in range(SUB):
        # gripper đóng theo dốc 0,3 s, mở theo dốc 0,6 s (lệnh bước làm ngón PD giật, quệt/hất vật)
        rate = PHYS_DT / (0.3 if grip_cmd > grip_now else 0.6)
        grip_now += float(np.clip(grip_cmd - grip_now, -rate, rate))
        set_targets(q_prev + (s + 1) / SUB * (q_cmd - q_prev), grip_now)
        robot.write_data_to_sim(); sim.step(render=(s == SUB - 1)); robot.update(PHYS_DT)
        for _, ro in objs: ro.update(PHYS_DT)
    T_last = T_tgt.copy()
    Ta = tcp_actual()
    place_d435(rigs["cam_wrist"], *wrist_cam_pose(Ta))      # D435 cổ tay đi theo gripper
    log["tcp_target"].append(to7(T_tgt)); log["tcp_actual"].append(to7(Ta)); log["grip_cmd"].append(grip_cmd)
    log["obj"].append(obj_poses()); log["q"].append(robot_q()); log["qF"].append(qF.copy())
    log["q_grip"].append(robot.data.joint_pos.torch[0, gid].cpu().numpy().copy()); log["hold"].append(guard.hold)
    if not args.no_video:
        txt = f"{mode} | {prompt} | t={t / CTRL_HZ:5.2f}s grip={'CLOSE' if grip_cmd > 0.5 else 'open'}"
        if palm_fallback:
            txt += " | PALM: KHONG CO TU THE -> chay DD du phong (tinh la HONG)"
        elif palm is not None:
            txt += " | PALM o duoi"
        if guard.phase in ("open", "ret"):
            txt += f" | tha: {'khoa canh tay cho cang mo' if guard.phase == 'open' else 'rut ra'}"
        views = [label(rgb(cams[n]), (f"{n} (D435)" + (" -> Pi-0" if n == pi0_cam else "")) + (f"  {txt}" if n == "cam1" else ""))
                 for n in ("cam1", "cam2", "cam3")] + [label(rgb(cams["cam_wrist"]), "wrist D435 -> Pi-0")]
        Image.fromarray(grid(views)).save(os.path.join(fdir, f"{t:05d}.png"))
    if t % 30 == 0:
        print(f"  t={t:4d}/{N} tcp err {np.linalg.norm(Ta[:3, 3] - T_tgt[:3, 3]) * 100:5.1f} cm  grip {grip_cmd:.0f}"
              + (f"  infer {np.mean(log['infer_ms'][-3:]):.0f} ms" if log["infer_ms"] else ""), flush=True)

for _ in range(CTRL_HZ):
    physics(SUB, render_last=False)
final = obj_poses()

# ------------------------------------------------------------------ đánh giá
res = dict(env=args.env, task=args.task, mode=mode, run=args.run, seed=seed, prompt=prompt, n_steps=N,
           wall_s=round(time.time() - t_wall, 1), pi0_camera=pi0_cam, time_denoise=args.time_denoise)
tt = np.array(log["tcp_target"]); ta = np.array(log["tcp_actual"]); dem = tcp[:, :3]
res["tcp_track_err_cm"] = dict(mean=float(np.linalg.norm(ta[:, :3] - tt[:, :3], axis=1).mean() * 100),
                               p90=float(np.percentile(np.linalg.norm(ta[:, :3] - tt[:, :3], axis=1), 90) * 100))
res["deviation_from_demo_cm"] = float(np.linalg.norm(ta[:, :3] - dem, axis=1).mean() * 100)
res["objects"] = []
O = np.array(log["obj"])


def soft_cap(z, cap, knee=0.75):
    k = knee * cap; z = np.array(z, float); m = z > k
    z[m] = k + (cap - k) * np.tanh((z[m] - k) / (cap - k))
    return z


for i, (o, _) in enumerate(objs):
    gt_traj = np.array(o["pos_traj_15hz"]); gt_traj[:, 2] = soft_cap(gt_traj[:, 2], meta.get("z_cap", 0.55))
    p0 = start_poses[i, :3]; pe = final[i, :3]
    gt_lift = float(gt_traj[:, 2].max() - gt_traj[0, 2]); sim_lift = float(O[:, i, 2].max() - p0[2])
    gt_move = float(np.linalg.norm(gt_traj[-1] - gt_traj[0]))
    r = dict(name=o["name"], uid=o["uid"], main=o["main"], end_err_cm=float(np.linalg.norm(pe - gt_traj[-1]) * 100),
             gt_move_cm=gt_move * 100, sim_move_cm=float(np.linalg.norm(pe - p0)) * 100, gt_lift_cm=gt_lift * 100,
             sim_lift_cm=sim_lift * 100, fell_off_table=bool(pe[2] < -0.05),
             follow_err_cm=float(np.linalg.norm(O[:, i, :3] - gt_traj[:len(O)], axis=1).mean() * 100))
    if o["main"]:
        lift_ok = gt_lift < 0.05 or sim_lift > 0.5 * gt_lift
        move_ok = r["end_err_cm"] < max(5.0, 0.3 * gt_move * 100)
        r["success_like_demo"] = bool(lift_ok and move_ok and not r["fell_off_table"])
        res["success_like_demo"] = r["success_like_demo"]
    res["objects"].append(r)

moving = float(np.abs(O[-5:, :, :3] - O[-1:, :, :3]).max()) if len(O) >= 5 else 0.0
if "success" in meta:      # điều kiện thành công của chính task (Arena / RoboLab), trong frame world của nguồn
    T_wr = np.array(meta["T_world_robot"])
    names = [o["uid"] for o, _ in objs]

    def T_of(p7):
        T = np.eye(4); T[:3, :3] = Rot.from_quat(p7[3:7]).as_matrix(); T[:3, 3] = p7[:3]; return T

    def world(i):
        return T_wr @ T_of(final[i])

    def ang(Ra, Rb):
        return float(np.linalg.norm(Rot.from_matrix(Ra @ Rb.T).as_rotvec()))

    sc = meta["success"]
    checks = []
    if sc["kind"] == "in_container":
        for a_, b_ in sc["pairs"]:
            ia, ib_ = names.index(a_), names.index(b_)
            Ta_, Tb_ = world(ia), world(ib_)
            lo, hi = np.array(SCENE["objects"][b_]["bbox_obj"])
            pa = (np.linalg.inv(Tb_) @ np.r_[Ta_[:3, 3], 1])[:3]          # tâm vật trong frame vật chứa
            inside = bool((pa[:2] > lo[:2] + 0.005).all() and (pa[:2] < hi[:2] - 0.005).all() and lo[2] - 0.01 < pa[2] < hi[2] + 0.04)
            checks.append(dict(object=a_, container=b_, inside=inside, pos_in_container=pa.round(3).tolist()))
        ok = all(c["inside"] for c in checks)
    elif sc["kind"] == "goal_pose":
        i = names.index(sc["object"]); Tw = world(i)
        zr = sc["z_range_world"]; Rg = Rot.from_quat(sc["quat_xyzw_world"]).as_matrix()
        e = ang(Tw[:3, :3], Rg)
        checks.append(dict(z_world=float(Tw[2, 3]), z_ok=bool(zr[0] <= Tw[2, 3] <= zr[1]), rot_err_rad=e, rot_ok=bool(e <= sc["tol_rad"])))
        ok = checks[0]["z_ok"] and checks[0]["rot_ok"]
    elif sc["kind"] == "lift_target":
        i = names.index(sc["object"]); Tw = world(i); T0 = T_wr @ T_of(start_poses[i])
        tgt = T0[:3, 3] + np.array(sc["delta_xyz"])
        d = float(np.linalg.norm(Tw[:3, 3] - tgt)); lift = float(Tw[2, 3] - T0[2, 3])
        checks.append(dict(dist_to_target_cm=d * 100, lift_cm=lift * 100))
        ok = d <= sc["tol"] and lift >= sc["min_lift"]
    elif sc["kind"] == "upright":
        i = names.index(sc["object"]); Tw = world(i)
        k = "xyz".index(sc["up_axis"]); e = float(np.arccos(np.clip(Tw[2, k], -1, 1)))
        checks.append(dict(tilt_rad=e, z_world=float(Tw[2, 3])))
        ok = e <= sc["tol_rad"] and Tw[2, 3] > meta["table_height_world"] - 0.05
    elif sc["kind"] == "proximity":   # Arena AssemblyTask (peg / gear): gốc vật cách gốc đích <= tol mỗi trục (world)
        Ta_, Tb_ = world(names.index(sc["object"])), world(names.index(sc["target"]))
        d = np.abs(Ta_[:3, 3] - Tb_[:3, 3])
        checks.append(dict(dx_cm=float(d[0] * 100), dy_cm=float(d[1] * 100), dz_cm=float(d[2] * 100)))
        ok = bool((d <= np.array(sc["tol_xyz"])).all())
    else:
        raise ValueError(sc["kind"])
    res["success"] = bool(ok and moving < 0.01)
    res["success_rule"] = f"điều kiện success của task nguồn ({sc['kind']}), xét ở bước cuối, vật đứng yên"
    res["success_checks"] = dict(kind=sc["kind"], items=checks, objects_moving_last_5_steps_m=moving)
else:                      # hocap / hot3d: giống demo
    res["success"] = bool(res.get("success_like_demo"))
    res["success_rule"] = "giống demo: vật chính nhấc >= 50% demo, vị trí cuối lệch < 5 cm, không rơi khỏi bàn"
if log["infer_ms"]:
    res["infer_ms_mean"] = float(np.mean(log["infer_ms"][1:] or log["infer_ms"]))
res["release"] = guard.events
if palm_fallback:
    res.update(palm_found=False, fail="palm_no_pose", fallback_success=res["success"], success=False, palm=palm_g)
if palm is not None:
    pg = []
    for k, tl in enumerate(palm.tails):
        i_c = min(tl.t_c, len(ta) - 1)
        Rg = tl.Tg[:3, :3]; Ra_ = Rot.from_quat(ta[i_c, 3:]).as_matrix()
        g = palm_g["grasps"][k]
        pg.append(dict(width_m=g["width_m"], nstar_mg=g["nstar_mg"], t_close=tl.t_c, t_release=tl.t_rel, t_blend=tl.t_b,
                       reach_err_cm=float(np.linalg.norm(ta[i_c, :3] - tl.Tg[:3, 3]) * 100),
                       reach_err_deg=float(np.degrees(np.arccos(np.clip((np.trace(Rg.T @ Ra_) - 1) / 2, -1, 1))))))
    res.update(palm_found=True, palm=pg)
json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)
np.savez_compressed(os.path.join(out, "rollout.npz"), **{k: np.array(v) for k, v in log.items() if k != "chunks"},
                    chunks=np.array(log["chunks"]) if log["chunks"] else np.zeros(0), demo_tcp=tcp, demo_grip=grip_demo)
main = [r for r in res["objects"] if r.get("main")]
print(f"[run] KẾT QUẢ {args.env}/{args.task} [{mode} run{args.run}]: success={res['success']}"
      + (f" (PALM không có tư thế; DD dự phòng: {res.get('fallback_success')})" if palm_fallback else "")
      + (f" {res['success_checks']['items']}" if "success_checks" in res else "")
      + f"  bám TCP {res['tcp_track_err_cm']['mean']:.1f} cm"
      + (f"  | {main[0]['name']}: lệch cuối {main[0]['end_err_cm']:.1f} cm, nâng {main[0]['sim_lift_cm']:.1f}/{main[0]['gt_lift_cm']:.1f} cm"
         if main else ""), flush=True)
if not args.no_video:
    encode(fdir, os.path.join(out, "video.mp4"))
    os.rmdir(fdir)
    print("[run] video ->", os.path.join(out, "video.mp4"), flush=True)
os._exit(0)
