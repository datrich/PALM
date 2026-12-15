"""Chạy 1 task trên UR5e + Robotiq 2F-85 trong Isaac Lab có vật lý: DemoDiffusion gốc (dd) hoặc DemoDiffusion gốc +
PALM gốc (dd_palm). Môi trường dữ liệu: arena (~/arena_ws_sim), hocap (~/hocap_ws_sim), hot3d (~/hot3d_ws_sim, để sau).

  * Cảnh: arena = USD nền thật (bàn) + vật Arena/RoboLab; hocap / hot3d = bàn hộp theo meta.tables_robot + vật tô màu
    (display_color của meta nếu có, không thì bảng màu theo thứ tự, như lúc quay demo). Asset thiếu -> DỪNG.
  * Camera ngoài: ĐÚNG 4 camera rig PALM lúc quay demo (human_data/<task>/traj_0/rig4/cams.json: K pinhole 640x480,
    T_world_cam OpenCV); Pi-0 nhìn cam1 (thư mục cam0, góc trước-bên như bài DD) + D435 cổ tay (kiểu DROID).
  * DD gốc (deploy/demodiffusion.py): eef_pose.npy = pose panda_link8 (manimo: cartesian_position = FK tới panda_link8),
    điểm kẹp = eef ⊕ 0,1558 m theo z (link8 -> pinch_site của robot_ik DROID). Khởi đầu: IK của eef_pose[0] (không tới
    được -> fail init_unreachable, vẫn chạy để có video). Mỗi 8 bước (người dùng chốt) gửi Pi-0: ảnh cam1 + cổ tay 224,
    7 khớp Franka bóng (đồng bộ từ TCP thật của UR5e), độ mở gripper, prompt, 10 hành động retarget (vận tốc khớp Franka
    đi theo eef[t+1 : t+11] từ trạng thái hiện tại, gripper demo nhị phân > 0,2), time = 0,2; chạy 8 hành động đầu,
    gripper > 0,5 -> khép. Vòng lặp tới N - 10 như bản gốc. Không ReleaseGuard, không nâng sàn / cổ tay.
  * dd_palm: PALM (work/<env>/<task>/palm_grasp.json của scripts/3_palm.py) thay DD quanh lần cầm, tắt Pi-0:
    chuyển (1 s) tới T_g lùi PRE_D theo hướng tiếp cận (PRE_D lớn nhất trong 8/5/3/0 cm không chạm bàn, như
    tws/sim_replay; T_g hoặc T_g·Rz(π) tuỳ cái gần TCP lúc rẽ hơn: 2F-85 đối xứng, cùng cách cầm) -> tiến thẳng 0,4 s -> khép -> mang TCP(t) = W(t) W(t_g)^-1 T_g (30 Hz, mỗi bước DD = 2 khung) tới
    t_end -> trả lại DD (Pi-0 bật lại, trạng thái thật của robot). found = 0 -> fail = palm_no_pose (chạy DD để có video).
  * Không chấm ở đây: chỉ số cầm nắm do scripts/eval_grasp.py tính từ rollout.npz.

  source ~/dd_palm_ws/env.sh
  python scripts/run_robot.py --env arena --task arena_04_lift_object [--palm] [--run 1] [--gui]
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
ap.add_argument("--palm", action="store_true", help="DD + PALM gốc")
ap.add_argument("--run", type=int, default=1, help="số thứ tự lần chạy -> thư mục run<k>")
ap.add_argument("--seed", type=int, default=None, help="mặc định = --run")
ap.add_argument("--time_denoise", type=float, default=0.2)
ap.add_argument("--gripper_threshold", type=float, default=0.2, help="như deploy/demodiffusion.py")
ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--prompt", default="")
ap.add_argument("--d435", default=os.environ.get("D435_USD", os.path.expanduser("~/d435_import/d435_1/completed435ros.usd")))
ap.add_argument("--no_video", action="store_true")
ap.add_argument("--gui", action="store_true")
ap.add_argument("--grip_stiffness", type=float, default=1000.0, help="độ cứng PD của finger_joint (khớp dẫn động duy nhất)")
ap.add_argument("--grip_effort", type=float, default=10.0,
                help="giới hạn mô-men finger_joint (N·m); một động cơ kéo cả hai ngón qua khớp mimic, như cfg UR10e + 2F-85 của Isaac Lab")
ap.add_argument("--grip_armature", type=float, default=0.005,
                help="armature khớp ngón 2F-85 (kg·m²); nhỏ hơn (0, 0,001) thì mimic nổ khi gripper bị ép vào bàn lúc tới tư thế đầu")
ap.add_argument("--obj_depen", type=float, default=0.5, help="max_depenetration_velocity của vật (m/s)")
ap.add_argument("--obj_collision", choices=["vhacd_fine", "sdf", "convexDecomposition", "convexHull"], default="vhacd_fine")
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
from scipy.spatial.transform import Rotation as Rot, Slerp  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402

from ddpalm import droid_franka as F  # noqa: E402
from ddpalm import envs as E  # noqa: E402
from ddpalm import robot as ROBOT  # noqa: E402
from ddpalm import ur5e as U  # noqa: E402

ROBOT.apply(U)   # asset UR5e + 2F-85 tự lắp (scripts/00_build_robot.py): TFIX, HOME tương ứng
DD = os.environ.get("DEMODIFFUSION_DIR", os.path.expanduser("~/demodiffusion"))
sys.path.insert(0, os.path.join(DD, "demodiffusion/deploy/openpi/packages/openpi-client/src"))

CTRL_HZ = 15
PHYS_DT = 1 / 120
SUB = int(round(1 / (CTRL_HZ * PHYS_DT)))
OPEN_LOOP = 8              # người dùng chốt: gọi Pi-0 mỗi 8 bước
HORIZON = 10               # predict_action_horizon
FULL_DIM = 32
L8_TO_PINCH = 0.007 + 0.0038 + 0.145   # panda_link8 -> base_mount -> base 2F-85 -> pinch_site (robot_ik DROID)
CAM_RGB = "Geometry/base_link/camera_bottom_screw_frame/camera_link/camera_color_frame/camera_color_optical_frame/Camera_rgb"
PRE_D = (0.08, 0.05, 0.03, 0.0)        # tws/sim_replay
APPROACH_S, TRANSIT_S, CLOSE_S = 0.4, 1.0, 0.5

ddir = E.data_dir(args.env, args.task)                 # dữ liệu môi trường (chỉ đọc)
wdir = E.work_dir(args.env, args.task)                 # đầu vào mô hình
pdir = E.dd_dir(args.env, args.task) / "processed_3d"
meta = json.loads((wdir / "meta.json").read_text())
RIG = E.cams_json(args.env, args.task)
if not (pdir / "eef_pose.npy").exists():
    stop(f"thiếu {pdir}/eef_pose.npy: chạy scripts/1_dd_hamer.py rồi 2_dd_retarget.py")
eef = np.load(pdir / "eef_pose.npy")
grip_demo = (np.load(pdir / "retarget_gripper_action.npy") > args.gripper_threshold).astype(float)
N = len(eef)
T_L8P = np.eye(4); T_L8P[2, 3] = L8_TO_PINCH
T_demo = [F.pose_to_T(e) @ T_L8P for e in eef]        # điểm kẹp mục tiêu của DD (frame đế robot)
prompt = args.prompt or meta["prompt"]
mode = "dd_palm" if args.palm else "dd"
seed = args.run if args.seed is None else args.seed
out = args.out or str(E.results_dir(args.env, args.task) / mode / f"run{args.run}")
palm_g = None
if args.palm:
    pj = wdir / "palm_grasp.json"
    if not pj.exists():
        stop(f"thiếu {pj}: chạy scripts/3_palm.py")
    palm_g = json.loads(pj.read_text())
os.makedirs(out, exist_ok=True)
fdir = os.path.join(out, "frames"); os.makedirs(fdir, exist_ok=True)
for f in os.listdir(fdir): os.remove(os.path.join(fdir, f))
np.random.seed(seed)
print(f"[run] {args.env}/{args.task} | {mode} run{args.run} seed {seed} | {N} bước @ {CTRL_HZ} Hz | prompt: '{prompt}'", flush=True)


def check_asset_paths(usds):
    """Mọi file (layer USD, MDL, texture) mà USD cảnh tham chiếu phải tồn tại và không nằm trong /tmp; nếu không DỪNG."""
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


if IS_ARENA:   # nền thật (bàn ...): giữ frame world của nguồn dưới /World/background, đặt vào frame đế robot
    bgp = stage.DefinePrim("/World/background", "Xform")
    bgp.GetReferences().AddReference(meta["background_usd"])
    UsdGeom.Xformable(bgp).AddTransformOp().Set(gf(np.linalg.inv(np.array(meta["T_world_robot"]))))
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

# ------------------------------------------------------------------ robot
# 2F-85 như gripper thật: một khớp dẫn động (finger_joint), 5 khớp còn lại giữ PhysxMimicJointAPI của asset (bám
# finger_joint, hai ngón luôn cùng góc). Các khớp mimic không có PD (độ cứng 0).
GRIP_DRIVE, GRIP_PASSIVE = U.GRIPPER_JOINTS[0], U.GRIPPER_JOINTS[1:]
grip_act = dict(effort_limit_sim=args.grip_effort, velocity_limit_sim=3.0, stiffness=args.grip_stiffness, damping=args.grip_stiffness / 100,
                armature=args.grip_armature)
grip_passive = dict(effort_limit_sim=1.0, velocity_limit_sim=3.0, stiffness=0.0, damping=0.0, armature=args.grip_armature)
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
               "gripper": ImplicitActuatorCfg(joint_names_expr=[GRIP_DRIVE], **grip_act),
               "gripper_mimic": ImplicitActuatorCfg(joint_names_expr=GRIP_PASSIVE, **grip_passive)}))
fric = UsdShade.Material.Define(stage, "/World/Looks/pad_friction")
pm = UsdPhysics.MaterialAPI.Apply(fric.GetPrim()); pm.CreateStaticFrictionAttr(1.5); pm.CreateDynamicFrictionAttr(1.2)
for pr in Usd.PrimRange(stage.GetPrimAtPath("/World/ur5e")):
    if "/Gripper" not in str(pr.GetPath()):
        continue
    if pr.HasAPI(UsdPhysics.ArticulationRootAPI):
        pr.RemoveAPI(UsdPhysics.ArticulationRootAPI); pr.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    if pr.IsA(UsdPhysics.RevoluteJoint) and pr.GetName() != GRIP_DRIVE:
        assert any(a.startswith("PhysxMimicJointAPI") for a in pr.GetAppliedSchemas()), f"khớp {pr.GetPath()} thiếu mimic"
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
    """Vật cố định (fixed asset của Arena) được xuất thành rigid body kinematic: đặt đúng pose, không thả rơi."""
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

# ------------------------------------------------------------------ camera: 4 camera rig PALM (như lúc quay demo) + D435 cổ tay
W_RIG, H_RIG = int(RIG.get("W", 640)), int(RIG.get("H", 480))
K_RIG = np.array(RIG["K"], float)
pin = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(K_RIG.reshape(-1).tolist(), W_RIG, H_RIG, clipping_range=(0.02, 20.0))
RIG_NAMES = [c.get("name", f"cam{k + 1}") for k, c in enumerate(RIG["cams"])]
cams = {n: Camera(CameraCfg(prim_path=f"/World/rig_{n}", update_period=0, height=H_RIG, width=W_RIG, spawn=pin,
                            data_types=["rgb"])) for n in RIG_NAMES}
PI0_CAM = RIG.get("pi0_cam", "cam1")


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
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 20.0))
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


wrist_rig = add_d435("cam_wrist")
cam_wrist = Camera(CameraCfg(prim_path=f"/World/cam_wrist/{CAM_RGB}", update_period=0, height=360, width=640,
                             data_types=["rgb"], spawn=None))


def wrist_cam_pose(T_tcp):
    """D435 cổ tay (kiểu DROID): trên đế gripper, lệch 9 cm về -x TCP, nhìn dọc hướng tiếp cận về đầu ngón."""
    R = T_tcp[:3, :3]
    eye = T_tcp[:3, 3] + R @ np.array([-0.09, 0.0, -0.11])
    tg = T_tcp[:3, 3] + R @ np.array([0.0, 0.0, 0.04])
    return eye, look_R(eye, tg, up=-R[:, 0])


sim.reset()
dev = sim.device
for n, c in zip(RIG_NAMES, RIG["cams"]):
    Tc = np.array(c.get("T_robot_cam", c["T_world_cam"]), float)          # world của rig4 = frame đế robot
    cams[n].set_world_poses(torch.tensor([Tc[:3, 3]], dtype=torch.float32, device=dev),
                            torch.tensor([Rot.from_matrix(Tc[:3, :3]).as_quat()], dtype=torch.float32, device=dev),
                            convention="ros")
jid = [robot.joint_names.index(n) for n in U.JOINTS]
gid = [robot.joint_names.index(n) for n in U.GRIPPER_JOINTS]
ib = robot.body_names.index("base_link_0")


def robot_q():
    return robot.data.joint_pos.torch[0, jid].cpu().numpy().astype(float)


def set_targets(q_arm, grip):
    tg = robot.data.joint_pos_target.torch.clone() if hasattr(robot.data, "joint_pos_target") else robot.data.joint_pos.torch.clone()
    tg[0, jid] = torch.tensor(q_arm, dtype=tg.dtype, device=dev)
    tg[0, gid[0]] = U.GRIPPER_CLOSED * float(grip)   # chỉ finger_joint có PD, 5 khớp ngón kia bám theo qua mimic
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


def tile(img, w=480, h=360):
    return np.asarray(Image.fromarray(img).resize((w, h)))


def encode(frames_dir, path):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(CTRL_HZ), "-i", os.path.join(frames_dir, "%05d.png"),
                    "-c:v", "libvpx-vp9", "-crf", "34", "-b:v", "0", "-row-mt", "1", "-cpu-used", "4", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", path], check=True)
    for f in os.listdir(frames_dir): os.remove(os.path.join(frames_dir, f))


def to7(T):
    return np.r_[T[:3, 3], Rot.from_matrix(T[:3, :3]).as_quat()]


def rot_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(Rot.from_matrix(Ra @ Rb.T).as_rotvec())))


q0 = torch.zeros((1, robot.num_joints), device=dev); q0[0, jid] = torch.tensor(U.HOME, dtype=torch.float32, device=dev)
robot.write_joint_position_to_sim_index(position=q0)
set_targets(U.HOME, 0.0)
physics(30)
P = robot.data.body_link_pose_w.torch[0, ib].cpu().numpy()
Tsim = np.eye(4); Tsim[:3, :3] = Rot.from_quat(P[3:]).as_matrix(); Tsim[:3, 3] = P[:3]
Tfk = U.fk_flange(robot_q())
err = np.linalg.norm(Tsim[:3, 3] - Tfk[:3, 3]); err_deg = rot_deg(Tsim[:3, :3], Tfk[:3, :3])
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


def tcp_actual():
    return U.fk(robot_q())


# ------------------------------------------------------------------ PALM: lịch đoạn thay DD
fail = None
palm = None
if palm_g is not None:
    if not palm_g.get("found"):
        fail = "palm_no_pose"
        print(f"[run] PALM không có tư thế kẹp (found=0, {palm_g.get('fail')}): DD + PALM tính là HỎNG; robot chạy DD để quay video",
              flush=True)
    else:
        Tg = np.array(palm_g["T_g"])
        Wrel = [np.array(x) for x in palm_g["W_rel"]]             # 30 Hz, khung t_g .. t_end - 1
        ez = Tg[:3, 2]
        w_open = 0.085 - 0.02
        pts_open = np.array([[sx * 0.012, sy * (w_open / 2 + 0.01), sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.035, 0.03)]
                            + [[sx * 0.045, sy * 0.05, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.13, -0.03)])

        def low_z(T):
            return float((T[:3, 3] + pts_open @ T[:3, :3].T)[:, 2].min())
        pre_d = next((d for d in PRE_D if low_z(np.r_[np.c_[Tg[:3, :3], Tg[:3, 3] - d * ez], [[0, 0, 0, 1]]]) > -0.002), 0.0)
        T_pre = Tg.copy(); T_pre[:3, 3] -= pre_d * ez
        s_g = int(palm_g["t_g"]) // 2                             # bước DD (15 Hz) ứng với khung 30 Hz t_g
        n_tr, n_ap, n_cl = int(round(TRANSIT_S * CTRL_HZ)), int(round(APPROACH_S * CTRL_HZ)), int(round(CLOSE_S * CTRL_HZ))
        s_b = max(0, s_g - n_tr - n_ap - n_cl)
        n_carry = (len(Wrel) - 1) // 2
        palm = dict(Tg=Tg, T_pre=T_pre, pre_d=pre_d, s_b=s_b, s_ap=s_b + n_tr, s_cl=s_b + n_tr + n_ap, s_g=s_b + n_tr + n_ap + n_cl,
                    s_e=s_b + n_tr + n_ap + n_cl + n_carry, Wrel=Wrel, low_z_at_Tg=low_z(Tg))
        print(f"[run] PALM: t_g = khung {palm_g['t_g']} (30 Hz), t_end = {palm_g['t_end']}; DD bước {s_b} -> chuyển tới T_g lùi "
              f"{pre_d * 100:.0f} cm (bước {palm['s_ap']}), tiến 0,4 s, khép (bước {palm['s_cl']}), mang {n_carry} bước tới bước "
              f"{palm['s_e']}; TCP PALM {np.round(Tg[:3, 3], 3)}, độ mở {palm_g['width_m'] * 100:.1f} cm", flush=True)


def palm_target(t, T_from):
    """-> (T_tcp, grip) trong đoạn PALM ở bước t, hoặc None nếu ngoài đoạn."""
    p = palm
    if p is None or not (p["s_b"] <= t < p["s_e"]):
        return None
    if t < p["s_ap"]:                                       # chuyển tới tư thế lùi PRE_D (nội suy từ TCP lúc rẽ)
        s = (t + 1 - p["s_b"]) / max(1, p["s_ap"] - p["s_b"])
        s = 0.5 - 0.5 * np.cos(np.pi * s)
        return interp_T(T_from, p["T_pre"], s), 0.0
    if t < p["s_cl"]:                                       # tiến thẳng theo hướng tiếp cận
        s = (t + 1 - p["s_ap"]) / max(1, p["s_cl"] - p["s_ap"])
        return interp_T(p["T_pre"], p["Tg"], s), 0.0
    if t < p["s_g"]:                                        # khép, đứng yên
        return p["Tg"], 1.0
    f = min(2 * (t + 1 - p["s_g"]), len(p["Wrel"]) - 1)     # mang theo cổ tay: mỗi bước 15 Hz = 2 khung 30 Hz
    return p["Wrel"][f] @ p["Tg"], 1.0


def interp_T(Ta, Tb, s):
    T = np.eye(4)
    T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
    T[:3, :3] = Slerp([0, 1], Rot.from_matrix([Ta[:3, :3], Tb[:3, :3]]))(s).as_matrix()
    return T


# ------------------------------------------------------------------ đưa robot tới pose đầu (eef_pose[0]), nối Pi-0
q_init, info = U.choose_branch(T_demo)
print(f"[run] nhánh IK UR5e: {info['n_branches']} nhánh, bám thử {info['mean_err'] * 100:.1f} cm", flush=True)
qa = U.HOME.copy()
n_move = int(2.0 * CTRL_HZ)
for k in range(1, n_move + 1):
    s = 0.5 - 0.5 * np.cos(np.pi * k / n_move)
    set_targets(qa + s * (q_init - qa), grip_demo[0]); physics(SUB, render_last=False)
physics(int(0.5 / PHYS_DT), render_last=False)
qg0 = robot.data.joint_pos.torch[0, gid].cpu().numpy()
print(f"[run] khớp ngón sau khi tới tư thế đầu: {np.round(qg0, 3).tolist()}", flush=True)
if not np.isfinite(qg0).all() or np.abs(qg0).max() > 1.0:
    stop("[run] DỪNG: gripper mất ổn định (khớp ngón ngoài [-1, 1] rad)")
T0a = tcp_actual()
init_err = (float(np.linalg.norm(T0a[:3, 3] - T_demo[0][:3, 3])), rot_deg(T0a[:3, :3], T_demo[0][:3, :3]))
print(f"[run] tư thế đầu: lệch eef_pose[0] {init_err[0] * 100:.1f} cm, {init_err[1]:.1f}°", flush=True)
if init_err[0] > 0.02 or init_err[1] > 10:
    fail = fail or "init_unreachable"
    print("[run] KHÔNG tới được eef_pose[0] (fail = init_unreachable); vẫn chạy để có video", flush=True)

from openpi_client import image_tools, websocket_client_policy  # noqa: E402
import socket  # noqa: E402

# client openpi chờ server VÔ HẠN -> server chết thì lần chạy treo tới timeout. Chờ tối đa 120 s.
for _ in range(60):
    try:
        socket.create_connection((args.host, args.port), timeout=2).close(); break
    except OSError:
        time.sleep(2)
else:
    print(f"[run] DỪNG: không kết nối được server Pi-0 {args.host}:{args.port} sau 120 s", flush=True)
    os._exit(3)
client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
print(f"[run] đã kết nối Pi-0 {args.host}:{args.port}", flush=True)

place_d435(wrist_rig, *wrist_cam_pose(tcp_actual())); physics(1)
qF = F.solve_ik(tcp_actual(), F.HOME, iters=300)
log = dict(tcp_target=[], tcp_actual=[], grip_cmd=[], obj=[], q=[], qF=[], infer_ms=[], chunks=[], q_grip=[], src=[])
chunk, k_chunk = None, OPEN_LOOP
q_cmd = robot_q()
grip_now = float(grip_demo[0])
T_rez = None
palm_rec = {}
T_STEPS = N - HORIZON                                   # như bản gốc: while timestep < len(eef_pose_list) - 10
t_wall = time.time()
for t in range(T_STEPS):
    pt = None
    if palm is not None:
        if t == palm["s_b"]:
            T_rez = tcp_actual()
            # 2F-85 đối xứng: T_g và T_g·Rz(π) là CÙNG một cách cầm (cùng tâm, cùng trục kẹp, cùng hướng tiếp cận, chỉ
            # đổi hai má). PALM gốc đặt gripper bay tự do nên dấu trục kẹp không quan trọng; trên cánh tay thì chọn dấu
            # gần TCP lúc rẽ để khỏi quay cổ tay ~180° trong đoạn chuyển. low_z đối xứng -> pre_d không đổi; đoạn mang
            # W(t) W(t_g)^-1 T_g nhân bên trái nên vẫn đúng.
            RZ_PI = np.diag([-1.0, -1.0, 1.0, 1.0])
            a0, a1 = rot_deg(T_rez[:3, :3], palm["Tg"][:3, :3]), rot_deg(T_rez[:3, :3], (palm["Tg"] @ RZ_PI)[:3, :3])
            palm_rec.update(rot_to_Tg_deg=a0, rot_to_Tg_flip_deg=a1, flip_Tg=bool(a1 < a0))
            if a1 < a0:
                palm["Tg"] = palm["Tg"] @ RZ_PI; palm["T_pre"] = palm["T_pre"] @ RZ_PI
            print(f"[run] PALM rẽ ở bước {t}: TCP -> T_g {a0:.0f}°, -> T_g·Rz(π) {a1:.0f}° => dùng "
                  f"{'T_g·Rz(π)' if a1 < a0 else 'T_g'}", flush=True)
        pt = palm_target(t, T_rez) if T_rez is not None else None
    if pt is not None:                                  # đoạn PALM: Pi-0 tắt
        T_tgt, grip_cmd = pt
        k_chunk = OPEN_LOOP                             # ra khỏi đoạn -> gọi Pi-0 ngay với trạng thái thật
        src = "palm"
    else:
        if k_chunk >= OPEN_LOOP:
            k_chunk = 0
            qF = F.solve_ik(tcp_actual(), qF, iters=30)  # trạng thái robot thật (UR5e) -> Franka bóng
            img_ext, img_wrist = rgb(cams[PI0_CAM]), rgb(cam_wrist)
            obs = {"observation/exterior_image_1_left": image_tools.convert_to_uint8(image_tools.resize_with_pad(img_ext, 224, 224)),
                   "observation/wrist_image_left": image_tools.convert_to_uint8(image_tools.resize_with_pad(img_wrist, 224, 224)),
                   "observation/joint_position": qF.astype(np.float64),
                   "observation/gripper_position": np.array([np.clip(robot.data.joint_pos.torch[0, gid[0]].item() / U.GRIPPER_CLOSED, 0, 1)]),
                   "prompt": prompt}
            acts = np.zeros((HORIZON, FULL_DIM)); qs = qF.copy()
            for i in range(HORIZON):                    # create_action_dict(cartesian_position) nối tiếp từ trạng thái hiện tại
                v = F.velocity_ik(qs, T_demo[min(t + 1 + i, N - 1)]); acts[i, :7] = v; qs = F.step(qs, v)
            acts[:, 7] = grip_demo[t:t + HORIZON] if t + HORIZON < N else grip_demo[-HORIZON:]
            obs["retargeted_actions"] = acts; obs["time"] = float(args.time_denoise)
            t0 = time.time()
            chunk = np.asarray(client.infer(obs)["actions"])[:, :8]
            log["infer_ms"].append((time.time() - t0) * 1000); log["chunks"].append(chunk)
        a = chunk[k_chunk]; k_chunk += 1
        grip_cmd = 1.0 if a[7] > 0.5 else 0.0
        qF = F.step(qF, a[:7])
        T_tgt = F.fk(qF)
        src = "dd"
    if palm is not None and t == palm["s_cl"] - 1:
        Ta_ = tcp_actual()
        palm_rec["reach_err_cm"] = float(np.linalg.norm(Ta_[:3, 3] - palm["Tg"][:3, 3]) * 100)
        palm_rec["reach_err_deg"] = rot_deg(Ta_[:3, :3], palm["Tg"][:3, :3])
    q_prev = q_cmd.copy()
    q = robot_q()
    for _ in range(4):
        q, _ = U.ik_step(q, T_tgt, max_step=0.15)
    dq = q - q_prev; m = np.abs(dq).max() / 0.2
    q_cmd = q_prev + (dq / m if m > 1 else dq)
    for s in range(SUB):
        # gripper đóng theo dốc 0,3 s, mở theo dốc 0,6 s (tốc độ 2F-85 thật)
        rate = PHYS_DT / (0.3 if grip_cmd > grip_now else 0.6)
        grip_now += float(np.clip(grip_cmd - grip_now, -rate, rate))
        set_targets(q_prev + (s + 1) / SUB * (q_cmd - q_prev), grip_now)
        robot.write_data_to_sim(); sim.step(render=(s == SUB - 1)); robot.update(PHYS_DT)
        for _, ro in objs: ro.update(PHYS_DT)
    Ta = tcp_actual()
    place_d435(wrist_rig, *wrist_cam_pose(Ta))          # D435 cổ tay đi theo gripper
    log["tcp_target"].append(to7(T_tgt)); log["tcp_actual"].append(to7(Ta)); log["grip_cmd"].append(grip_cmd)
    log["obj"].append(obj_poses()); log["q"].append(robot_q()); log["qF"].append(qF.copy()); log["src"].append(src == "palm")
    log["q_grip"].append(robot.data.joint_pos.torch[0, gid].cpu().numpy().copy())
    if not np.isfinite(log["q_grip"][-1]).all() or np.abs(log["q_grip"][-1]).max() > 1.0:
        stop(f"[run] DỪNG: gripper mất ổn định ở bước {t} (khớp ngón {np.round(log['q_grip'][-1], 2).tolist()})")
    if not args.no_video:
        txt = f"{mode} | t={t / CTRL_HZ:5.2f}s grip={'CLOSE' if grip_cmd > 0.5 else 'open'}"
        if fail == "palm_no_pose":
            txt += " | PALM: KHONG CO TU THE -> chay DD (tinh la HONG)"
        elif src == "palm":
            txt += " | PALM (Pi-0 tat)"
        views = [label(tile(rgb(cams[n])), f"{n} (rig PALM)" + (" -> Pi-0" if n == PI0_CAM else "")) for n in RIG_NAMES]
        views.append(label(tile(rgb(cam_wrist)), "wrist D435 -> Pi-0"))
        info_img = np.zeros_like(views[0]); info_img = label(info_img, f"{args.task}\n{prompt}\n{txt}")
        views.append(info_img)
        Image.fromarray(np.concatenate([np.concatenate(views[:3], 1), np.concatenate(views[3:6], 1)], 0)).save(
            os.path.join(fdir, f"{t:05d}.png"))
    if t % 30 == 0:
        print(f"  t={t:4d}/{T_STEPS} [{src}] tcp err {np.linalg.norm(Ta[:3, 3] - T_tgt[:3, 3]) * 100:5.1f} cm  grip {grip_cmd:.0f}"
              + (f"  infer {np.mean(log['infer_ms'][-3:]):.0f} ms" if log["infer_ms"] else ""), flush=True)

for _ in range(CTRL_HZ):
    physics(SUB, render_last=False)

# ------------------------------------------------------------------ ghi kết quả
res = dict(env=args.env, task=args.task, mode=mode, run=args.run, seed=seed, prompt=prompt, n_steps=T_STEPS, n_demo=N,
           wall_s=round(time.time() - t_wall, 1), pi0_camera=PI0_CAM, time_denoise=args.time_denoise, open_loop=OPEN_LOOP,
           init_err_cm=init_err[0] * 100, init_err_deg=init_err[1])
tt = np.array(log["tcp_target"]); ta = np.array(log["tcp_actual"]); dem = np.array([T[:3, 3] for T in T_demo[:len(ta)]])
res["tcp_track_err_cm"] = dict(mean=float(np.linalg.norm(ta[:, :3] - tt[:, :3], axis=1).mean() * 100),
                               p90=float(np.percentile(np.linalg.norm(ta[:, :3] - tt[:, :3], axis=1), 90) * 100))
res["deviation_from_demo_cm"] = float(np.linalg.norm(ta[:, :3] - dem, axis=1).mean() * 100)
if log["infer_ms"]:
    res["infer_ms_mean"] = float(np.mean(log["infer_ms"][1:] or log["infer_ms"]))
    res["n_infer"] = len(log["infer_ms"])
if fail is not None:
    res["fail"] = fail
res["gripper"] = dict(model="mimic", drive_joint=GRIP_DRIVE, effort_nm=args.grip_effort, stiffness=args.grip_stiffness,
                     armature=args.grip_armature)
if palm_g is not None:
    res["palm_found"] = bool(palm_g.get("found"))
    if palm is not None:
        res["palm"] = dict(t_g=palm_g["t_g"], t_end=palm_g["t_end"], pre_d_m=palm["pre_d"], width_m=palm_g["width_m"],
                           steps=dict(s_b=palm["s_b"], s_ap=palm["s_ap"], s_cl=palm["s_cl"], s_g=palm["s_g"], s_e=palm["s_e"]),
                           gripper_low_z_at_Tg_m=palm["low_z_at_Tg"], **palm_rec)
json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)
np.savez_compressed(os.path.join(out, "rollout.npz"), **{k: np.array(v) for k, v in log.items() if k != "chunks"},
                    chunks=np.array(log["chunks"]) if log["chunks"] else np.zeros(0), demo_eef=eef, demo_grip=grip_demo)
print(f"[run] XONG {args.env}/{args.task} [{mode} run{args.run}]" + (f" fail={fail}" if fail else "")
      + f"  bám TCP {res['tcp_track_err_cm']['mean']:.1f} cm", flush=True)
if not args.no_video:
    encode(fdir, os.path.join(out, "video.mp4"))
    os.rmdir(fdir)
    print("[run] video ->", os.path.join(out, "video.mp4"), flush=True)
os._exit(0)
