"""Cảnh robot trong Isaac Lab, GIỐNG HỆT cảnh demo (bản chép phần dựng cảnh của runner dd_palm_ws; repo tự chứa):
bàn hộp theo meta.tables_robot (hocap / hot3d) hoặc USD nền thật (arena), vật động có vật lý (màu như lúc quay demo),
UR5e + Robotiq 2F-85 tự lắp (assets/robot, dittopalm.robot). World = frame đế robot, mặt bàn z = 0.

Import SAU khi đã bật AppLauncher. Dùng:
    S = scene.Scene(env, task, args)          # dựng prim (chưa reset)
    cam = S.add_camera("live", K, W, H, data_types=[...])   # camera pinhole (trước reset)
    S.reset()                                 # sim.reset, kiểm FK, đặt vật, cho vật ổn định 1 s
"""
import json
import os

import numpy as np
import omni.usd
import torch
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation as Rot

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.sensors.camera import Camera, CameraCfg

from dittopalm import envs as E
from dittopalm import robot as ROBOT
from dittopalm import ur5e as U

ROBOT.apply(U)
PHYS_DT = 1 / 120
PALETTE = [(0.9, 0.3, 0.3), (0.3, 0.7, 0.95), (0.4, 0.85, 0.45), (0.95, 0.8, 0.2)]   # màu vật HO-Cap (như lúc quay demo)


def gf(M):
    return Gf.Matrix4d(*np.asarray(M, float).T.reshape(-1).tolist())


def look_R(eye, tgt, up=(0, 0, 1.0)):
    """R_world_cam (OpenCV: z nhìn tới, y xuống ảnh)."""
    z = np.asarray(tgt, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x) + 1e-9
    return np.stack([x, np.cross(z, x), z], 1)


def _np(x):
    return (x.torch if hasattr(x, "torch") else x)[0].cpu().numpy()


def check_asset_paths(usds):
    from pxr import UsdUtils
    bad = set()
    for u in usds:
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(u)
        for p in unresolved:
            bad.add(f"{u}: thiếu {p}")
        for p in [l.realPath for l in layers] + list(assets):
            if str(p).startswith("/tmp/"):
                bad.add(f"{u}: trỏ vào /tmp: {p}")
    if bad:
        raise SystemExit("[scene] DỪNG: asset của cảnh bị thiếu, ảnh render sẽ sai so với demo:\n  " + "\n  ".join(sorted(bad)[:20]))


class Scene:
    def __init__(self, env, task, grip_effort=ROBOT.GRIP_EFFORT, grip_stiffness=ROBOT.GRIP_STIFFNESS, grip_armature=ROBOT.GRIP_ARMATURE,
                 obj_depen=0.5, obj_collision="vhacd_fine",
                 sdf_res=256, semantic=False):
        self.env, self.task = env, task
        self.meta = meta = E.load_meta(env, task)
        self.is_arena = "background_usd" in meta
        check_asset_paths(([meta["background_usd"]] if self.is_arena else []) + [o["usd"] for o in meta["objects"]])
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYS_DT, device="cuda:0"))
        self.stage = stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        floor_z = float(meta["floor_z_robot"])
        sim_utils.GroundPlaneCfg().func("/World/floor", sim_utils.GroundPlaneCfg(), translation=(0, 0, floor_z))
        sim_utils.DomeLightCfg(intensity=700.0).func("/World/dome", sim_utils.DomeLightCfg(intensity=700.0))
        sim_utils.DistantLightCfg(intensity=1500.0, angle=1.0).func(
            "/World/sun", sim_utils.DistantLightCfg(intensity=1500.0, angle=1.0), orientation=tuple(Rot.from_euler("xy", [0.4, 0.5]).as_quat()))
        self.scene_json = None
        if self.is_arena:
            bgp = stage.DefinePrim("/World/background", "Xform")
            bgp.GetReferences().AddReference(meta["background_usd"])
            UsdGeom.Xformable(bgp).AddTransformOp().Set(gf(np.linalg.inv(np.array(meta["T_world_robot"]))))
            self.scene_json = json.load(open(os.path.join(os.path.dirname(meta["background_usd"]), "scene.json")))
        else:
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

        # 2F-85 liên động như gripper thật: PD chỉ trên finger_joint, 5 khớp ngón còn lại bám theo qua mimic của asset
        # (dittopalm.robot.gripper_actuators / prepare_gripper).
        self.grip_cfg = dict(model="mimic", drive_joint=ROBOT.GRIP_DRIVE, effort_nm=grip_effort, stiffness=grip_stiffness,
                             armature=grip_armature)
        self.robot = Articulation(ArticulationCfg(
            prim_path="/World/ur5e",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(ROBOT.USD),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False, solver_position_iteration_count=16,
                                                                           solver_velocity_iteration_count=1)),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos={**dict(zip(U.JOINTS, U.HOME.tolist())), **{j: 0.0 for j in U.GRIPPER_JOINTS}}),
            actuators={"arm": ImplicitActuatorCfg(joint_names_expr=U.JOINTS, stiffness=4000.0, damping=200.0, effort_limit_sim=1000.0,
                                                  velocity_limit_sim=3.14),
                       **ROBOT.gripper_actuators(effort=grip_effort, stiffness=grip_stiffness, armature=grip_armature)}))
        fric = UsdShade.Material.Define(stage, "/World/Looks/pad_friction")
        pm = UsdPhysics.MaterialAPI.Apply(fric.GetPrim()); pm.CreateStaticFrictionAttr(1.5); pm.CreateDynamicFrictionAttr(1.2)
        ROBOT.prepare_gripper(stage, "/World/ur5e", fric)   # kiểm 5 khớp ngón còn mimic (thiếu -> AssertionError)

        _ovr = E.WS / "configs" / f"{env}_collision_overrides.json"     # kiểu collision riêng từng vật (bản chép của dd_palm_ws)
        coll_ovr = {k: v for k, v in json.loads(_ovr.read_text()).items() if not k.startswith("_")} if _ovr.exists() else {}

        def set_collision(mp, coll):
            if coll == "keep":
                pass
            elif coll in ("convexHull", "convexDecomposition"):
                UsdPhysics.MeshCollisionAPI.Apply(mp).CreateApproximationAttr().Set(coll)
            elif coll == "vhacd_fine":
                UsdPhysics.MeshCollisionAPI.Apply(mp).CreateApproximationAttr().Set("convexDecomposition")
                cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mp)
                cd.CreateMaxConvexHullsAttr().Set(64); cd.CreateHullVertexLimitAttr().Set(64)
                cd.CreateVoxelResolutionAttr().Set(2000000); cd.CreateErrorPercentageAttr().Set(2.0)
                cd.CreateShrinkWrapAttr().Set(True); cd.CreateMinThicknessAttr().Set(0.001)
            elif coll == "sdf":
                UsdPhysics.MeshCollisionAPI.Apply(mp).CreateApproximationAttr().Set("sdf")
                PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(mp).CreateSdfResolutionAttr().Set(sdf_res)
            pc = PhysxSchema.PhysxCollisionAPI.Apply(mp)
            pc.CreateContactOffsetAttr().Set(0.004); pc.CreateRestOffsetAttr().Set(0.0)

        def usd_kinematic(usd):
            st_ = Usd.Stage.Open(usd)
            return any(pr.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(pr).GetKinematicEnabledAttr().Get()
                       for pr in st_.Traverse())

        self.objs = []
        for i, o in enumerate(meta["objects"]):
            M = np.array(o["T_robot_obj_start"])
            o["kinematic"] = usd_kinematic(o["usd"])
            spawn_kw = dict(semantic_tags=[("class", f"obj{i}")]) if semantic else {}
            ro = RigidObject(RigidObjectCfg(
                prim_path=f"/World/obj{i}",
                spawn=sim_utils.UsdFileCfg(usd_path=o["usd"], rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16, max_depenetration_velocity=obj_depen), **spawn_kw),
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple((M[:3, 3] + [0, 0, 0.0 if o["kinematic"] else 0.003]).tolist()),
                                                          rot=tuple(Rot.from_matrix(M[:3, :3]).as_quat().tolist()))))
            coll = coll_ovr.get(o["uid"], obj_collision)
            if self.is_arena:
                for mp in Usd.PrimRange(stage.GetPrimAtPath(f"/World/obj{i}")):
                    if not mp.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    is_cd = mp.HasAPI(UsdPhysics.MeshCollisionAPI) and \
                        UsdPhysics.MeshCollisionAPI(mp).GetApproximationAttr().Get() == "convexDecomposition"
                    set_collision(mp, coll if (is_cd or o["uid"] in coll_ovr) else "keep")
            else:
                mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/World/obj{i}/mesh"))
                if mesh:
                    mesh.CreateDisplayColorAttr([Gf.Vec3f(*o.get("display_color", PALETTE[i % len(PALETTE)]))])
                    set_collision(mesh.GetPrim(), coll)
            self.objs.append((o, ro))
        self.cams = {}

    # ------------------------------------------------------------------ camera
    def add_camera(self, name, K, W, H, data_types=("rgb",)):
        pin = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(np.asarray(K, float).reshape(-1).tolist(), W, H, clipping_range=(0.02, 20.0))
        cam = Camera(CameraCfg(prim_path=f"/World/cam_{name}", update_period=0, height=H, width=W, spawn=pin,
                               data_types=list(data_types), colorize_semantic_segmentation=False))
        self.cams[name] = (cam, W, H)
        return cam

    def set_camera_pose(self, name, T):
        cam = self.cams[name][0]
        cam.set_world_poses(torch.tensor([T[:3, 3]], dtype=torch.float32, device=self.dev),
                            torch.tensor([Rot.from_matrix(T[:3, :3]).as_quat()], dtype=torch.float32, device=self.dev), convention="ros")

    def grab(self, name, kind="rgb"):
        cam, W, H = self.cams[name]
        cam.update(dt=PHYS_DT)
        if kind == "rgb":
            return _np(cam.data.output["rgb"])[..., :3].astype(np.uint8)
        if kind == "depth":
            d = _np(cam.data.output["distance_to_image_plane"]).reshape(H, W).astype(np.float64)
            d[~np.isfinite(d) | (d <= 0) | (d > 20)] = np.nan
            return d
        if kind == "semantic":                       # -> ảnh nhãn: 0 nền, i + 1 = vật i
            ids = _np(cam.data.output["semantic_segmentation"]).reshape(H, W).astype(np.int64) & 0xFFFFFFFF
            info = cam.data.info[0] if isinstance(cam.data.info, list) else cam.data.info
            id2 = (info.get("semantic_segmentation") or {}).get("idToLabels", {})
            lab = np.zeros((H, W), np.int32)
            for key, v in id2.items():
                c = v.get("class", "") if isinstance(v, dict) else str(v)
                # vật RoboLab có sẵn nhãn class riêng trong USD ("puzzle", "kitchenware") -> replicator gộp "puzzle,obj0"
                tok = [s.strip() for s in c.split(",") if s.strip().startswith("obj") and s.strip()[3:].isdigit()]
                if tok:
                    r, g, b, a_ = (int(x) for x in key.strip("()").split(","))
                    lab[ids == (r | g << 8 | b << 16 | a_ << 24)] = int(tok[0][3:]) + 1
            return lab
        raise ValueError(kind)

    # ------------------------------------------------------------------ robot / vật
    def reset(self, settle_s=1.0):
        self.sim.reset()
        self.dev = dev = self.sim.device
        r = self.robot
        self.jid = [r.joint_names.index(n) for n in U.JOINTS]
        self.gid = [r.joint_names.index(n) for n in U.GRIPPER_JOINTS]
        ib = r.body_names.index("base_link_0")
        q0 = torch.zeros((1, r.num_joints), device=dev); q0[0, self.jid] = torch.tensor(U.HOME, dtype=torch.float32, device=dev)
        r.write_joint_position_to_sim_index(position=q0)
        self.set_targets(U.HOME, 0.0)
        self.physics(30)
        P = r.data.body_link_pose_w.torch[0, ib].cpu().numpy()
        Tsim = np.eye(4); Tsim[:3, :3] = Rot.from_quat(P[3:]).as_matrix(); Tsim[:3, 3] = P[:3]
        Tfk = U.fk_flange(self.robot_q())
        err = np.linalg.norm(Tsim[:3, 3] - Tfk[:3, 3]); err_deg = E.rot_deg(Tsim[:3, :3], Tfk[:3, :3])
        print(f"[scene] FK numpy vs sim (đế gripper): {err * 1000:.2f} mm, {err_deg:.2f}°", flush=True)
        if not (err < 5e-3 and err_deg < 1.0):
            raise SystemExit("[scene] DỪNG: mô hình UR5e numpy không khớp asset")
        start = [np.array(o["T_robot_obj_start"]) for o, _ in self.objs]
        for (o, _), M in zip(self.objs, start):
            if not o["kinematic"]:
                M[2, 3] += 0.003
        self.put_objects(start)
        self.physics(int(settle_s / PHYS_DT), render_last=False)
        self.start_poses = self.obj_poses()

    def robot_q(self):
        return self.robot.data.joint_pos.torch[0, self.jid].cpu().numpy().astype(float)

    def grip_q(self):
        return self.robot.data.joint_pos.torch[0, self.gid].cpu().numpy().copy()

    def set_targets(self, q_arm, grip):
        r = self.robot
        tg = r.data.joint_pos_target.torch.clone() if hasattr(r.data, "joint_pos_target") else r.data.joint_pos.torch.clone()
        tg[0, self.jid] = torch.tensor(q_arm, dtype=tg.dtype, device=self.dev)
        tg[0, self.gid[0]] = U.GRIPPER_CLOSED * float(grip)   # chỉ finger_joint có PD, 5 khớp ngón kia bám theo qua mimic (như dd_palm_ws)
        r.set_joint_position_target_index(target=tg)

    def physics(self, n, render_last=True):
        for k in range(n):
            self.robot.write_data_to_sim()
            self.sim.step(render=render_last and k == n - 1)
            self.robot.update(PHYS_DT)
            for _, ro in self.objs:
                ro.update(PHYS_DT)

    def put_objects(self, poses):
        for (o, ro), M in zip(self.objs, poses):
            p = np.r_[M[:3, 3], Rot.from_matrix(M[:3, :3]).as_quat()]
            ro.write_root_pose_to_sim_index(root_pose=torch.tensor([p], dtype=torch.float32, device=self.dev))
            if not o.get("kinematic"):
                ro.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), dtype=torch.float32, device=self.dev))

    def obj_poses(self):
        return np.stack([ro.data.root_pose_w.torch[0].cpu().numpy() for _, ro in self.objs])

    def tcp(self):
        return U.fk(self.robot_q())
