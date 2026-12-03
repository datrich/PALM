"""Mo phong vat ly grasp trong Isaac Sim (PhysX) cho cac tu the do tws.sim_export (+ baseline ngoai) xuat ra.

Chay bang python cua Isaac Sim (chi numpy, khong import torch / tws khac). Che do:
  probe : nap tung gripper Robotiq (asset chinh thuc), in cay prim, API co san, khep thu -> <out>/probe.json
  calib : khep tu do tung gripper, ghi tam mat pad + do mo theo goc khop -> <out>/calib_<gripper>.json
  run   : cac lan thu (mau x gripper x cach x muc luc) -> <out>/trials.partial.jsonl -> trials.csv

Moi lan thu (nguoi dung chon 17/11/2026: du 3 buoc; m = 0.5 kg; 2 muc luc kep 20 mg / 5 mg):
  Luc kep = luc phap tuyen HIEU DUNG moi ma, dat mo vong theo hieu chinh nguong truot (calib_force: N = F_truot / 2 mu)
  vi contact report bao lech 2-3 lan o luc lon; khong dat duoc (2F-140 mo rong bao hoa ~65 N) -> ghi F_eff_pred.
  A. dat gripper MO tai tu the (gripper hang co dinh vao the gioi qua root_joint), vat dong hoc + mat ban: va cham voi
     mesh that (ban: dinh va cham thap nhat cua gripper < mat ban) -> hong "va_cham"
  B. vat dong luc (trong luc canh tat; moi tai dua vao bang luc ngoai), khep voi muc tieu qua gioi han (drive bao hoa
     o maxForce theo calib_force); hai phia ngon phai cham vat (contact report > 0.3 F) -> hong "khong_kep"
  C. nhac: trong luc + luc quan tinh cua chuyen dong nhac 12.5 cm (gia toc +-2 m/s2, 0.5 s), giu 1.5 s; lech cuoi
     < 10 mm / 10 do va khong luc nao > 30 mm -> hong "roi_khi_nhac"
  D. TWS: lan luot 16 wrench cuc tri, tai ngoai = -m [F ; L tau] quanh goc he mau (TWS da gom trong luc), doc 0.1 s,
     giu 0.3 s, ha 0.1 s, nghi 0.1 s; dat neu lech trong cua so < 5 mm / 5 do; lech tich luy > 20 mm / 15 do -> mat vat
Ma sat mu = 0.5 (nhu bo cham phan tich): vat lieu cua vat combine "min" -> mu hieu dung = min(pad, 0.5).
Dung (lab, GPU1): ~/isaacsim/python.sh tws/sim_isaac.py --mode run --assets <...> --sim <sim/f1> --out <...>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

GRIPPERS = {
    "2f85": dict(usd="Robotiq_2F_85", physics="Physx_parallel_grip", joint="finger_joint", lim=math.radians(47),
                 kind="angular", K=50.0, C=3.0, lever=0.0498),
    "hande": dict(usd="Robotiq_Hand_E", physics="PhysX", joint="left_finger_joint", lim=0.025,
                  kind="linear", K=50000.0, C=200.0, lever=None),
    "2f140": dict(usd="Robotiq_2F_140", physics="Physx_parallel_grip", joint="finger_joint", lim=math.radians(45),
                  kind="angular", K=50.0, C=3.0, lever=0.0498 * 140 / 85),
}
METHODS = ("pred", "gt", "geo", "itup", "direct", "cgen", "gcn")
FORCES = {"manh": 20.0, "vua": 5.0}           # luc kep moi ma, don vi m g
CATS = ("pad", "tip", "finger", "base")        # nhom khau gripper cham vat (ghi o pha close / lift / hold)
G = 9.81
DT = 1.0 / 240
SPACING = 1.0
OBJ_MU = 0.5
# lich (so buoc o 240 Hz)
S_SETTLE, S_CLOSE, S_REG, N_REG = 24, 120, 36, 4
S_LIFT_A, S_HOLD = 60, 360
S_RAMP, S_KEEP, S_REST = 24, 72, 24
TOL = dict(hold_mm=10.0, hold_deg=10.0, hold_max_mm=30.0, tws_mm=5.0, tws_deg=5.0, lost_mm=20.0, lost_deg=15.0)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="probe", choices=["probe", "calib", "run"])
    ap.add_argument("--assets", required=True, help="thu muc robotiq_isaacsim_assets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim", default=None, help="thu muc tws.sim_export (items/, poses.json, names.txt)")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--grippers", default="2f85,hande,2f140")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--limit", type=int, default=0, help="so mau toi da")
    ap.add_argument("--cpu-physx", action="store_true", default=True)
    # thi nghiem 1 (18/11/2026): giao thuc TWS chat hon tren mot tap con (mac dinh = giao thuc chuan, khong doi gi)
    ap.add_argument("--forces", default=",".join(FORCES), help="muc luc can chay (manh,vua)")
    ap.add_argument("--tws-keep", type=float, default=S_KEEP * DT, help="thoi gian GIU moi wrench TWS (s)")
    ap.add_argument("--stages", default=None, help="csv cot file,gripper: chi chay cac cap nay")
    return ap.parse_args()


# ------------------------------------------------------------------ toan hoc
def quat_to_mat(q):            # wxyz
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):            # -> wxyz
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def rot_angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def gf_to_np(M) -> np.ndarray:
    """Gf.Matrix4d (vecto hang) -> 4x4 numpy (vecto cot)."""
    return np.array([[M[i][j] for j in range(4)] for i in range(4)]).T


# ------------------------------------------------------------------ USD
class Usd_:
    """Gom import pxr / omni sau khi SimulationApp chay."""

    def __init__(self):
        from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils
        self.Gf, self.PST, self.PhysxSchema, self.Sdf, self.Usd = Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd
        self.UsdGeom, self.UsdPhysics, self.UsdShade, self.UsdUtils = UsdGeom, UsdPhysics, UsdShade, UsdUtils


def world_of(U, stage, path) -> np.ndarray:
    return gf_to_np(U.UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(U.Usd.TimeCode.Default()))


def set_pose(U, prim, T: np.ndarray):
    x = U.UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTranslateOp(U.UsdGeom.XformOp.PrecisionDouble).Set(U.Gf.Vec3d(*map(float, T[:3, 3])))
    q = mat_to_quat(T[:3, :3])
    x.AddOrientOp(U.UsdGeom.XformOp.PrecisionDouble).Set(U.Gf.Quatd(float(q[0]), U.Gf.Vec3d(*map(float, q[1:]))))


def collision_points(U, stage, body: str) -> np.ndarray:
    """Dinh cac prim va cham duoi `body` (ke ca proxy instance), trong he cua than `body`."""
    Mb = np.linalg.inv(world_of(U, stage, body))
    out = []
    for p in U.Usd.PrimRange(stage.GetPrimAtPath(body), U.Usd.TraverseInstanceProxies()):
        if not p.HasAPI(U.UsdPhysics.CollisionAPI):
            continue
        Mw = Mb @ world_of(U, stage, p.GetPath())
        if p.IsA(U.UsdGeom.Mesh):
            P = np.array(U.UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
        elif p.IsA(U.UsdGeom.Cube):
            s = U.UsdGeom.Cube(p).GetSizeAttr().Get() / 2
            P = np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)], float)
        else:
            continue
        if len(P):
            out.append(P @ Mw[:3, :3].T + Mw[:3, 3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def pad_points(U, stage, body: str) -> tuple[np.ndarray, str]:
    """Dinh cua prim va cham XA NHAT (z lon nhat trong HE BASE_LINK) duoi than fingertip = mieng pad (Hand-E: khoi
    ga o goc dau ngon nho vao trong hon mat pad nen khong lay chung). He tra ve: than `body`.
    18/11/2026: truoc day so z THE GIOI -> dung khi hieu chinh (gripper dung thang) nhung SAI khi chay thu (gripper xoay
    theo tu the grasp): Hand-E co 4 hull nen chon nham hull goc ngon (2F-85 / 2F-140 chi 1 collider, khong anh huong;
    vat ly khong doi vi vat lieu pad gan tren ca than fingertip)."""
    Mb = np.linalg.inv(world_of(U, stage, body))
    Wbase = np.linalg.inv(world_of(U, stage, body.rsplit("/", 1)[0] + "/base_link"))
    best, bz, bname = None, -np.inf, ""
    for p in U.Usd.PrimRange(stage.GetPrimAtPath(body), U.Usd.TraverseInstanceProxies()):
        if p.HasAPI(U.UsdPhysics.CollisionAPI) and p.IsA(U.UsdGeom.Mesh):
            Mw = world_of(U, stage, p.GetPath())
            P = np.array(U.UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
            if not len(P):
                continue
            Mz = Wbase @ Mw
            zb = (P @ Mz[:3, :3].T + Mz[:3, 3])[:, 2].max()
            if zb > bz:
                Ml = Mb @ Mw
                best, bz, bname = P @ Ml[:3, :3].T + Ml[:3, 3], zb, str(p.GetPath())
    return best, bname


PAD_MU = 1.0


def bind_pad_material(U, stage, root: str):
    """Vat lieu pad mu = 1 gan tren than fingertip (cac prim va cham ben duoi la proxy instance, khong gan truc tiep
    duoc); vat dung combine "min" -> mu hieu dung 0.5. -> duong dan vat lieu ma prim va cham pad thuc su nhan."""
    mp = "/World/pad_mat"
    if not stage.GetPrimAtPath(mp):
        m = U.UsdShade.Material.Define(stage, mp)
        pm = U.UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        pm.CreateStaticFrictionAttr(PAD_MU)
        pm.CreateDynamicFrictionAttr(PAD_MU)
        pm.CreateRestitutionAttr(0.0)
    m = U.UsdShade.Material(stage.GetPrimAtPath(mp))
    got = []
    for side in ("left", "right"):
        body = stage.GetPrimAtPath(f"{root}/{side}_fingertip")
        U.UsdShade.MaterialBindingAPI.Apply(body).Bind(m, U.UsdShade.Tokens.weakerThanDescendants, "physics")
        _, name = pad_points(U, stage, f"{root}/{side}_fingertip")
        bm = U.UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(name)).ComputeBoundMaterial("physics")[0]
        got.append(str(bm.GetPath()) if bm else "")
    return got


def gripper_points(U, stage, root: str) -> np.ndarray:
    """Moi dinh va cham cua gripper (he the gioi) - de kiem xuyen mat ban."""
    out = []
    for p in U.Usd.PrimRange(stage.GetPrimAtPath(root), U.Usd.TraverseInstanceProxies()):
        if p.HasAPI(U.UsdPhysics.CollisionAPI) and p.IsA(U.UsdGeom.Mesh):
            Mw = world_of(U, stage, p.GetPath())
            P = np.array(U.UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
            if len(P):
                out.append(P @ Mw[:3, :3].T + Mw[:3, 3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def find_root_joint(U, stage, root: str):
    for p in U.Usd.PrimRange(stage.GetPrimAtPath(root)):
        if p.IsA(U.UsdPhysics.FixedJoint) and not U.UsdPhysics.Joint(p).GetBody0Rel().GetTargets():
            return p
    raise RuntimeError(f"khong thay root_joint duoi {root}")


def add_gripper(U, stage, assets: Path, g: dict, path: str):
    from isaacsim.core.experimental.utils import stage as stage_utils
    stage_utils.add_reference_to_stage(usd_path=str(assets / "grippers" / g["usd"] / f"{g['usd']}.usda"), path=path,
                                       variants=[("Physics", g["physics"])])
    root = f"{path}/{g['usd']}"
    U.PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(root)).CreateSleepThresholdAttr(0.0)
    return root


def place_gripper(U, stage, gpath: str, root: str, T_base: np.ndarray):
    """Dat base_link tai T_base (the gioi) va doi khung the gioi cua root_joint cho khop (gripper co dinh tai do)."""
    grip = stage.GetPrimAtPath(gpath)
    B_rel = np.linalg.inv(world_of(U, stage, gpath)) @ world_of(U, stage, f"{root}/base_link")
    parent = world_of(U, stage, grip.GetParent().GetPath())          # khung cua prim cha (moi truong da doi goc)
    set_pose(U, grip, np.linalg.inv(parent) @ T_base @ np.linalg.inv(B_rel))
    got = world_of(U, stage, f"{root}/base_link")
    assert np.allclose(got, T_base, atol=1e-5), f"dat gripper sai: {got[:3, 3]} != {T_base[:3, 3]}"
    j = U.UsdPhysics.Joint(find_root_joint(U, stage, root))
    p1 = np.array(j.GetLocalPos1Attr().Get() or (0, 0, 0), float)
    r1 = j.GetLocalRot1Attr().Get()
    R1 = quat_to_mat([r1.GetReal(), *r1.GetImaginary()]) if r1 is not None else np.eye(3)
    J1 = np.eye(4)
    J1[:3, :3], J1[:3, 3] = R1, p1
    Jw = T_base @ J1
    q = mat_to_quat(Jw[:3, :3])
    j.CreateLocalPos0Attr().Set(U.Gf.Vec3f(*map(float, Jw[:3, 3])))
    j.CreateLocalRot0Attr().Set(U.Gf.Quatf(float(q[0]), U.Gf.Vec3f(*map(float, q[1:]))))


def set_drive(U, stage, root: str, g: dict, max_force: float | None = None):
    jp = None
    for p in U.Usd.PrimRange(stage.GetPrimAtPath(root)):
        if p.GetName() == g["joint"]:
            jp = p
            break
    d = U.UsdPhysics.DriveAPI.Apply(jp, g["kind"])
    d.CreateStiffnessAttr().Set(g["K"])
    d.CreateDampingAttr().Set(g["C"])
    if max_force is not None:
        d.CreateMaxForceAttr().Set(float(max_force))
    return jp


def physics_scene(U, stage, cpu: bool):
    sc = U.UsdPhysics.Scene.Define(stage, "/physicsScene")
    sc.CreateGravityMagnitudeAttr(0.0)
    ps = U.PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim())
    ps.CreateTimeStepsPerSecondAttr(int(round(1 / DT)))
    ps.CreateEnableGPUDynamicsAttr(not cpu)
    ps.CreateBroadphaseTypeAttr("MBP" if cpu else "GPU")
    ps.CreateSolverTypeAttr("TGS")
    ps.CreateEnableStabilizationAttr(True)
    return sc


def object_material(U, stage):
    m = U.UsdShade.Material.Define(stage, "/World/obj_mat")
    pm = U.UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    pm.CreateStaticFrictionAttr(OBJ_MU)
    pm.CreateDynamicFrictionAttr(OBJ_MU)
    pm.CreateRestitutionAttr(0.0)
    xm = U.PhysxSchema.PhysxMaterialAPI.Apply(m.GetPrim())
    xm.CreateFrictionCombineModeAttr("min")
    return m


def add_object(U, stage, path: str, z: dict, mat, kinematic: bool):
    obj = U.UsdGeom.Xform.Define(stage, path).GetPrim()
    rb = U.UsdPhysics.RigidBodyAPI.Apply(obj)
    rb.CreateKinematicEnabledAttr(kinematic)
    ma = U.UsdPhysics.MassAPI.Apply(obj)
    ma.CreateMassAttr(float(z["mass"]))
    ma.CreateCenterOfMassAttr(U.Gf.Vec3f(*map(float, z["com"])))
    ev, V = np.linalg.eigh(z["inertia"].astype(np.float64))
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    q = mat_to_quat(V)
    ma.CreateDiagonalInertiaAttr(U.Gf.Vec3f(*map(float, np.maximum(ev, 1e-7))))
    ma.CreatePrincipalAxesAttr(U.Gf.Quatf(float(q[0]), U.Gf.Vec3f(*map(float, q[1:]))))
    xr = U.PhysxSchema.PhysxRigidBodyAPI.Apply(obj)
    xr.CreateSolverPositionIterationCountAttr(16)
    xr.CreateSolverVelocityIterationCountAttr(4)
    xr.CreateLinearDampingAttr(0.1)
    xr.CreateAngularDampingAttr(0.1)
    xr.CreateEnableSpeculativeCCDAttr(True)
    xr.CreateSleepThresholdAttr(0.0)              # vat ngu -> contact report rong
    cr = U.PhysxSchema.PhysxContactReportAPI.Apply(obj)
    cr.CreateThresholdAttr(0.0)
    off, foff = z["hull_off"], z["hull_foff"]
    for i in range(len(off) - 1):
        v = z["hull_v"][off[i]:off[i + 1]]
        f = z["hull_f"][foff[i]:foff[i + 1]]
        m = U.UsdGeom.Mesh.Define(stage, f"{path}/h{i:03d}")
        m.CreatePointsAttr([U.Gf.Vec3f(*map(float, p)) for p in v])
        m.CreateFaceVertexCountsAttr([3] * len(f))
        m.CreateFaceVertexIndicesAttr([int(x) for x in f.reshape(-1)])
        m.CreatePurposeAttr("guide")
        U.UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        U.UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        xc = U.PhysxSchema.PhysxCollisionAPI.Apply(m.GetPrim())
        xc.CreateContactOffsetAttr(0.002)
        xc.CreateRestOffsetAttr(0.0005)
        U.UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(
            mat, U.UsdShade.Tokens.weakerThanDescendants, "physics")
    return obj


# ------------------------------------------------------------------ app
class Sim:
    def __init__(self, a):
        from isaacsim import SimulationApp
        # khong can dung hinh (PhysX CPU, moi so do doc tu vat ly): tat cap nhat viewport -- 17/11 Hydra fabric scene
        # delegate sap (segfault) sau ~70 phut dung lai stage; tat crash reporter (mac dinh tu gui bao cao ve NVIDIA)
        if getattr(a, "gui", False):                     # xem truc tiep (tws.sim_replay --gui): cua so + RTX; vat ly van
            self.app = SimulationApp({"headless": False, "renderer": "RaytracedLighting", "active_gpu": a.gpu,   # buoc tay
                                      "physics_gpu": a.gpu, "multi_gpu": False, "width": 1600, "height": 900,
                                      "enable_crashreporter": False})
            import carb
            carb.settings.get_settings().set_bool("/app/player/playSimulations", False)   # app.update chi ve hinh
        else:
            self.app = SimulationApp({"headless": True, "renderer": "MinimalRendering", "minimal_shading_mode": 2,
                                      "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False,
                                      "disable_viewport_updates": True, "enable_crashreporter": False})
        import omni.physx
        import omni.timeline
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.experimental.utils import stage as stage_utils
        from isaacsim.core.simulation_manager import SimulationManager
        self.physx = omni.physx.get_physx_interface()
        self.physx_sim = omni.physx.get_physx_simulation_interface()
        self.tl = omni.timeline.get_timeline_interface()
        self.Articulation, self.RigidPrim, self.stage_utils, self.SM = Articulation, RigidPrim, stage_utils, SimulationManager
        self.U = Usd_()
        self.a = a
        self.assets = Path(a.assets)
        self.nsteps = 0                                    # dem buoc vat ly (luc ngoai dat moi lan update: can 1:1)
        self._sub = self.physx.subscribe_physics_step_events(self._on_step)

    def _on_step(self, dt):
        self.nsteps += 1

    def step1(self):
        """Dung MOT buoc vat ly (khong render, khong app.update: app.update chay 4 buoc / lan o 60 Hz, luc ngoai dat mot
        lan chi tac dung buoc dau). Nhu SimulationContext.step(render=False) cua Isaac Lab."""
        self.physx_sim.simulate(DT, self.t)
        self.physx_sim.fetch_results()
        self.t += DT

    def new_stage(self):
        self.tl.stop()
        st = self.stage_utils.create_new_stage()
        st.SetTimeCodesPerSecond(int(round(1 / DT)))
        physics_scene(self.U, st, self.a.cpu_physx)
        self.U.UsdGeom.SetStageUpAxis(st, self.U.UsdGeom.Tokens.z)
        self.U.UsdGeom.SetStageMetersPerUnit(st, 1.0)
        return st

    def play(self):
        assert self.SM.switch_physics_engine("physx")
        self.app.update()
        self.tl.play()
        self.app.update()
        self.t = 0.0

    def contacts(self):
        """-> danh sach (actor0, actor1, collider0, collider1, [(pos, normal, impulse, separation)])."""
        heads, data = self.physx_sim.get_contact_report()
        P = self.U.PST.intToSdfPath
        out = []
        for h in heads:
            pts = [(np.array(data[i].position), np.array(data[i].normal), np.array(data[i].impulse),
                    float(data[i].separation)) for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)]
            out.append((str(P(h.actor0)), str(P(h.actor1)), str(P(h.collider0)), str(P(h.collider1)), pts))
        return out


# ------------------------------------------------------------------ probe
def api_names(obj) -> list:
    return sorted(m for m in dir(obj) if not m.startswith("_"))


def describe(U, stage, root: str) -> list:
    out = []
    for p in U.Usd.PrimRange(stage.GetPrimAtPath(root), U.Usd.TraverseInstanceProxies()):
        t = str(p.GetTypeName())
        if not (p.HasAPI(U.UsdPhysics.RigidBodyAPI) or "Joint" in t or p.HasAPI(U.UsdPhysics.CollisionAPI)
                or p.HasAPI(U.UsdPhysics.ArticulationRootAPI)):
            continue
        rec = dict(path=str(p.GetPath()), type=t, apis=[str(x) for x in p.GetAppliedSchemas()])
        if "Joint" in t:
            j = U.UsdPhysics.Joint(p)
            rec.update(body0=[str(x) for x in j.GetBody0Rel().GetTargets()], body1=[str(x) for x in j.GetBody1Rel().GetTargets()],
                       localPos0=str(j.GetLocalPos0Attr().Get()), localRot0=str(j.GetLocalRot0Attr().Get()),
                       localPos1=str(j.GetLocalPos1Attr().Get()), localRot1=str(j.GetLocalRot1Attr().Get()))
            for at in p.GetAttributes():
                n = at.GetName()
                if n.startswith(("drive:", "physics:lowerLimit", "physics:upperLimit", "physics:axis")):
                    rec[n] = str(at.Get())
        if p.HasAPI(U.UsdPhysics.CollisionAPI):
            if p.IsA(U.UsdGeom.Mesh):
                pts = np.array(U.UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
                rec["n_points"] = len(pts)
            appr = p.GetAttribute("physics:approximation")
            rec["approx"] = str(appr.Get()) if appr else None
            mat = U.UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
            if mat:
                rec["phys_material"] = {x.GetName(): str(x.Get()) for x in mat.GetPrim().GetAttributes()
                                        if "friction" in x.GetName().lower() or "combine" in x.GetName().lower()}
        out.append(rec)
    return out


def probe(sim: Sim, out: Path):
    U = sim.U
    rep = dict(python=sys.version, api=dict(
        RigidPrim=api_names(sim.RigidPrim), Articulation=api_names(sim.Articulation),
        SimulationManager=api_names(sim.SM), physx_simulation=api_names(sim.physx_sim), physx=api_names(sim.physx)))
    for gname, g in GRIPPERS.items():
        st = sim.new_stage()
        root = add_gripper(U, st, sim.assets, g, "/World/G")
        sim.app.update()
        r = dict(prims=describe(U, st, "/World/G"))
        for side in ("left", "right"):
            P = collision_points(U, st, f"{root}/{side}_fingertip")
            r[f"{side}_fingertip_pts"] = [len(P), P.min(0).round(4).tolist() if len(P) else None,
                                          P.max(0).round(4).tolist() if len(P) else None]
        sim.play()
        art = sim.Articulation(root)
        names = list(art.dof_names)
        r["dof_names"] = names
        ft = sim.RigidPrim([f"{root}/left_fingertip", f"{root}/right_fingertip", f"{root}/base_link"])
        j = names.index(g["joint"])
        traj = []
        for k in range(6):
            q = g["lim"] * k / 5
            art.set_dof_position_targets([q], dof_indices=[j])
            for _ in range(40):
                sim.app.update()
            p, o = ft.get_world_poses()
            traj.append(dict(q_target=q, q=float(np.asarray(art.get_dof_positions().numpy())[0][j]),
                             pos=np.asarray(p.numpy()).round(5).tolist(), quat=np.asarray(o.numpy()).round(5).tolist()))
        r["free_close"] = traj
        sim.tl.stop()
        rep[gname] = r
        print(gname, "dof", names, "\n  khep tu do:", [(round(t["q"], 3), t["pos"][0], t["pos"][1]) for t in traj], flush=True)
    (out / "probe.json").write_text(json.dumps(rep, indent=1), encoding="utf8")
    print("XONG probe", out / "probe.json", flush=True)


# ------------------------------------------------------------------ calib
def inner_faces(U, st, root: str):
    """Tam mat trong cua hai pad (he than fingertip) + truc kep e_c (he base) khi gripper MO."""
    Wb = world_of(U, st, f"{root}/base_link")
    res = {}
    cen = {}
    for side in ("left", "right"):
        body = f"{root}/{side}_fingertip"
        Mb = world_of(U, st, body)
        P, name = pad_points(U, st, body)
        Pb = (np.linalg.inv(Wb) @ Mb @ np.c_[P, np.ones(len(P))].T).T[:, :3]
        cen[side] = Pb.mean(0)
        res[side] = (Mb, P, name)
    ec = cen["right"] - cen["left"]                       # khung than fingertip trung goc base khi mo -> dung hinh hoc
    ec[2] = 0.0
    ec /= np.linalg.norm(ec)
    out = dict(e_c=ec.tolist())
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        Mb, P, name = res[side]
        Pb = (np.linalg.inv(Wb) @ Mb @ np.c_[P, np.ones(len(P))].T).T[:, :3]     # he base
        s = sgn * (Pb @ ec)
        face = s >= s.max() - 0.0005
        lo, hi = Pb[face].min(0), Pb[face].max(0)
        cb = (lo + hi) / 2
        cb_body = (np.linalg.inv(Mb) @ Wb @ np.r_[cb, 1.0])[:3]
        ey = np.cross([0, 0, 1.0], ec)
        out[side] = dict(center_body=cb_body.tolist(), face_w=float((hi - lo) @ np.abs(ey)), face_l=float(hi[2] - lo[2]),
                         collider=name)
    return out


def calibrate(sim: Sim, gname: str, out: Path) -> dict:
    f = out / f"calib_{gname}.json"
    if f.exists():
        return json.loads(f.read_text())
    U, g = sim.U, GRIPPERS[gname]
    st = sim.new_stage()
    root = add_gripper(U, st, sim.assets, g, "/World/G")
    set_drive(U, st, root, g)
    sim.app.update()
    fc = inner_faces(U, st, root)
    fc["pad_material"] = bind_pad_material(U, st, root)
    print(f"  {gname}: vat lieu ma pad nhan duoc {fc['pad_material']}", flush=True)
    sim.play()
    art = sim.Articulation(root)
    j = list(art.dof_names).index(g["joint"])
    bodies = sim.RigidPrim([f"{root}/left_fingertip", f"{root}/right_fingertip", f"{root}/base_link"])
    ec = np.array(fc["e_c"])
    n0 = sim.nsteps
    for _ in range(100):
        sim.app.update()
    ratio = (sim.nsteps - n0) / 100
    print(f"  {gname}: {ratio:.2f} buoc vat ly / lan update (can 1.00)", flush=True)
    tab = []
    for k in range(41):
        q = g["lim"] * k / 40
        art.set_dof_position_targets([q], dof_indices=[j])
        for _ in range(30):
            sim.app.update()
        p, o = bodies.get_world_poses()
        p, o = np.asarray(p.numpy(), float), np.asarray(o.numpy(), float)
        Wb = np.eye(4)
        Wb[:3, :3], Wb[:3, 3] = quat_to_mat(o[2]), p[2]
        cs = []
        for i, side in enumerate(("left", "right")):
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = quat_to_mat(o[i]), p[i]
            cs.append((np.linalg.inv(Wb) @ M @ np.r_[fc[side]["center_body"], 1.0])[:3])
        tab.append(dict(q=float(np.asarray(art.get_dof_positions().numpy())[0][j]), width=float((cs[1] - cs[0]) @ ec),
                        center=((cs[0] + cs[1]) / 2).tolist(), left=cs[0].tolist(), right=cs[1].tolist()))
    sim.tl.stop()
    res = dict(gripper=gname, faces=fc, table=tab, steps_per_update=ratio)
    f.write_text(json.dumps(res, indent=1))
    w = [t["width"] for t in tab]
    print(f"hieu chinh {gname}: do mo {max(w) * 1e3:.1f} -> {min(w) * 1e3:.1f} mm, pad {fc['left']['face_w'] * 1e3:.1f} x "
          f"{fc['left']['face_l'] * 1e3:.1f} mm, tam z {tab[0]['center'][2] * 1e3:.1f} -> {tab[-1]['center'][2] * 1e3:.1f} mm",
          flush=True)
    return res


FORCE_LEVELS = {"2f85": (5.0, 10.0, 20.0, 30.0, 45.0, 65.0), "hande": (60.0, 120.0, 240.0, 360.0, 500.0, 700.0),
                "2f140": (5.0, 15.0, 30.0, 55.0, 85.0, 130.0)}   # moi gripper: phu ca 5 mg va 20 mg (m 0.5 kg)
W_FRAC = (0.15, 0.4, 0.65, 0.9)
PULL_MAX, S_PULL = 400.0, 960


def calib_force(sim: "Sim", gname: str, out: Path, cal: dict) -> dict:
    """Luc phap tuyen HIEU DUNG theo maxForce cua drive, do bang nguong truot: hop dong luc (0.5 kg, khong trong luc)
    kep o do mo w, keo ngang theo be rong pad tang dan toi khi truot 2 mm -> N = F_truot / (2 mu) (hai pad, mu 0.5).
    Day dung la kha nang ma sat mu N moi ma ma bo cham phan tich gia dinh. Khop N = a(w) M + b(w) tung do mo.
    (Kiem 17/11: contact report bao ~ +25% so voi nguong truot; asset cho ~2 N moi N.m o 2F-85, khac huong dan.)"""
    f = out / f"calib_force_{gname}.json"
    if f.exists():
        return json.loads(f.read_text())
    U, g = sim.U, GRIPPERS[gname]
    st = sim.new_stage()
    mat = object_material(U, st)
    Wo = max(t["width"] for t in cal["table"])
    cases = [(fr * Wo, M) for fr in W_FRAC for M in FORCE_LEVELS[gname]]
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    envs = []
    for k, (w, M) in enumerate(cases):
        origin = np.array([(k % 4) * SPACING, (k // 4) * SPACING, 0.0])
        env = f"/World/envs/env_{k:02d}"
        U.UsdGeom.Xform.Define(st, env)
        set_pose(U, st.GetPrimAtPath(env), np.c_[np.r_[np.eye(3), np.zeros((1, 3))], np.r_[origin, 1.0]])
        hv = np.array([[x, y, zz] for x in (-w / 2, w / 2) for y in (-0.01, 0.01) for zz in (-0.008, 0.008)])
        z = dict(hull_v=hv, hull_off=np.array([0, 8]), hull_f=faces, hull_foff=np.array([0, 12]), mass=0.5,
                 com=np.zeros(3), inertia=np.eye(3) * 2e-5)
        add_object(U, st, f"{env}/obj", z, mat, kinematic=False)
        root = add_gripper(U, st, sim.assets, g, f"{env}/grip")
        envs.append((env, root, origin, w, M))
    sim.app.update()
    for env, root, origin, w, M in envs:
        T_loc, _ = base_pose(cal, [0, 0, 0, 1, 0, 0, 0, 0, 1, w])
        Tw = np.eye(4)
        Tw[:3, 3] = origin
        place_gripper(U, st, f"{env}/grip", root, Tw @ T_loc)
        set_drive(U, st, root, g, max_force=M)
        bind_pad_material(U, st, root)
    sim.app.update()
    sim.play()
    import carb
    arts = sim.Articulation([e[1] for e in envs])
    j = list(arts.dof_names).index(g["joint"])
    objs = sim.RigidPrim([f"{e[0]}/obj" for e in envs])
    sid = U.UsdUtils.StageCache.Get().GetId(st).ToLongInt()
    bids = [U.PST.sdfPathToInt(U.Sdf.Path(f"{e[0]}/obj")) for e in envs]
    arts.set_dof_position_targets(np.full((len(envs), 1), g["lim"] + (0.6 if g["kind"] == "angular" else 0.02)),
                                  dof_indices=[j])
    rep_f = np.zeros(len(envs))
    for k in range(S_CLOSE + 60 + 12):
        sim.step1()
        if k >= S_CLOSE + 60:
            for a0, a1, c0, c1, pts in sim.contacts():
                for i, (env, root, *_r) in enumerate(envs):
                    if a0.startswith(f"{env}/obj") or a1.startswith(f"{env}/obj"):
                        other = a1 if a0.startswith(f"{env}/obj") else a0
                        if other.startswith(f"{root}/left_") or other.startswith(f"{root}/right_"):
                            rep_f[i] += sum(abs(float(np.dot(p[2], p[1]))) for p in pts) / DT / 2 / 12
    p0 = np.asarray(objs.get_world_poses()[0].numpy(), float).copy()
    slip = np.full(len(envs), np.nan)
    for k in range(S_PULL):
        fk = PULL_MAX * k / S_PULL
        for i, (env, root, origin, w, M) in enumerate(envs):
            if np.isnan(slip[i]):
                sim.physx_sim.apply_force_at_pos(sid, bids[i], carb.Float3(0.0, float(fk), 0.0),
                                                 carb.Float3(*map(float, origin)), "Force")
        sim.step1()
        p = np.asarray(objs.get_world_poses()[0].numpy(), float)
        moved = np.linalg.norm(p - p0, axis=1) > 0.002
        slip[np.isnan(slip) & moved] = fk
    sim.tl.stop()
    rows = [dict(width=w, max_force=M, N_slip=float(s_ / (2 * OBJ_MU)) if np.isfinite(s_) else None,
                 N_report=float(r_)) for (env, root, origin, w, M), s_, r_ in zip(envs, slip, rep_f)]
    fit = []                                              # moi do mo: cap (maxForce, N) tang dan (noi suy tung khuc)
    for fr in W_FRAC:
        w = fr * Wo
        rr = sorted((r["max_force"], r["N_slip"]) for r in rows if abs(r["width"] - w) < 1e-9 and r["N_slip"] is not None)
        if len(rr) >= 2:
            fit.append(dict(width=w, M=[x for x, _ in rr], N=list(np.maximum.accumulate([y for _, y in rr]))))
    res = dict(gripper=gname, rows=rows, fit=fit)
    f.write_text(json.dumps(res, indent=1))
    for r in rows:
        ns = "khong truot" if r["N_slip"] is None else f"{r['N_slip']:.1f}"
        print(f"  luc {gname}: w {r['width'] * 1e3:5.1f} mm  maxForce {r['max_force']:6.1f} -> N truot {ns}, "
              f"N bao {r['N_report']:.1f}", flush=True)
    return res


def max_force_for(cf: dict, w: float, F: float) -> tuple[float, float]:
    """maxForce de luc phap tuyen hieu dung moi ma = F o do mo w: o moi do mo da hieu chinh, nghich dao N(M) tung khuc
    trong KHOANG DA DO (khong ngoai suy: duong N(M) bao hoa o do mo lon cua 2F-140), roi noi suy theo do mo.
    -> (maxForce, N hieu dung du kien); N du kien < F khi gripper khong dat duoc F o do mo do."""
    fit = sorted(cf["fit"], key=lambda r: r["width"])
    Ms, Ns = [], []
    for r in fit:
        M, N = np.array(r["M"]), np.array(r["N"])
        m_ = float(np.interp(min(F, N[-1]), N, M)) if F >= N[0] else float(M[0] * F / max(N[0], 1e-6))
        Ms.append(m_)
        Ns.append(float(np.interp(m_, M, N)) if m_ >= M[0] else F)
    W = [r["width"] for r in fit]
    return float(np.interp(w, W, Ms)), float(np.interp(w, W, Ns))


def base_pose(cal: dict, pose: list) -> tuple[np.ndarray | None, str]:
    """Tu the phan tich (tam c, truc kep ex, tiep can ez, do mo w; he mau) -> T base_link (he mau) dat tam mat pad o
    do mo w trung c. None neu w ngoai hanh trinh that."""
    c, ex, ez, w = np.array(pose[:3]), np.array(pose[3:6]), np.array(pose[6:9]), float(pose[9])
    tab = cal["table"]
    W = np.array([t["width"] for t in tab])
    C = np.array([t["center"] for t in tab])
    if w > W.max() - 0.0002:                            # va cham luc dat se loai cac truong hop sat mep
        return None, "qua_rong"
    if w < max(W.min(), 0.0) + 0.0005:
        return None, "qua_hep"
    o = np.argsort(W)
    cb = np.array([np.interp(w, W[o], C[o, k]) for k in range(3)])
    e_c = np.array(cal["faces"]["e_c"])
    E = np.c_[e_c, np.cross([0, 0, 1.0], e_c), [0, 0, 1.0]]
    ex = ex / np.linalg.norm(ex)
    ez = ez - (ez @ ex) * ex
    ez /= np.linalg.norm(ez)
    A = np.c_[ex, np.cross(ez, ex), ez]
    R = A @ E.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, c - R @ cb
    return T, ""


# ------------------------------------------------------------------ run
def load_poses(sim_dir: Path) -> dict:
    P = json.loads((sim_dir / "poses.json").read_text(encoding="utf8"))
    ext = sim_dir / "poses_ext.json"
    if ext.exists():
        for n, d in json.loads(ext.read_text(encoding="utf8")).items():
            P.setdefault(n, {}).update(d)
    return P


class Trial:
    """Mot moi truong (cach x muc luc) trong canh cua (mau, gripper)."""

    def __init__(self, k, name, meth, force, origin, T_base, info):
        self.k, self.name, self.meth, self.force, self.origin = k, name, meth, force, origin
        self.T_base, self.info = T_base, info
        self.row = dict(file=name, method=meth, force=force, **{f"an_{x}": info.get(x) for x in ("found", "feas", "nstar", "dh")})
        self.alive = True


def run_stage(sim: Sim, name: str, z: dict, gname: str, cal: dict, cands: list, out_rows: list, cf: dict | None = None):
    """cands: [(cach, muc_luc, pose, info)] -> them dong ket qua vao out_rows."""
    U, g = sim.U, GRIPPERS[gname]
    st = sim.new_stage()
    mat = object_material(U, st)
    trials = []
    for meth, force, pose, info in cands:
        T_loc, why = base_pose(cal, pose)
        k = len(trials)
        origin = np.array([(k % 4) * SPACING, (k // 4) * SPACING, 0.0])
        t = Trial(k, name, meth, force, origin, T_loc, info)
        if T_loc is None:
            t.row.update(placed=0, fail=why)
            out_rows.append(t.row)
            continue
        trials.append(t)
    if not trials:
        return
    for t in trials:
        env = f"/World/envs/env_{t.k:02d}"
        U.UsdGeom.Xform.Define(st, env)
        set_pose(U, st.GetPrimAtPath(env), np.c_[np.r_[np.eye(3), np.zeros((1, 3))], np.r_[t.origin, 1.0]])
        t.obj = f"{env}/obj"
        add_object(U, st, t.obj, z, mat, kinematic=True)
        t.gpath = f"{env}/grip"
        t.root = add_gripper(U, st, sim.assets, g, t.gpath)
    sim.app.update()
    for t in trials:
        Tw = np.eye(4)
        Tw[:3, 3] = t.origin
        Tw = Tw @ t.T_base
        place_gripper(U, st, t.gpath, t.root, Tw)
        set_drive(U, st, t.root, g, max_force=None)
        bind_pad_material(U, st, t.root)
        t.pads = {pad_points(U, st, f"{t.root}/{s}_fingertip")[1] for s in ("left", "right")}
        t.row["pad_cols"] = "|".join(sorted(p.rsplit("/", 1)[-1] for p in t.pads))
    sim.app.update()
    # A1: xuyen mat ban (hinh hoc: dinh va cham thap nhat cua gripper MO so voi mat ban)
    zt = float(z["z_table"])
    for t in trials:
        P = gripper_points(U, st, t.root)
        t.row["gripper_low_mm"] = round((P[:, 2].min() - zt) * 1e3, 2) if len(P) else None
        if len(P) and P[:, 2].min() < zt - 0.002:
            t.alive = False
            t.row.update(placed=0, fail="xuyen_ban")
    # A2: va cham voi vat (vat dong hoc, vai buoc, contact report: tach < -1 mm)
    sim.play()
    for _ in range(6):
        sim.step1()
    hit = {}
    for a0, a1, c0, c1, pts in sim.contacts():
        for t in trials:
            if a0.startswith(t.obj) or a1.startswith(t.obj):
                other = a1 if a0.startswith(t.obj) else a0
                if other.startswith(t.gpath) and pts and min(p[3] for p in pts) < -0.001:
                    hit[t.k] = min(hit.get(t.k, 0.0), min(p[3] for p in pts))
    sim.tl.stop()
    sim.app.update()
    for t in trials:
        if t.k in hit and t.alive:
            t.alive = False
            t.row.update(placed=0, fail="va_cham", pen_mm=round(hit[t.k] * 1e3, 2))
    live = [t for t in trials if t.alive]
    for t in trials:
        if not t.alive:
            st.GetPrimAtPath(f"/World/envs/env_{t.k:02d}").SetActive(False)
            out_rows.append(t.row)
    if not live:
        return
    for t in live:
        t.row["placed"] = 1
        U.UsdPhysics.RigidBodyAPI(st.GetPrimAtPath(t.obj)).GetKinematicEnabledAttr().Set(False)
        F = FORCES[t.force] * float(z["mass"]) * G
        t.F_target = F
        t.max_force, t.F_eff = max_force_for(cf, float(t.info["pose"][9]), F)
        t.row["F_eff_pred"] = round(t.F_eff, 2)
        set_drive(U, st, t.root, g, max_force=t.max_force)
    sim.app.update()
    sim.play()
    simulate_B(sim, st, z, g, live)
    sim.tl.stop()
    sim.app.update()
    out_rows += [t.row for t in live]


def simulate_B(sim: Sim, st, z: dict, g: dict, live: list):
    U = sim.U
    arts = sim.Articulation([t.root for t in live])
    j = list(arts.dof_names).index(g["joint"])
    objs = sim.RigidPrim([t.obj for t in live])
    stage_id = U.UsdUtils.StageCache.Get().GetId(st).ToLongInt()
    body_ids = [U.PST.sdfPathToInt(U.Sdf.Path(t.obj)) for t in live]
    m, L = float(z["mass"]), float(z["L"])
    tws = z["tws"].astype(np.float64)
    import carb

    def apply(t, Fv, Tv):
        if not t.alive:
            return
        p = t.origin                                  # goc he mau (TWS tinh quanh do)
        sim.physx_sim.apply_force_at_pos(stage_id, body_ids[t.i], carb.Float3(*map(float, Fv)),
                                         carb.Float3(*map(float, p)), "Force")
        sim.physx_sim.apply_torque(stage_id, body_ids[t.i], carb.Float3(*map(float, Tv)))

    for i, t in enumerate(live):
        t.i = i
    open_q = np.zeros((len(live), 1))
    close_q = np.full((len(live), 1), g["lim"] + (0.6 if g["kind"] == "angular" else 0.02))

    def pose_all():
        p, o = objs.get_world_poses()
        return np.asarray(p.numpy(), float), np.asarray(o.numpy(), float)

    def side_forces(cl=None):
        """luc phap tuyen (N) cua tung phia ngon (moi khau left_* / right_*) va rieng pad, tren vat cua tung moi truong,
        tu contact report cua buoc vua xong -> (n, 2) phia, (n, 2) pad."""
        f, fp = np.zeros((len(live), 2)), np.zeros((len(live), 2))
        for a0, a1, c0, c1, pts in (sim.contacts() if cl is None else cl):
            for t in live:
                if a0.startswith(t.obj) or a1.startswith(t.obj):
                    other = a1 if a0.startswith(t.obj) else a0
                    fn = sum(abs(float(np.dot(p[2], p[1]))) for p in pts) / DT
                    for s, side in enumerate(("left", "right")):
                        if other.startswith(f"{t.root}/{side}_"):
                            f[t.i, s] += fn
                            if other.startswith(f"{t.root}/{side}_fingertip"):
                                fp[t.i, s] += fn
        return f, fp

    acc_c = {}

    def contact_stats(cl, pos=None):
        """CHI DOC contact report (khong doi vat ly): moi moi truong, theo nhom khau gripper CAT (pad = collider xa nhat
        cua fingertip, tip = phan khac cua fingertip, finger = khau ngon khac, base = long ban kep / than):
        luc phap tuyen |Fn| (N), luc thang dung Fz (N, +z, len VAT; PhysX: phap tuyen huong tu shape1 sang shape0, xung
        luc = n * lambda -> luc len actor0 = +impulse / DT), so diem cham moi pad (trai, phai), ten khau co cham.
        pos (n, 3) = goc he mau cua vat (~ tam vat): dem diem pad co luc huong VAO vat (kiem dau quy uoc)."""
        fn, fz, npad = np.zeros((len(live), 4)), np.zeros((len(live), 4)), np.zeros((len(live), 2))
        sg = np.zeros((len(live), 2))
        links = [set() for _ in live]
        for a0, a1, c0, c1, pts in cl:
            for t in live:
                if a0.startswith(t.obj):
                    other, col, sgn = a1, c1, 1.0
                elif a1.startswith(t.obj):
                    other, col, sgn = a0, c0, -1.0
                else:
                    continue
                if not other.startswith(t.root + "/") or not pts:
                    continue
                link = other[len(t.root) + 1:].split("/")[0]
                cat = (0 if col in t.pads else 1) if link.endswith("_fingertip") else 3 if link == "base_link" else 2
                if link.endswith("_fingertip") and cat == 0:
                    npad[t.i, 0 if link.startswith("left") else 1] += len(pts)
                    if pos is not None:
                        for p in pts:
                            if np.linalg.norm(p[2]) > 1e-9:
                                sg[t.i, 0] += float(np.dot(sgn * p[2], pos[t.i] - p[0]) > 0)
                                sg[t.i, 1] += 1
                fn[t.i, cat] += sum(abs(float(np.dot(p[2], p[1]))) for p in pts) / DT
                fz[t.i, cat] += sgn * sum(float(p[2][2]) for p in pts) / DT
                links[t.i].add(link + (":pad" if cat == 0 else ":" + col.rsplit("/", 1)[-1] if cat == 1 else ""))
        return fn, fz, npad, links, sg

    def acc_add(ph, cl, pos=None):
        fn, fz, npad, links, sg = contact_stats(cl, pos)
        a = acc_c.setdefault(ph, dict(n=0, fn=0.0, fz=0.0, npad=0.0, sg=0.0, links=[set() for _ in live]))
        a["n"] += 1
        a["fn"], a["fz"], a["npad"], a["sg"] = a["fn"] + fn, a["fz"] + fz, a["npad"] + npad, a["sg"] + sg
        for i, s in enumerate(links):
            a["links"][i] |= s

    def acc_write(ph):
        a = acc_c.get(ph)
        if not a or not a["n"]:
            return
        fn, fz, npad = a["fn"] / a["n"], a["fz"] / a["n"], a["npad"] / a["n"]
        for t in live:
            r = t.row
            for c, cat in enumerate(CATS):
                r[f"{ph}_Fn_{cat}"] = round(float(fn[t.i, c]), 2)
                r[f"{ph}_Fz_{cat}"] = round(float(fz[t.i, c]), 2)
            r[f"{ph}_npad_L"], r[f"{ph}_npad_R"] = round(float(npad[t.i, 0]), 2), round(float(npad[t.i, 1]), 2)
            r[f"{ph}_links"] = "|".join(sorted(a["links"][t.i]))
            if a["sg"][t.i, 1] > 0:
                r[f"{ph}_padsign"] = round(float(a["sg"][t.i, 0] / a["sg"][t.i, 1]), 3)

    def step(n=1):
        for _ in range(n):
            sim.step1()

    arts.set_dof_position_targets(open_q, dof_indices=[j])
    n0 = sim.nsteps
    step(S_SETTLE)
    ratio = (sim.nsteps - n0) / S_SETTLE                  # phai = 1 (moi step1 dung mot buoc vat ly)
    for t in live:
        t.row["phys_ratio"] = round(ratio, 3)
    p_open, _ = pose_all()
    arts.set_dof_position_targets(close_q, dof_indices=[j])
    step(S_CLOSE + 60)
    acc, accp = np.zeros((len(live), 2)), np.zeros((len(live), 2))
    pc, _ = pose_all()
    for _ in range(12):
        step()
        cl = sim.contacts()
        a_, b_ = side_forces(cl)
        acc += a_
        accp += b_
        acc_add("close", cl, pc)
    acc_write("close")
    Fm, Fp = acc / 12, accp / 12
    p0, o0 = pose_all()
    for t in live:
        t.row.update(F_left=round(float(Fm[t.i, 0]), 2), F_right=round(float(Fm[t.i, 1]), 2),
                     F_pad_left=round(float(Fp[t.i, 0]), 2), F_pad_right=round(float(Fp[t.i, 1]), 2),
                     F_target=round(t.F_target, 2), max_force=round(t.max_force, 3),
                     close_mm=round(float(np.linalg.norm(p0[t.i] - p_open[t.i]) * 1e3), 2))
        if min(Fm[t.i]) < 0.3 * t.F_target:
            t.alive = False
            t.row.update(fail="khong_kep")
        t.P0, t.R0 = p0[t.i].copy(), quat_to_mat(o0[t.i])

    def dev(t, p, o, ref=None):
        P0, R0 = ref if ref is not None else (t.P0, t.R0)
        return float(np.linalg.norm(p[t.i] - P0) * 1e3), rot_angle_deg(R0.T @ quat_to_mat(o[t.i]))

    # C: nhac + giu
    prof = [(-(G + 2.0), S_LIFT_A), (-(G - 2.0), S_LIFT_A), (-G, S_HOLD)]
    mx = {t.k: 0.0 for t in live}
    for seg, (az, n) in enumerate(prof):
        for k in range(n):
            for t in live:
                apply(t, (0, 0, m * az), (0, 0, 0))
            step()
            if seg == 0:                                  # nhac (G + 2): pha nang nhat
                acc_add("lift", sim.contacts())
            elif seg == 2 and k >= n - 60:                # cuoi pha giu
                acc_add("hold", sim.contacts())
            p, o = pose_all()
            for t in live:
                if t.alive:
                    mx[t.k] = max(mx[t.k], dev(t, p, o)[0])
    acc_write("lift")
    acc_write("hold")
    p, o = pose_all()
    for t in live:
        if not t.alive:
            continue
        d, a = dev(t, p, o)
        t.row.update(hold_mm=round(d, 2), hold_deg=round(a, 2), hold_max_mm=round(mx[t.k], 2))
        if d > TOL["hold_mm"] or a > TOL["hold_deg"] or mx[t.k] > TOL["hold_max_mm"]:
            t.alive = False
            t.row["fail"] = "roi_khi_nhac"
    # D: TWS (giu moi wrench sim.a.tws_keep giay; mac dinh 0.3 s = giao thuc chuan)
    n_tws = len(tws)
    keep = max(1, int(round(sim.a.tws_keep / DT)))
    passed = {t.k: 0 for t in live}
    pass2 = {t.k: 0 for t in live}                        # nguong chat 2 mm / 2 do tren ca cua so
    pass_early = {t.k: 0 for t in live}                   # 5 mm / 5 do, chi tinh doc + 0.3 s dau cua pha giu
    wtop = {t.k: (0.0, 0.0) for t in live}                # lech lon nhat qua moi wrench (mm, do)
    n_early = S_RAMP + min(S_KEEP, keep)
    for s in range(n_tws):
        Fw = -m * tws[s, :3]
        Tw = -m * L * tws[s, 3:]
        p, o = pose_all()
        ref = {t.k: (p[t.i].copy(), quat_to_mat(o[t.i])) for t in live}
        wmax = {t.k: (0.0, 0.0) for t in live}
        wear = {t.k: (0.0, 0.0) for t in live}
        seq = [np.linspace(0, 1, S_RAMP, endpoint=False), np.ones(keep), np.linspace(1, 0, S_RAMP), np.zeros(S_REST)]
        for kk, alpha in enumerate(np.concatenate(seq)):
            for t in live:
                apply(t, alpha * Fw, alpha * Tw)
            step()
            p, o = pose_all()
            for t in live:
                if t.alive:
                    d, a = dev(t, p, o, ref[t.k])
                    wmax[t.k] = (max(wmax[t.k][0], d), max(wmax[t.k][1], a))
                    if kk < n_early:
                        wear[t.k] = (max(wear[t.k][0], d), max(wear[t.k][1], a))
        p, o = pose_all()
        for t in live:
            if not t.alive:
                continue
            if wmax[t.k][0] < TOL["tws_mm"] and wmax[t.k][1] < TOL["tws_deg"]:
                passed[t.k] += 1
            if wmax[t.k][0] < 2.0 and wmax[t.k][1] < 2.0:
                pass2[t.k] += 1
            if wear[t.k][0] < TOL["tws_mm"] and wear[t.k][1] < TOL["tws_deg"]:
                pass_early[t.k] += 1
            wtop[t.k] = (max(wtop[t.k][0], wmax[t.k][0]), max(wtop[t.k][1], wmax[t.k][1]))
            d, a = dev(t, p, o)
            if d > TOL["lost_mm"] or a > TOL["lost_deg"]:
                t.alive = False
                t.row.update(fail="mat_vat_tws", lost_at=s)
    p, o = pose_all()
    for t in live:
        d, a = dev(t, p, o) if hasattr(t, "P0") else (np.nan, np.nan)
        t.row.update(tws_pass=passed.get(t.k, 0), n_tws=n_tws, final_mm=round(d, 2), final_deg=round(a, 2),
                     tws_keep_s=round(keep * DT, 3), tws_pass2=pass2.get(t.k, 0), tws_pass_early=pass_early.get(t.k, 0),
                     tws_wmax_mm=round(wtop.get(t.k, (np.nan, np.nan))[0], 2),
                     tws_wmax_deg=round(wtop.get(t.k, (np.nan, np.nan))[1], 2))
        t.row.setdefault("fail", "")
        t.row["success"] = int(t.row["placed"] == 1 and t.row["fail"] == "" and passed.get(t.k, 0) == n_tws)
        t.row["success_2mm"] = int(t.row["success"] == 1 and pass2.get(t.k, 0) == n_tws)


def run(sim: Sim, a, out: Path):
    sim_dir = Path(a.sim)
    names = (sim_dir / "names.txt").read_text(encoding="utf8").split()
    names = names[:a.limit] if a.limit else names
    poses = load_poses(sim_dir)
    grippers = a.grippers.split(",")
    methods = a.methods.split(",")
    cal = {gname: calibrate(sim, gname, out) for gname in grippers}
    cfs = {gname: calib_force(sim, gname, out, cal[gname]) for gname in grippers}
    forces = [f for f in a.forces.split(",") if f in FORCES]
    stages = None
    if a.stages:
        import csv as _csv
        with open(a.stages, encoding="utf8") as fs:
            stages = {(r["file"], r["gripper"]) for r in _csv.DictReader(fs)}
        print(f"chi chay {len(stages)} cap (mau, gripper) tu {a.stages}; luc {forces}; giu TWS {a.tws_keep} s", flush=True)
    part = out / "trials.partial.jsonl"
    done = set()
    if part.exists():
        for x in part.read_text(encoding="utf8").splitlines():
            if x.strip():
                r = json.loads(x)
                done.add((r["file"], r["gripper"]))
    fp = open(part, "a", encoding="utf8")
    for ni, name in enumerate(names):
        z = dict(np.load(sim_dir / "items" / f"{name}.npz", allow_pickle=False))
        for gname in grippers:
            if (name, gname) in done or (stages is not None and (name, gname) not in stages):
                continue
            t0 = time.time()
            cands = []
            for meth in methods:
                r = poses.get(name, {}).get(meth, {}).get(gname)
                if not r:
                    continue
                for force in forces:
                    if r.get("found") == 1 and r.get("pose"):
                        cands.append((meth, force, r["pose"], r))
            rows = []
            have = poses.get(name, {})
            no_pose = [dict(file=name, method=meth, force=force, placed=0, fail="khong_co_tu_the",
                            an_found=(have[meth].get(gname) or {}).get("found"))
                       for meth in methods if meth in have for force in forces
                       if not (have[meth].get(gname) or {}).get("found") == 1]
            run_stage(sim, name, z, gname, cal[gname], cands, rows, cfs[gname])
            for r in rows + no_pose:
                r["gripper"] = gname
                r.setdefault("success", 0)
                fp.write(json.dumps(r, default=float) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
            ok = sum(r.get("success", 0) for r in rows)
            print(f"  [{ni + 1}/{len(names)}] {name} {gname}: {len(cands)} lan thu, thanh cong {ok}, "
                  f"{time.time() - t0:.0f} s", flush=True)
    fp.close()
    rows = [json.loads(x) for x in part.read_text(encoding="utf8").splitlines() if x.strip()]
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    import csv
    with open(out / "trials.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("XONG", len(rows), "dong ->", out / "trials.csv", flush=True)


def main():
    a = parse()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = Sim(a)
    try:
        if a.mode == "probe":
            probe(sim, out)
        elif a.mode == "calib":
            for gname in a.grippers.split(","):
                calib_force(sim, gname, out, calibrate(sim, gname, out))
        else:
            run(sim, a, out)
    finally:
        sim.app.close()


if __name__ == "__main__":
    main()
