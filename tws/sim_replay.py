"""Danh gia gripper BAM THEO DEMO trong Isaac Sim (nguoi dung yeu cau 18/11/2026): moi canh (doan mot tay, tws.replay_export)
x gripper x cach -> gripper cam vat tai tu the cua cach do roi THUC HIEN CHUYEN DONG CO TAY CUA NGUOI (retarget cung).

Moi lan thu (luc manh 20 mg, m 0.5 kg, mu 0.5 nhu danh gia tinh; TRONG LUC BAT cho vat; gripper khong chiu trong luc):
  0. vat dat dung tu the GT luc t_g (dau pha mang; thuong = t0): D_g = obj_T[t_g] obj_T[t0]^-1; mat ban = diem thap nhat
     cua vat o tu the do; tu the grasp cua moi cach (he vat luc t0) -> D_g T_g;
  A. dat gripper MO tai tu the grasp: kiem xuyen ban (hinh hoc) va va cham voi vat (vat dong hoc) -> "xuyen_ban" /
     "va_cham" nhu danh gia tinh;
  B. tiep can: gripper (gan vao mot de KINEMATIC qua khop co dinh root_joint) lui PRE_D theo huong tiep can roi tien thang
     toi tu the trong 0.4 s, vat dong luc nam tren ban (hop tinh, mat ban = diem thap nhat cua vat luc t0); ghi do vat bi
     day lech;
  C. khep (nhu danh gia tinh): hai phia ngon phai cham vat > 0.3 F, neu khong -> "khong_kep";
  D. phat lai tu t_g (truoc luc vat roi ban 0.1 s) toi het pha mang: de gripper di theo W(t) W(t_g)^-1 T_g, W = khung co
     tay giai phau cua tay cam (lam min Gauss sigma 1.5 khung, noi suy vi tri tuyen tinh / quay slerp moi buoc 240 Hz).
Do (moi khung demo):
  truot = lech cua vat SO VOI GRIPPER (base_link) so voi luc bat dau phat lai, tai khoi tam: mm / do;
  lech_gt = lech cua vat so voi quy dao GT (tham khao: nguoi xoay vat trong tay, mang cung theo co tay khong bam GT duoc);
  ban = khoang cach diem thap nhat cua gripper toi mat ban (va cham gripper - ban bi LOC de khoi no vat ly; < -2 mm -> co
  "cham_ban").
Dat (success) = qua A-C va truot <= 20 mm va <= 15 do suot pha phat lai (khong roi). Ghi them success_gt (lech_gt <= 20 mm /
15 do), success_noban (dat va khong cham ban).
Dau ra: <out>/trials.partial.jsonl (checkpoint theo cap mau x gripper) -> trials.csv; <out>/logs/<mau>__<gripper>.npz
(tu the vat + base_link moi khung de dung video).
Dung (PC): C:\\isaacsim\\python.bat tws\\sim_replay.py --assets <...> --sim <sim/replay50> --out <...> [--stages csv]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tws import sim_isaac as SI                       # noqa: E402

METHODS = ("pred", "predw2", "gt", "geo", "itup", "direct", "cgen", "gcn", "human")   # predw2 = cau hinh chinh
# (ours + co tay v2, tu 20/11/2026; tu the o poses_wrist_v2.json, canh thieu tu the cua mot cach thi bo qua cach do)
FORCE = "manh"
PRE_D = (0.08, 0.05, 0.03, 0.0)
S_APPROACH, S_SETTLE = 96, 120
SIGMA = 1.5
TOL = dict(slip_mm=20.0, slip_deg=15.0, gt_mm=20.0, gt_deg=15.0, table_mm=-2.0, push_mm=5.0, drop_mm=60.0)
SPACING = 3.0
FORCE_N = None                                            # --force-n: luc kep co dinh (N)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--sim", required=True, help="thu muc tws.replay_export (items/, traj/, poses.json, names.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default=None, help="thu muc co calib_<g>.json / calib_force_<g>.json (mac dinh = out)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--grippers", default="2f85,hande,2f140")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--stages", default=None, help="csv file,gripper: chi chay cac cap nay")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu-physx", action="store_true", default=True)
    ap.add_argument("--gui", action="store_true", help="mo cua so Isaac de xem truc tiep (ve 30 Hz, giu cua so khi xong)")
    ap.add_argument("--slow", type=float, default=2.0, help="--gui: cham hon thoi gian thuc bao nhieu lan")
    ap.add_argument("--spacing", type=float, default=SPACING, help="khoang cach cac moi truong (m)")
    ap.add_argument("--mass", type=float, default=None, help="doi khoi luong vat (kg); quan tinh nhan theo ti le")
    ap.add_argument("--force-n", type=float, default=None, help="luc kep muc tieu co dinh (N) thay cho 20 mg")
    return ap.parse_args()


# ------------------------------------------------------------------ hinh hoc quy dao
def quat_seq(R: np.ndarray) -> np.ndarray:
    q = np.array([SI.mat_to_quat(r) for r in R])
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q


def smooth(T: np.ndarray, sig: float) -> np.ndarray:
    """Lam min Gauss (sigma khung) vi tri + quaternion (cung dau, chuan hoa); bien: chuan hoa trong so."""
    if sig <= 0 or len(T) < 3:
        return T.copy()
    n = len(T)
    r = int(np.ceil(3 * sig))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    P, Q = T[:, :3, 3], quat_seq(T[:, :3, :3])
    out = T.copy()
    for i in range(n):
        lo, hi = max(0, i - r), min(n, i + r + 1)
        w = k[lo - i + r:hi - i + r]
        out[i, :3, 3] = (w[:, None] * P[lo:hi]).sum(0) / w.sum()
        q = (w[:, None] * Q[lo:hi]).sum(0)
        out[i, :3, :3] = SI.quat_to_mat(q / np.linalg.norm(q))
    return out


def slerp_T(Ta: np.ndarray, Tb: np.ndarray, s: float) -> np.ndarray:
    qa, qb = SI.mat_to_quat(Ta[:3, :3]), SI.mat_to_quat(Tb[:3, :3])
    if qa @ qb < 0:
        qb = -qb
    d = float(np.clip(qa @ qb, -1, 1))
    th = np.arccos(d)
    q = qa if th < 1e-6 else (np.sin((1 - s) * th) * qa + np.sin(s * th) * qb) / np.sin(th)
    T = np.eye(4)
    T[:3, :3] = SI.quat_to_mat(q / np.linalg.norm(q))
    T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
    return T


def pose_T(p, q) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = SI.quat_to_mat(q), p
    return T


def dev(Ta: np.ndarray, Tb: np.ndarray, c: np.ndarray) -> tuple[float, float]:
    """lech (mm tai diem c cua vat, do) giua hai tu the vat."""
    pa, pb = Ta[:3, :3] @ c + Ta[:3, 3], Tb[:3, :3] @ c + Tb[:3, 3]
    return float(np.linalg.norm(pa - pb) * 1e3), SI.rot_angle_deg(Ta[:3, :3].T @ Tb[:3, :3])


# ------------------------------------------------------------------ canh
class RTrial:
    def __init__(self, k, name, gname, meth, info, T_g):
        self.k, self.name, self.meth, self.info, self.T_g = k, name, meth, info, T_g
        self.origin = np.array([(k % 3) * SPACING, (k // 3) * SPACING, 0.0])
        self.row = dict(file=name, gripper=gname, method=meth, force=FORCE,
                        **{f"an_{x}": info.get(x) for x in ("found", "feas", "nstar", "dh")})
        self.alive = True

    def W(self, T):                                     # he mau -> the gioi (goc moi truong)
        X = T.copy()
        X[:3, 3] += self.origin
        return X


def add_table(U, st, path: str, c: np.ndarray, zt: float, mat):
    cube = U.UsdGeom.Cube.Define(st, path)
    cube.CreateSizeAttr(1.0)
    x = U.UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(U.Gf.Vec3d(float(c[0]), float(c[1]), float(zt) - 0.02))
    x.AddScaleOp().Set(U.Gf.Vec3f(1.2, 1.2, 0.04))
    U.UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    U.PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim()).CreateContactOffsetAttr(0.002)
    U.UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, U.UsdShade.Tokens.weakerThanDescendants, "physics")
    return cube.GetPrim()


def link_points(U, st, root: str) -> dict:
    """{duong dan khau: diem va cham (he khau)} de kiem gripper - ban moi khung."""
    out = {}
    for p in U.Usd.PrimRange(st.GetPrimAtPath(root), U.Usd.TraverseInstanceProxies()):
        if p.HasAPI(U.UsdPhysics.RigidBodyAPI):
            P = SI.collision_points(U, st, str(p.GetPath()))
            if len(P):
                out[str(p.GetPath())] = P[:: max(1, len(P) // 200)]
    return out


def mount_gripper(U, st, env: str, root: str, T_world: np.ndarray):
    """Doi root_joint (gan base_link vao the gioi) sang gan vao de kinematic <env>/mount dat tai T_world (= base_link)."""
    mp = f"{env}/mount"
    mx = U.UsdGeom.Xform.Define(st, mp)
    SI.set_pose(U, mx.GetPrim(), np.linalg.inv(SI.world_of(U, st, env)) @ T_world)
    rb = U.UsdPhysics.RigidBodyAPI.Apply(mx.GetPrim())
    rb.CreateKinematicEnabledAttr(True)
    U.UsdPhysics.MassAPI.Apply(mx.GetPrim()).CreateMassAttr(1.0)
    j = U.UsdPhysics.Joint(SI.find_root_joint(U, st, root))
    j.GetBody0Rel().SetTargets([U.Sdf.Path(mp)])
    j.CreateExcludeFromArticulationAttr(True)             # PhysX: khau kinematic khong duoc nam trong articulation
    p1 = j.GetLocalPos1Attr().Get() or U.Gf.Vec3f(0, 0, 0)
    r1 = j.GetLocalRot1Attr().Get() or U.Gf.Quatf(1, 0, 0, 0)
    j.CreateLocalPos0Attr().Set(U.Gf.Vec3f(p1))
    j.CreateLocalRot0Attr().Set(U.Gf.Quatf(r1))
    for p in U.Usd.PrimRange(st.GetPrimAtPath(root), U.Usd.TraverseInstanceProxies()):
        if p.HasAPI(U.UsdPhysics.RigidBodyAPI) and not p.IsInstanceProxy():
            U.PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
    return mp


EDGES = [(0, 1), (1, 2), (2, 3), (3, 17), (0, 4), (4, 5), (5, 6), (6, 18), (0, 7), (7, 8), (8, 9), (9, 20), (0, 10),
         (10, 11), (11, 12), (12, 19), (0, 13), (13, 14), (14, 15), (15, 16)]


def gui_scene(sim, st, trials, c_g, z):
    """--gui: bo xuong tay nguoi (cam) moi moi truong + den + dat camera viewport nhin ca cac moi truong."""
    U = sim.U
    from pxr import UsdLux, Vt
    for t in trials:
        pj = U.UsdGeom.Points.Define(st, f"{t.env}/hand_joints")
        pj.CreateWidthsAttr(Vt.FloatArray([0.009] * 21))
        pj.CreateDisplayColorAttr([U.Gf.Vec3f(1.0, 0.55, 0.1)])
        bc = U.UsdGeom.BasisCurves.Define(st, f"{t.env}/hand_bones")
        bc.CreateTypeAttr("linear")
        bc.CreateCurveVertexCountsAttr(Vt.IntArray([2] * len(EDGES)))
        bc.CreateWidthsAttr(Vt.FloatArray([0.004] * (2 * len(EDGES))))
        bc.CreateDisplayColorAttr([U.Gf.Vec3f(1.0, 0.55, 0.1)])
        t.hj, t.hb = pj, bc
    if not st.GetPrimAtPath("/World/dome"):
        UsdLux.DomeLight.Define(st, "/World/dome").CreateIntensityAttr(350)
        dl = UsdLux.DistantLight.Define(st, "/World/sun")
        dl.CreateIntensityAttr(1200)
        U.UsdGeom.Xformable(dl).AddRotateXYZOp().Set(U.Gf.Vec3f(-45, 0, 35))
    org = np.array([t.origin for t in trials])
    at = org.mean(0) + c_g + np.array([0, 0, 0.12])
    span = float(np.ptp(org[:, 0])) + 0.6
    eye = at + np.array([0.25 * span, -1.25 * span, 0.7 * span])
    try:
        from isaacsim.core.rendering_manager import ViewportManager
        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=eye.tolist(), target=at.tolist())
    except Exception as e:                                # noqa: BLE001
        print("khong dat duoc camera viewport:", e, flush=True)


def gui_hand(sim, live, tr, Os, fr):
    """Bo xuong tay nguoi gan theo VI TRI TUONG DOI tay - vat trong demo (vat trong mo phong lam goc)."""
    from pxr import Vt
    fr = min(fr, len(tr["joints"]) - 1)
    O0 = tr["obj_T"][0].astype(np.float64)
    Dgt = tr["obj_T"][fr].astype(np.float64) @ np.linalg.inv(O0)
    for i, t in enumerate(live):
        if not hasattr(t, "hj"):
            continue
        X = Os[i].copy()
        X[:3, 3] -= t.origin
        A = X @ np.linalg.inv(Dgt)
        J = tr["joints"][fr].astype(np.float64) @ A[:3, :3].T + A[:3, 3]
        t.hj.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(J, np.float32)))
        t.hb.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(
            np.concatenate([J[[u, w]] for u, w in EDGES]), np.float32)))


def run_scene(sim, name: str, z: dict, tr: dict, gname: str, cal: dict, cf: dict, cands: list, rows: list, logs: dict):
    U, g = sim.U, SI.GRIPPERS[gname]
    st = sim.new_stage()
    sc = U.UsdPhysics.Scene(st.GetPrimAtPath("/physicsScene"))
    sc.CreateGravityDirectionAttr(U.Gf.Vec3f(0, 0, -1))
    sc.GetGravityMagnitudeAttr().Set(SI.G)
    mat = SI.object_material(U, st)
    ig = int(tr["i_g"])
    Dg = tr["obj_T"][ig].astype(np.float64) @ np.linalg.inv(tr["obj_T"][0].astype(np.float64))
    hv = z["hull_v"].astype(np.float64) @ Dg[:3, :3].T + Dg[:3, 3]
    zt = float(hv[:, 2].min())
    c_g = Dg[:3, :3] @ np.asarray(z["com"], float) + Dg[:3, 3]
    trials = []
    for meth, info in cands:
        T_g, why = SI.base_pose(cal, info["pose"])
        T_g = None if T_g is None else Dg @ T_g
        t = RTrial(len(trials), name, gname, meth, info, T_g)
        if T_g is None:
            t.row.update(placed=0, fail=why)
            rows.append(t.row)
            continue
        trials.append(t)
    if not trials:
        return
    for t in trials:
        env = f"/World/envs/env_{t.k:02d}"
        U.UsdGeom.Xform.Define(st, env)
        SI.set_pose(U, st.GetPrimAtPath(env), pose_T(t.origin, [1, 0, 0, 0]))
        t.env, t.obj = env, f"{env}/obj"
        t.table = add_table(U, st, f"{env}/table", c_g, zt, mat)
        SI.add_object(U, st, t.obj, z, mat, kinematic=True)
        SI.set_pose(U, st.GetPrimAtPath(t.obj), Dg)
        t.gpath = f"{env}/grip"
        t.root = SI.add_gripper(U, st, sim.assets, g, t.gpath)
    sim.app.update()
    for t in trials:
        SI.place_gripper(U, st, t.gpath, t.root, t.W(t.T_g))
        SI.set_drive(U, st, t.root, g, max_force=None)
        SI.bind_pad_material(U, st, t.root)
    if getattr(sim, "gui", False):
        gui_scene(sim, st, trials, c_g, z)
    sim.app.update()
    # A1: xuyen ban (gripper MO tai tu the) ; chon khoang lui tiep can lon nhat khong xuyen ban
    for t in trials:
        t.lpts = link_points(U, st, t.root)
        P = SI.gripper_points(U, st, t.root)
        low = (P[:, 2].min() - zt) * 1e3
        t.row["gripper_low_mm"] = round(float(low), 2)
        if low < -2.0:
            t.alive = False
            t.row.update(placed=0, fail="xuyen_ban")
            continue
        ez = t.T_g[:3, 2]
        for d in PRE_D:
            if (P[:, 2] - d * ez[2]).min() - zt > -0.002:
                break
        t.pre_d = d
        t.row["pre_d_m"] = d
    # A2: va cham voi vat tai tu the (vat dong hoc)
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
        if t.alive and t.k in hit:
            t.alive = False
            t.row.update(placed=0, fail="va_cham", pen_mm=round(hit[t.k] * 1e3, 2))
    live = [t for t in trials if t.alive]
    for t in trials:
        if not t.alive:
            st.GetPrimAtPath(t.env).SetActive(False)
            rows.append(t.row)
    if not live:
        return
    # B-D: lui ve tu the tiep can, gan de kinematic, vat dong luc, loc va cham gripper - ban
    for t in live:
        t.row["placed"] = 1
        T_pre = t.T_g.copy()
        T_pre[:3, 3] -= t.pre_d * t.T_g[:3, 2]
        SI.place_gripper(U, st, t.gpath, t.root, t.W(T_pre))
        t.mount = mount_gripper(U, st, t.env, t.root, t.W(T_pre))
        t.T_pre = T_pre
        U.UsdPhysics.RigidBodyAPI(st.GetPrimAtPath(t.obj)).GetKinematicEnabledAttr().Set(False)
        U.UsdPhysics.FilteredPairsAPI.Apply(t.table).CreateFilteredPairsRel().AddTarget(U.Sdf.Path(t.root))
        F = FORCE_N if FORCE_N else SI.FORCES[FORCE] * float(z["mass"]) * SI.G
        t.F_target = F
        t.max_force, t.F_eff = SI.max_force_for(cf, float(t.info["pose"][9]), F)
        t.row.update(F_target=round(F, 2), F_eff_pred=round(t.F_eff, 2))
        SI.set_drive(U, st, t.root, g, max_force=t.max_force)
    sim.app.update()
    sim.play()
    simulate(sim, z, tr, g, live, logs, zt)
    if getattr(sim, "gui", False):                      # giu trang thai cuoi de nguoi dung xem, toi khi dong cua so
        print("XONG mo phong; dong cua so Isaac de thoat", flush=True)
        while sim.app.is_running():
            sim.app.update()
        rows += [t.row for t in live]
        return
    sim.tl.stop()
    sim.app.update()
    rows += [t.row for t in live]


def simulate(sim, z: dict, tr: dict, g: dict, live: list, logs: dict, zt: float):
    import warp as wp
    U = sim.U
    n = len(live)
    arts = sim.Articulation([t.root for t in live])
    j = list(arts.dof_names).index(g["joint"])
    objs = sim.RigidPrim([t.obj for t in live])
    bases = sim.RigidPrim([f"{t.root}/base_link" for t in live])
    mounts = sim.RigidPrim([t.mount for t in live])
    view = mounts._physics_rigid_body_view                                  # noqa: SLF001
    idx = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device="cpu")
    links = sorted({p for t in live for p in t.lpts})
    lk = {p: i for i, p in enumerate(links)}
    lprim = sim.RigidPrim(links)
    com = np.asarray(z["com"], float)

    def set_mount(Ts):
        data = np.zeros((n, 7), np.float32)
        for i, T in enumerate(Ts):
            q = SI.mat_to_quat(T[:3, :3])
            data[i, :3], data[i, 3:6], data[i, 6] = T[:3, 3], q[1:], q[0]
        view.set_kinematic_targets(wp.array(data, dtype=wp.float32, device="cpu"), idx)

    def poses(prim):
        p, o = prim.get_world_poses()
        p, o = np.asarray(p.numpy(), float), np.asarray(o.numpy(), float)
        return [pose_T(p[i], o[i]) for i in range(len(p))]

    def table_clear():
        Ls = poses(lprim)
        out = []
        for t in live:
            lo = np.inf
            for p, P in t.lpts.items():
                M = Ls[lk[p]]
                lo = min(lo, float((P @ M[:3, :3].T + M[:3, 3])[:, 2].min()))
            out.append((lo - zt) * 1e3)
        return np.array(out)

    def side_forces():
        f = np.zeros((n, 2))
        for a0, a1, c0, c1, pts in sim.contacts():
            for i, t in enumerate(live):
                if a0.startswith(t.obj) or a1.startswith(t.obj):
                    other = a1 if a0.startswith(t.obj) else a0
                    fn = sum(abs(float(np.dot(p[2], p[1]))) for p in pts) / SI.DT
                    for s, side in enumerate(("left", "right")):
                        if other.startswith(f"{t.root}/{side}_"):
                            f[i, s] += fn
        return f

    open_q = np.zeros((n, 1))
    close_q = np.full((n, 1), g["lim"] + (0.6 if g["kind"] == "angular" else 0.02))
    arts.set_dof_position_targets(open_q, dof_indices=[j])
    V = dict(O=[], L=[], ph=[], S=[])                           # ghi de dung video (30 Hz, chi doc tu the)

    Bstart = None

    def vsnap(ph, slip=None):
        nonlocal Bstart
        Bv = poses(bases)
        if Bstart is None:
            Bstart = [B[:3, 3].copy() for B in Bv]
        for i, t in enumerate(live):                     # gripper tu no (NaN / van > 3 m): loi mo phong, khong phai grasp
            if not np.isfinite(Bv[i]).all() or np.linalg.norm(Bv[i][:3, 3] - Bstart[i]) > 3.0:
                t.row["sim_loi"] = 1
        V["O"].append(np.array(poses(objs), np.float32))
        V["L"].append(np.array(poses(lprim), np.float32))
        V["ph"].append(ph)
        V["S"].append(np.full((n, 2), np.nan, np.float32) if slip is None else np.asarray(slip, np.float32))

    W0 = [t.W(t.T_pre) for t in live]
    set_mount(W0)
    Oi = poses(objs)
    for k in range(S_SETTLE):                                   # vat lang tren ban, gripper mo dung yen
        set_mount(W0)
        sim.step1()
        if k % 8 == 7:
            vsnap(0)
    O0 = poses(objs)
    for i, t in enumerate(live):
        t.row["settle_mm"], t.row["settle_deg"] = [round(x, 2) for x in dev(Oi[i], O0[i], com)]
    # B: tiep can thang
    for k in range(1, S_APPROACH + 1):
        s = k / S_APPROACH
        set_mount([slerp_T(t.W(t.T_pre), t.W(t.T_g), s) for t in live])
        sim.step1()
        if k % 8 == 0:
            vsnap(1)
    O1 = poses(objs)
    clr = table_clear()
    for i, t in enumerate(live):
        t.row["push_mm"], t.row["push_deg"] = [round(x, 2) for x in dev(O0[i], O1[i], com)]
        t.row["table_appr_mm"] = round(float(clr[i]), 2)
    # C: khep
    Wg = [t.W(t.T_g) for t in live]
    arts.set_dof_position_targets(close_q, dof_indices=[j])
    for k in range(SI.S_CLOSE + 60):
        set_mount(Wg)
        sim.step1()
        if k % 8 == 7:
            vsnap(2)
    acc = np.zeros((n, 2))
    for _ in range(12):
        set_mount(Wg)
        sim.step1()
        acc += side_forces()
    Fm = acc / 12
    for i, t in enumerate(live):
        t.row.update(F_left=round(float(Fm[i, 0]), 2), F_right=round(float(Fm[i, 1]), 2))
        if min(Fm[i]) < 0.3 * t.F_target:
            t.alive = False
            t.row["fail"] = "khong_kep"
    # D: phat lai co tay tu t_g
    fps = float(tr["fps"])
    sub = int(round(1.0 / (fps * SI.DT)))
    Wr = smooth(tr["wrist_T"].astype(np.float64), SIGMA)
    ig = int(tr["i_g"])
    nfr = len(Wr)
    rel = [Wr[f] @ np.linalg.inv(Wr[ig]) for f in range(nfr)]
    Gg = tr["obj_T"][ig].astype(np.float64)
    Bs, Os = poses(bases), poses(objs)
    if getattr(sim, "gui", False):
        gui_hand(sim, live, tr, Os, ig)
    R0 = [np.linalg.inv(Bs[i]) @ Os[i] for i in range(n)]               # vat trong he base_link luc bat dau
    Oc = []                                                              # vat luc bat dau (he mau)
    for i, t in enumerate(live):
        X = Os[i].copy()
        X[:3, 3] -= t.origin
        Oc.append(X)
    smax = np.zeros((n, 2))
    gmax = np.zeros((n, 2))
    tmin = np.full(n, np.inf)
    t_fail = np.full(n, np.nan)
    lift_ok = np.zeros(n, bool)
    logO = np.zeros((nfr - ig, n, 4, 4), np.float32)
    logB = np.zeros((nfr - ig, n, 4, 4), np.float32)
    vmax = np.zeros((n, 2))
    prev = [Wg[i] for i in range(n)]
    for f in range(ig, nfr - 1):
        for s in range(sub):
            a = (s + 1) / sub
            Rf = slerp_T(rel[f], rel[f + 1], a)
            tg = [t.W(Rf @ t.T_g) for t in live]
            for i in range(n):
                dv = np.linalg.norm(tg[i][:3, 3] - prev[i][:3, 3]) / SI.DT
                dw = np.radians(SI.rot_angle_deg(prev[i][:3, :3].T @ tg[i][:3, :3])) / SI.DT
                vmax[i] = np.maximum(vmax[i], (dv, dw))
            prev = tg
            set_mount(tg)
            sim.step1()
        Bs, Os = poses(bases), poses(objs)
        if getattr(sim, "gui", False):
            gui_hand(sim, live, tr, Os, f + 1)
        clr = table_clear()
        Gt = tr["obj_T"][f + 1].astype(np.float64) @ np.linalg.inv(Gg)    # chuyen dong GT cua vat tu t_g (he mau)
        vsl = np.full((n, 2), np.nan)
        for i, t in enumerate(live):
            Os_loc = Os[i].copy()
            Os_loc[:3, 3] -= t.origin
            sm = dev(Bs[i] @ R0[i], Os[i], com)
            gm = dev(Gt @ Oc[i], Os_loc, com)
            vsl[i] = sm
            logO[f + 1 - ig, i], logB[f + 1 - ig, i] = Os[i], Bs[i]
            if not t.alive:
                continue
            smax[i] = np.maximum(smax[i], sm)
            gmax[i] = np.maximum(gmax[i], gm)
            tmin[i] = min(tmin[i], clr[i])
            lift_ok[i] |= (Os_loc[:3, :3] @ com + Os_loc[:3, 3])[2] - (Oc[i][:3, :3] @ com + Oc[i][:3, 3])[2] > 0.01
            if np.isnan(t_fail[i]) and (sm[0] > TOL["slip_mm"] or sm[1] > TOL["slip_deg"]):
                t_fail[i] = (f + 1 - ig) / fps
            if sm[0] > TOL["drop_mm"]:
                t.alive = False
                t.row["fail"] = "roi"
        vsnap(3, vsl)
    dur = (nfr - 1 - ig) / fps
    for i, t in enumerate(live):
        r = t.row
        r.update(replay_s=round(dur, 2), slip_mm=round(float(smax[i, 0]), 2), slip_deg=round(float(smax[i, 1]), 2),
                 gt_mm=round(float(gmax[i, 0]), 2), gt_deg=round(float(gmax[i, 1]), 2),
                 table_min_mm=round(float(tmin[i]), 2) if np.isfinite(tmin[i]) else None,
                 t_fail_s=None if np.isnan(t_fail[i]) else round(float(t_fail[i]), 3),
                 v_max=round(float(vmax[i, 0]), 3), w_max=round(float(vmax[i, 1]), 3), lifted=int(lift_ok[i]))
        r.setdefault("fail", "")
        if r["fail"] == "" and np.isfinite(t_fail[i]):
            r["fail"] = "truot"
        ok = r["fail"] == ""
        r["success"] = int(ok)
        r["success_gt"] = int(ok and gmax[i, 0] <= TOL["gt_mm"] and gmax[i, 1] <= TOL["gt_deg"])
        r["cham_ban"] = int(np.isfinite(tmin[i]) and tmin[i] < TOL["table_mm"] or r.get("table_appr_mm", 0) < TOL["table_mm"])
        r["success_noban"] = int(ok and not r["cham_ban"])
    logs.update(O=logO, B=logB, methods=np.array([t.meth for t in live]), origin=np.array([t.origin for t in live]),
                ig=ig, fps=fps, vO=np.stack(V["O"]), vL=np.stack(V["L"]), vph=np.array(V["ph"], np.int8),
                vS=np.stack(V["S"]), vlinks=np.array(links), venv=np.array([[t.k for t in live].index(int(p.split("env_")[1][:2]))
                                                                           if int(p.split("env_")[1][:2]) in [t.k for t in live]
                                                                           else -1 for p in links]),
                vfail=np.array([t.row.get("fail", "") for t in live]))


def main():
    a = parse()
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    cdir = Path(a.calib) if a.calib else out
    sim_dir = Path(a.sim)
    names = (sim_dir / "names.txt").read_text(encoding="utf8").split()
    names = names[:a.limit] if a.limit else names
    poses = SI.load_poses(sim_dir)
    for fw in sorted(sim_dir.glob("poses_wrist*.json")) + sorted(sim_dir.glob("poses_aff*.json")):
        # cach co rang buoc co tay / truc kep (tws.replay_wrist), ban do affordance OpenAD / AffNet / VRB (tws.replay_aff)
        for n, d in json.loads(fw.read_text(encoding="utf8")).items():
            poses.setdefault(n, {}).update({k: v for k, v in d.items() if not k.startswith("_")})
    grippers, methods = a.grippers.split(","), a.methods.split(",")
    stages = None
    if a.stages:
        import csv as _csv
        with open(a.stages, encoding="utf8") as fs:
            stages = {(r["file"], r["gripper"]) for r in _csv.DictReader(fs)}
    global SPACING, FORCE_N
    SPACING = a.spacing
    FORCE_N = a.force_n
    sim = SI.Sim(a)
    sim.gui = a.gui
    if a.gui:                                             # moi 8 buoc vat ly (30 Hz): ve hinh + giu nhip cham
        import time as _t
        _step, _n, _t0 = sim.step1, [0], [_t.perf_counter()]

        def step_gui():
            _step()
            _n[0] += 1
            if _n[0] % 8 == 0:
                sim.app.update()
                dt = 8 * SI.DT * a.slow - (_t.perf_counter() - _t0[0])
                if dt > 0:
                    _t.sleep(dt)
                _t0[0] = _t.perf_counter()
        sim.step1 = step_gui
        import carb as _carb
        _cs, _play = _carb.settings.get_settings(), sim.play

        def play_gui():                                   # nhu che do nen: app.update trong play() co buoc vat ly
            _cs.set_bool("/app/player/playSimulations", True)   # (khoi tao view vat ly), sau do chi ve hinh
            _play()
            _cs.set_bool("/app/player/playSimulations", False)
        sim.play = play_gui
        for _ in range(60):
            sim.app.update()
    try:
        cal = {gn: json.loads((cdir / f"calib_{gn}.json").read_text()) for gn in grippers}
        cfs = {gn: json.loads((cdir / f"calib_force_{gn}.json").read_text()) for gn in grippers}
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
            if a.mass:                                    # vat dac deu: quan tinh ti le voi khoi luong
                z["inertia"] = z["inertia"] * (a.mass / float(z["mass"]))
                z["mass"] = np.float64(a.mass)
            tr = dict(np.load(sim_dir / "traj" / f"{name}.npz", allow_pickle=False))
            for gname in grippers:
                if (name, gname) in done or (stages is not None and (name, gname) not in stages):
                    continue
                t0 = time.time()
                cands, rows = [], []
                for meth in methods:
                    r = poses.get(name, {}).get(meth, {}).get(gname)
                    if not r:
                        continue
                    if r.get("found") == 1 and r.get("pose"):
                        cands.append((meth, r))
                    else:
                        rows.append(dict(file=name, gripper=gname, method=meth, force=FORCE, placed=0,
                                         fail="khong_co_tu_the", an_found=r.get("found")))
                logs = {}
                run_scene(sim, name, z, tr, gname, cal[gname], cfs[gname], cands, rows, logs)
                if logs:
                    np.savez_compressed(out / "logs" / f"{name}__{gname}.npz", **logs)
                for r in rows:
                    r["gripper"] = gname
                    r.setdefault("success", 0)
                    fp.write(json.dumps(r, default=float) + "\n")
                fp.flush()
                os.fsync(fp.fileno())
                ok = sum(r.get("success", 0) for r in rows)
                print(f"  [{ni + 1}/{len(names)}] {name} {gname}: {len(cands)} cach, giu duoc {ok}, "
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
    except Exception:                                     # Isaac tat nhanh se nuot traceback -> in truoc khi dong
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        sim.app.close()


if __name__ == "__main__":
    main()
