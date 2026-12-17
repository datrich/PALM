"""Bước 2b (Isaac): quay lại demo tay người bằng MỘT camera demo riêng cho DITTO, lệch 20° so với camera live.

Vì sao: các camera rig4 lệch camera live 44–102° về trục nhìn, quá lớn cho warp LoFTR. Bài DITTO quay demo và chạy robot
bằng cùng một ZED2i trên đế di động, đế đứng chỗ khác nên góc nhìn chỉ lệch đôi chút. Vì vậy camera demo là camera
RIÊNG, lệch 20°, lưu TÁCH khỏi rig4 (rig4, DD và PALM không đổi gì), lưu trong repo này.

Đặt camera demo (hình học, trước khi render; GT tay / vật CHỈ để đặt camera, không vào mô hình):
  * Hướng nhìn: hướng nhìn của camera live (live/cam.json, bước 2) xoay quanh trục đứng một góc ±Δa, giữ góc nhìn xuống, với Δa
    giải sao cho trục quang hai camera lệch ĐÚNG --angle độ (20°; nhìn xuống 45° -> Δa = 28,4°). Giống đế di động đứng chỗ khác,
    cột camera cùng độ cao.
  * Vị trí, hai loại ứng viên mỗi phía ±:
      (a) xoay camera live quanh điểm nó nhìn (live/cam.json target), giữ khoảng cách;
      (b) nhìn vào tâm hộp bao vùng demo (tay ở khung thấy tay + tâm vật chính mọi khung), khoảng cách từ khoảng cách live
          tới 2 m, bước 5 cm.
    Bắt buộc: tâm vật chính và mọi vật tay chạm ở KHUNG 0 nằm trong ảnh (lề 40 px), vì DITTO lấy mask vật và warp LoFTR ở
    khung 0. Điểm thấy demo = tỉ lệ khung (thấy tay) mà >= 95 % đỉnh tay và tâm vật chính nằm trong ảnh (lề 8 px), như
    in_view_score của script rig4. Ngưỡng τ = min(0,95, điểm của camera rig4 tốt nhất): camera demo phải thấy demo ít nhất như camera rig4
    tốt nhất. Chọn ứng viên đạt τ có vị trí GẦN camera live nhất (hoà: điểm cao hơn); không ứng viên nào đạt -> điểm cao nhất.
  * Nội tham, ảnh, cảnh, tay, ánh sáng, màu vật: y hệt lúc quay rig4 (bản chép phần dựng cảnh của
    ~/hocap_ws_sim/scripts/06b_render_rig4.py, ~/hot3d_ws_sim/scripts/09b_render_rig4.py, ~/arena_ws_sim/scripts/03b_render_rig4.py;
    repo này không import chúng). Demo 15 Hz nội suy lên 30 Hz như rig4 (khung 2i = bước demo i).

Ra work/<env>/<task>/ditto_cam/ (KHÔNG đụng dữ liệu env hay rig4):
  cams.json              K, W, H, n, fps, cams = [{name: ditto_demo, T_world_cam, T_robot_cam}] (OpenCV, frame đế robot),
                         obj_pixels [n, 1], placement (cách đặt, góc so với live và từng camera rig4, ứng viên), live_T_robot_cam
  cam0/rgb/%05d.jpg (q95), cam0/depth/%05d.png (uint16 mm, 0 = không có), cam0/mask/%05d.png (0 nền, 1 vật chính, 2/3 tay,
  7.. vật khác; CHỈ để kiểm), DONE, preview.jpg (camera demo khung 0 | camera live), demo_cam.mp4
  --check_rig k : render thêm camera rig4 cam{k} và so với ảnh rig4 đã có (kiểm cảnh render giống hệt lúc quay rig4).

  source env.sh; python scripts/2b_render_demo_cam.py --env hocap --task hocap_0000_G18_3 [--angle 20] [--check_rig 1]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--env", required=True, choices=["arena", "hocap", "hot3d"])
ap.add_argument("--task", required=True)
ap.add_argument("--angle", type=float, default=20.0, help="độ: góc giữa trục quang camera demo và camera live")
ap.add_argument("--max_dist", type=float, default=2.0, help="m: khoảng cách xa nhất của ứng viên (b)")
ap.add_argument("--check_rig", type=int, default=-1, help="render thêm rig4 cam{k} và so với ảnh rig4 đã có")
ap.add_argument("--limit", type=int, default=0, help="chỉ quay n khung đầu (thử)")
ap.add_argument("--no_video", action="store_true")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.enable_cameras = True
args.headless = True
app = AppLauncher(args).app


def stop(msg, code=1):
    print(msg, flush=True); sys.stdout.flush(); os._exit(code)


def _die(*exc):
    import traceback
    traceback.print_exception(*exc); stop("", 1)


sys.excepthook = _die

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils, Vt  # noqa: E402
from scipy.spatial.transform import Rotation as Rot, Slerp  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors.camera import Camera, CameraCfg  # noqa: E402

from dittopalm import envs as E  # noqa: E402

FPS = 30
PHYS_DT = 1 / 120
LABELS = {"target": 1, "hand_left": 2, "hand_right": 3, "other0": 7, "other1": 8, "other2": 9, "other3": 10, "other4": 11,
          "other5": 12, "other6": 13}
tdir = E.data_dir(args.env, args.task)
meta = json.loads((tdir / "meta.json").read_text())
pdir = tdir / "traj_0" / "processed_3d"
RIG = E.cams_json(args.env, args.task)                    # rig4: CHỈ đọc (K, so góc, kiểm)
live_p = E.ditto_dir(args.env, args.task) / "live" / "cam.json"
if not live_p.exists():
    stop(f"[2b] DỪNG: chưa có camera live {live_p} (chạy scripts/2_live_snapshot.py trước)")
LIVE = json.loads(live_p.read_text())
K = np.array(LIVE["K"], float); W, H = int(LIVE["W"]), int(LIVE["H"])
if np.abs(K - np.array(RIG["K"], float)).max() > 0.5:
    stop(f"[2b] DỪNG: K camera live {K.tolist()} khác K rig4 {RIG['K']}")
odir = E.work_dir(args.env, args.task) / "ditto_cam"
is_arena = "background_usd" in meta

bad = set()
for u in ([meta["background_usd"]] if is_arena else []) + [o["usd"] for o in meta["objects"]]:
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(u)
    bad |= {f"{u}: thiếu {p}" for p in unresolved}
    bad |= {f"{u}: trỏ vào /tmp: {p}" for p in [l.realPath for l in layers] + list(assets) if str(p).startswith("/tmp/")}
if bad:
    stop("[2b] DỪNG: asset cảnh bị thiếu:\n  " + "\n  ".join(sorted(bad)[:20]))

# ------------------------------------------------------------------ demo 15 Hz -> 30 Hz (như script rig4)
hot3d = (pdir / "demo_hand_mesh.npz").exists() and not (pdir / "demo_palm_skin.npz").exists()
skin = np.load(pdir / ("demo_hand_mesh.npz" if hot3d else "demo_palm_skin.npz"))
demo_obj = np.load(pdir / "demo_obj_pose.npy")                         # (n_obj, N, 4, 4)
N = demo_obj.shape[1]
t30 = np.arange(2 * N - 1) / 2.0
V15 = skin["vertices"].astype(np.float64)
i0 = np.floor(t30).astype(int); i1 = np.minimum(i0 + 1, N - 1); a = (t30 - i0)[:, None, None]
V30 = (1 - a) * V15[i0] + a * V15[i1]
VIS15 = skin["visible"].astype(bool) if "visible" in skin else np.ones(N, bool)
VIS30 = VIS15[i0] & VIS15[i1]
O30 = np.repeat(np.eye(4)[None, None], len(meta["objects"]), 0).repeat(len(t30), 1)
for j in range(len(meta["objects"])):
    sl = Slerp(np.arange(N), Rot.from_matrix(demo_obj[j, :, :3, :3]))
    O30[j, :, :3, :3] = sl(t30).as_matrix()
    O30[j, :, :3, 3] = (1 - a[:, :, 0]) * demo_obj[j, i0, :3, 3] + a[:, :, 0] * demo_obj[j, i1, :3, 3]
n = len(t30) if not args.limit else min(args.limit, len(t30))
main_i = next(j for j, o in enumerate(meta["objects"]) if o.get("main", o["name"] == meta.get("main_object")))
if n != int(RIG["n"]) and not args.limit:
    stop(f"[2b] DỪNG: số khung 30 Hz {n} khác rig4 ({RIG['n']})")


# ------------------------------------------------------------------ đặt camera demo
def look_R(eye, tgt, up=(0, 0, 1.0)):
    z = np.asarray(tgt, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x) + 1e-9
    return np.stack([x, np.cross(z, x), z], 1)


def axis_deg(Ta, Tb):
    return float(np.degrees(np.arccos(np.clip(Ta[:3, 2] @ Tb[:3, 2], -1, 1))))


fr_vis = np.flatnonzero(VIS30)[::3]
P_view = np.concatenate([V30[fr_vis][:, ::8], O30[main_i, fr_vis, None, :3, 3]], 1)


def in_view_score(Tc):
    """Tỉ lệ khung (thấy tay, mỗi 3 khung) mà >= 95 % đỉnh tay + tâm vật chính nằm trong ảnh (lề 8 px), như rig4."""
    Ti = np.linalg.inv(Tc)
    Q = P_view @ Ti[:3, :3].T + Ti[:3, 3]
    uv = Q[..., :2] / np.maximum(Q[..., 2:], 1e-6) * K[[0, 1], [0, 1]] + K[:2, 2]
    ins = (Q[..., 2] > 0.05) & (uv[..., 0] > 8) & (uv[..., 0] < W - 8) & (uv[..., 1] > 8) & (uv[..., 1] < H - 8)
    return float(((ins[:, :-1].mean(1) >= 0.95) & ins[:, -1]).mean())


idx_touch = [j for j, o in enumerate(meta["objects"]) if j == main_i or o.get("touched")]
P_start = O30[idx_touch, 0, :3, 3]


def start_ok(Tc, m=40):
    """Tâm vật chính + vật tay chạm ở khung 0 nằm trong ảnh (lề m px)."""
    Ti = np.linalg.inv(Tc)
    Q = P_start @ Ti[:3, :3].T + Ti[:3, 3]
    uv = Q[:, :2] / np.maximum(Q[:, 2:], 1e-6) * K[[0, 1], [0, 1]] + K[:2, 2]
    return bool(np.all((Q[:, 2] > 0.05) & (uv[:, 0] > m) & (uv[:, 0] < W - m) & (uv[:, 1] > m) & (uv[:, 1] < H - m)))


T_live = np.array(LIVE["T_robot_cam"], float)
eye_l, d_l, tgt_l = T_live[:3, 3], T_live[:3, 2], np.array(LIVE["target"], float)
dist_l = float(np.linalg.norm(tgt_l - eye_l))
pitch = float(np.arcsin(-d_l[2]))                                       # góc nhìn xuống của trục quang live
cos_da = (np.cos(np.radians(args.angle)) - np.sin(pitch) ** 2) / np.cos(pitch) ** 2
if not -1 <= cos_da <= 1:
    stop(f"[2b] DỪNG: không xoay phương vị được để lệch {args.angle}° khi nhìn xuống {np.degrees(pitch):.1f}°")
da = float(np.degrees(np.arccos(cos_da)))
pts = np.concatenate([V30[VIS30].mean(1), O30[main_i, :, :3, 3]])
c_demo = 0.5 * (pts.min(0) + pts.max(0))                                # tâm hộp bao vùng demo
rig_T = [np.array(c.get("T_robot_cam", c["T_world_cam"]), float) for c in RIG["cams"]]
rig_score = [in_view_score(T) for T in rig_T]
tau = min(0.95, max(rig_score))
cands = []
for s in (+1, -1):
    ar = np.radians(s * da)
    Rz = np.array([[np.cos(ar), -np.sin(ar), 0], [np.sin(ar), np.cos(ar), 0], [0, 0, 1.0]])
    d = Rz @ d_l
    opts = [("xoay quanh điểm nhìn live", tgt_l, dist_l)] + \
           [("nhìn vào tâm vùng demo", c_demo, float(x)) for x in np.arange(dist_l, args.max_dist + 1e-6, 0.05)]
    for kind, c, x in opts:
        e = c - x * d
        T = np.eye(4); T[:3, :3] = look_R(e, e + d); T[:3, 3] = e
        cands.append(dict(side=s, kind=kind, aim=c.round(4).tolist(), dist=round(x, 3), T=T, score=in_view_score(T),
                          start_ok=start_ok(T), move=float(np.linalg.norm(e - eye_l))))
pool = [c for c in cands if c["start_ok"]] or cands
ok = [c for c in pool if c["score"] >= tau - 1e-9]
pick = min(ok, key=lambda c: (round(c["move"], 3), -c["score"])) if ok else max(pool, key=lambda c: (c["score"], -c["move"]))
T_demo = pick["T"]
ang_live = axis_deg(T_demo, T_live)
ang_rig = [axis_deg(T_demo, T) for T in rig_T]
print(f"[2b] {args.env}/{args.task}: live nhìn xuống {np.degrees(pitch):.1f}°, Δphương vị {pick['side'] * da:+.1f}° -> trục quang lệch "
      f"live {ang_live:.1f}°; {pick['kind']}, cách điểm nhìn {pick['dist']:.2f} m, dời {pick['move']:.2f} m so với camera live; "
      f"thấy demo {pick['score']:.2f} (τ {tau:.2f}; live {in_view_score(T_live):.2f}, rig4 {np.round(rig_score, 2).tolist()})"
      + ("" if ok else " CẢNH BÁO: không ứng viên nào đạt τ") + ("" if pick["start_ok"] else " CẢNH BÁO: khung 0 không thấy trọn vật"),
      flush=True)

# ------------------------------------------------------------------ cảnh (như script rig4 của từng env)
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


if is_arena:                                            # 03b_render_rig4.py
    bgp = stage.DefinePrim("/World/background", "Xform")
    bgp.GetReferences().AddReference(meta["background_usd"])
    UsdGeom.Xformable(bgp).AddTransformOp().Set(gf(np.linalg.inv(np.array(meta["T_world_robot"]))))
else:                                                   # 06b / 09b_render_rig4.py
    for i, tb in enumerate(meta["tables_robot"]):
        cx, cy, cz = tb["center"]; sx, sy = tb["size_xy_world"]; qz = tuple(Rot.from_euler("z", tb["yaw"]).as_quat())
        top = sim_utils.CuboidCfg(size=(sx, sy, 0.04), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.58, 0.42), roughness=0.7))
        top.func(f"/World/table{i}", top, translation=(cx, cy, cz - 0.02), orientation=qz)
        h = cz - 0.04 - floor_z
        leg = sim_utils.CuboidCfg(size=(max(0.05, sx - 0.2), max(0.05, sy - 0.2), h),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.3, 0.25)))
        leg.func(f"/World/table{i}_base", leg, translation=(cx, cy, floor_z + h / 2), orientation=qz)
ped = sim_utils.CuboidCfg(size=(0.2, 0.2, -floor_z), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.22)))
ped.func("/World/pedestal", ped, translation=(0, 0, floor_z / 2 - 0.001))


def usd_kinematic(usd):                                 # = arena_scene.usd_fix.is_kinematic (bản chép)
    st_ = Usd.Stage.Open(str(usd))
    return any(pr.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(pr).GetKinematicEnabledAttr().Get() for pr in st_.Traverse())


PALETTE = [(0.9, 0.3, 0.3), (0.3, 0.7, 0.95), (0.4, 0.85, 0.45), (0.95, 0.8, 0.2)]
KIN = [usd_kinematic(o["usd"]) for o in meta["objects"]] if is_arena else [False] * len(meta["objects"])
objs, k_other = [], 0
for i, o in enumerate(meta["objects"]):
    M = np.array(o["T_robot_obj_start"])
    lab = "target" if i == main_i else f"other{k_other}"
    k_other += i != main_i
    objs.append(RigidObject(RigidObjectCfg(
        prim_path=f"/World/obj{i}", spawn=sim_utils.UsdFileCfg(usd_path=o["usd"], semantic_tags=[("class", lab)]),
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(M[:3, 3].tolist()), rot=tuple(Rot.from_matrix(M[:3, :3]).as_quat().tolist())))))
    if not is_arena:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/World/obj{i}/mesh"))
        if mesh:
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*o.get("display_color", PALETTE[i % len(PALETTE)]))])


def relabel(root, lab):
    """(03b) Asset RoboLab / HOT3D có sẵn nhãn SemanticsAPI cũ đè nhãn của ta -> xoá rồi gắn lại class = lab."""
    try:
        from isaacsim.core.utils.semantics import add_labels
    except ImportError:
        from isaaclab.sim.utils import add_labels   # type: ignore
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        for a_ in list(p.GetAppliedSchemas()):
            if a_.startswith("SemanticsAPI:") or a_.startswith("SemanticsLabelsAPI:"):
                p.RemoveAppliedSchema(a_)
        for prop in list(p.GetPropertyNames()):
            if prop.startswith("semantic:") or prop.startswith("semantics:"):
                p.RemoveProperty(prop)
    add_labels(stage.GetPrimAtPath(root), labels=[lab], instance_name="class")


if is_arena:
    for i in range(len(meta["objects"])):
        relabel(f"/World/obj{i}", "target" if i == main_i else f"other{i - (i > main_i)}")

pin = sim_utils.PinholeCameraCfg.from_intrinsic_matrix(K.reshape(-1).tolist(), W, H, clipping_range=(0.02, 20.0))
CAMS = {"demo": T_demo}
if args.check_rig >= 0:
    CAMS[f"rig_cam{args.check_rig}"] = rig_T[args.check_rig]
cams = {k: Camera(CameraCfg(prim_path=f"/World/cam_{k}", update_period=0, height=H, width=W, spawn=pin,
                            data_types=["rgb", "distance_to_image_plane", "semantic_segmentation"],
                            colorize_semantic_segmentation=False)) for k in CAMS}

hand_side = meta.get("hand", "right")
hand = UsdGeom.Mesh.Define(stage, "/World/demo_palm_hand")
hand.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V30[0].astype(np.float32)))
hand.CreateFaceVertexCountsAttr([3] * len(skin["triangles"]))
hand.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(skin["triangles"].astype(np.int32).reshape(-1)))
hand.CreateSubdivisionSchemeAttr("none"); hand.CreateDoubleSidedAttr(True)
hand.CreateDisplayColorAttr([Gf.Vec3f(0.72, 0.49, 0.35)])
try:
    from isaacsim.core.utils.semantics import add_labels
    add_labels(hand.GetPrim(), labels=[f"hand_{hand_side}"], instance_name="class")
except Exception:  # noqa: BLE001
    from isaaclab.sim.utils import add_labels as _al   # type: ignore
    _al(hand.GetPrim(), labels=[f"hand_{hand_side}"], instance_name="class")

sim.reset()
dev = sim.device
for k, T in CAMS.items():
    cams[k].set_world_poses(torch.tensor([T[:3, 3]], dtype=torch.float32, device=dev),
                            torch.tensor([Rot.from_matrix(T[:3, :3]).as_quat()], dtype=torch.float32, device=dev), convention="ros")


def _np(x):
    return (x.torch if hasattr(x, "torch") else x)[0].cpu().numpy()


def put_objects(f):
    for ro, j, kin_ in zip(objs, range(len(objs)), KIN):
        M = O30[j, f]
        p = np.r_[M[:3, 3], Rot.from_matrix(M[:3, :3]).as_quat()]
        ro.write_root_pose_to_sim_index(root_pose=torch.tensor([p], dtype=torch.float32, device=dev))
        if not kin_:
            ro.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), dtype=torch.float32, device=dev))


def seg_to_label(cam):
    ids = _np(cam.data.output["semantic_segmentation"]).reshape(H, W).astype(np.int64) & 0xFFFFFFFF
    info = cam.data.info[0] if isinstance(cam.data.info, list) else cam.data.info
    id2 = (info.get("semantic_segmentation") or {}).get("idToLabels", {})
    lab = np.zeros((H, W), np.uint8)
    for key, v in id2.items():
        code = LABELS.get(v.get("class", "") if isinstance(v, dict) else str(v), 0)
        if code:
            r, g, b, a_ = (int(x) for x in key.strip("()").split(","))
            lab[ids == (r | g << 8 | b << 16 | a_ << 24)] = code
    return lab


if odir.exists():
    shutil.rmtree(odir)
for sub in ("rgb", "depth", "mask"):
    (odir / "cam0" / sub).mkdir(parents=True)
vdir = odir / "_frames"
vdir.mkdir()
for _ in range(8):                                     # biên dịch shader / ổn định renderer
    put_objects(0); sim.step(render=True)
t0 = time.time()
obj_px = np.zeros((n, 1), np.int64)
chk = []
rig_src = E.rig_dir(args.env, args.task)
for f in range(n):
    put_objects(f)
    hand.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(V30[f].astype(np.float32)))
    UsdGeom.Imageable(hand.GetPrim()).MakeVisible() if VIS30[f] else UsdGeom.Imageable(hand.GetPrim()).MakeInvisible()
    for _ in range(2):                                 # 2 lần render / khung như rig4 (bớt vệt DLSS)
        sim.step(render=True)
    for o in objs:
        o.update(PHYS_DT)
    cams["demo"].update(dt=PHYS_DT)
    rgb = _np(cams["demo"].data.output["rgb"])[..., :3].astype(np.uint8)
    dep = _np(cams["demo"].data.output["distance_to_image_plane"]).reshape(H, W).astype(np.float64)
    dmm = np.where(np.isfinite(dep) & (dep > 0) & (dep < 65.0), np.round(dep * 1000.0), 0).astype(np.uint16)
    lab = seg_to_label(cams["demo"])
    obj_px[f, 0] = int((lab == 1).sum())
    Image.fromarray(rgb).save(odir / "cam0" / "rgb" / f"{f:05d}.jpg", quality=95)
    Image.fromarray(dmm).save(odir / "cam0" / "depth" / f"{f:05d}.png")
    Image.fromarray(lab).save(odir / "cam0" / "mask" / f"{f:05d}.png")
    if not args.no_video:
        pil = Image.fromarray(rgb)
        ImageDraw.Draw(pil).text((8, 6), f"camera demo DITTO (lệch live {ang_live:.0f}°)  t={f / FPS:4.2f}s", fill=(255, 255, 0), font=E.font())
        pil.save(vdir / f"{f:05d}.jpg", quality=90)
    if args.check_rig >= 0 and f % 10 == 0:
        kc = f"rig_cam{args.check_rig}"
        cams[kc].update(dt=PHYS_DT)
        r2 = _np(cams[kc].data.output["rgb"])[..., :3].astype(np.float32)
        ref = np.asarray(Image.open(rig_src / f"cam{args.check_rig}" / "rgb" / f"{f:05d}.jpg").convert("RGB"), np.float32)
        d2 = _np(cams[kc].data.output["distance_to_image_plane"]).reshape(H, W)
        dref = np.asarray(Image.open(rig_src / f"cam{args.check_rig}" / "depth" / f"{f:05d}.png"), np.float64) / 1000.0
        okd = (dref > 0) & np.isfinite(d2)
        chk.append(dict(frame=f, rgb_mae=float(np.abs(r2 - ref).mean()), depth_mae_mm=float(np.abs(d2[okd] - dref[okd]).mean() * 1000)))
    if f % 30 == 0:
        print(f"  khung {f}/{n} ({time.time() - t0:.0f}s), pixel vật chính {obj_px[f, 0]}", flush=True)

px = obj_px[:, 0]
info = dict(clip=args.task, pas="ditto_cam", W=W, H=H, K=K.tolist(), n=n, fps=FPS, n_demo_15hz=N,
            cams=[dict(name="ditto_demo", T_world_cam=T_demo.tolist(), T_robot_cam=T_demo.tolist())],
            obj_pixels=obj_px.tolist(), sec=round(time.time() - t0, 1),
            live_T_robot_cam=T_live.tolist(),
            placement=dict(angle_target_deg=args.angle, axis_angle_to_live_deg=ang_live, axis_angle_to_rig4_deg=ang_rig,
                           live_pitch_deg=float(np.degrees(pitch)), azimuth_offset_deg=pick["side"] * da, kind=pick["kind"],
                           aim=pick["aim"], dist_m=pick["dist"], move_from_live_m=pick["move"], in_view=pick["score"], tau=tau,
                           in_view_live=in_view_score(T_live), in_view_rig4=rig_score, reached_tau=bool(ok),
                           start_in_view=pick["start_ok"],
                           demo_center=c_demo.round(4).tolist(),
                           candidates=[{k: v for k, v in c.items() if k != "T"} for c in cands]),
            obj_px_median=float(np.median(px)), obj_seen_frac=float((px > 200).mean()),
            check_rig=dict(cam=args.check_rig, frames=chk) if chk else None,
            meta=dict(obj_name=meta["objects"][main_i]["name"], dataset=meta.get("dataset", args.env), hand=hand_side),
            note="world = frame đế robot (mặt bàn z = 0); demo 15 Hz nội suy lên 30 Hz: khung 2i = bước demo i; "
                 "camera demo riêng của DITTO, KHÔNG thuộc rig4 (DD / PALM không dùng)")
(odir / "cams.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
live_rgb = np.asarray(Image.open(live_p.parent / "rgb.png").convert("RGB"))
demo0 = np.asarray(Image.open(odir / "cam0" / "rgb" / "00000.jpg").convert("RGB"))
im = Image.fromarray(np.concatenate([demo0, live_rgb], 1))
dr = ImageDraw.Draw(im)
dr.text((8, 6), f"camera demo DITTO, khung 0 (trục quang lệch live {ang_live:.1f}°)", fill=(255, 255, 0), font=E.font())
dr.text((W + 8, 6), f"camera live (robot HOME): phương vị {LIVE['az_deg']}°, nhìn xuống {LIVE['pitch_deg']}°", fill=(255, 255, 0), font=E.font())
im.save(odir / "preview.jpg", quality=90)
if not args.no_video:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(vdir / "%05d.jpg"),
                    "-c:v", "libvpx-vp9", "-crf", "36", "-b:v", "0", "-row-mt", "1", "-cpu-used", "5", "-pix_fmt", "yuv420p",
                    str(odir / "demo_cam.mp4")], check=True)
shutil.rmtree(vdir, ignore_errors=True)
(odir / "DONE").write_text(time.strftime("%F %T"))
print(f"[2b] {n} khung -> {odir} ({time.time() - t0:.0f}s); pixel vật chính trung vị {np.median(px):.0f}, khung thấy vật (> 200 px) "
      f"{(px > 200).mean():.0%}" + (f"; kiểm rig4 cam{args.check_rig}: RGB MAE TB {np.mean([c['rgb_mae'] for c in chk]):.2f}, "
                                     f"depth MAE TB {np.mean([c['depth_mae_mm'] for c in chk]):.2f} mm" if chk else ""), flush=True)
stop("[2b] xong", 0)
