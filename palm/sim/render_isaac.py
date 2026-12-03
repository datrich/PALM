"""Render 4 camera kieu D435 cho cac doan GT (palm.sim.export_clips) trong Isaac Sim 6.0.1 (RTX), tren PC Windows.

Chay bang python cua Isaac Sim (khong chay chong voi job GPU nang):
  <isaac python> palm/sim/render_isaac.py --data <palm_sim> --clips clips_dev.json --pass A
Luot A = chi vat; luot B = vat + 2 tay MANO GT (an khi khung thieu GT tay). Cung quy dao / anh sang / camera.
Ra <data>/render/<pass>/<clip>/:
  cams.json                  K (OpenCV), T_world_cam (OpenCV: x phai, y xuong, z truoc), W, H, z mat do, seed, anh sang
  cam{k}/rgb/%05d.jpg        q95
  cam{k}/depth/%05d.png      uint16 mm, 0 = khong co (nen)
  cam{k}/mask/%05d.png       uint8: 0 nen, 1 vat, 2 tay trai, 3 tay phai, 4 mat do, 5 cang tay trai, 6 cang tay phai
  DONE                       danh dau xong (thieu -> doan bi ngat, render lai tu dau)
Checkpoint: moi doan doc lap; chay lai cung lenh bo qua doan co DONE.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", required=True)
ap.add_argument("--data", required=True, help="thu muc palm_sim (clips/, meshes/, assets/)")
ap.add_argument("--clips", required=True, help="json danh sach doan (ten file trong --data hoac duong dan)")
ap.add_argument("--pass", dest="pas", choices=["A", "B"], required=True)
ap.add_argument("--W", type=int, default=640)
ap.add_argument("--H", type=int, default=480)
ap.add_argument("--fx", type=float, default=615.0)
ap.add_argument("--rts", type=int, default=1, help="rt_subframes moi khung")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--hand_tex", default="", help="texture tay (UV theo MANO): file, danh sach phay, hoac thu muc *.png/*.jpg;"
                " moi doan chon 1 theo seed; trong = mau da")
ap.add_argument("--hand_uv", default="", help="npz: vt (Nuv,2), ft (1538,3) chi so UV cho tung mat MANO")
ap.add_argument("--rig", default="", help="json rig CO DINH (palm.sim.rig_pi4: T_world_cam OpenCV he rig, table_z); trong ="
                " camera dat theo tung doan (place_cameras, kieu cu)")
ap.add_argument("--rig_offset", default="", help="x,y (m, he rig): vi tri ban dau cua vat tren ban; trong = work_center cua rig")
ap.add_argument("--out_name", default="", help="thu muc ra render/<out_name> (mac dinh = ten luot)")
ap.add_argument("--distractors", type=int, default=0, help="1: dat vat nhieu tinh theo truong distractors cua doan "
                "(palm.sim.place_distractors, pose he rig; can --rig); mask 7, 8, 9 = vat nhieu 0, 1, 2")
a = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": a.W, "height": a.H})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from isaacsim.core.utils.semantics import add_labels  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt  # noqa: E402

enable_extension("omni.kit.asset_converter")
app.update()
import omni.kit.asset_converter as ac  # noqa: E402

S = carb.settings.get_settings()
S.set("/rtx/post/aa/op", 2)                  # FXAA: khong tich luy theo thoi gian (DLSS/TAA de bong khi vat nhay)
S.set("/rtx/post/motionblur/enabled", False)
S.set("/rtx/post/dlss/execMode", 0)
rep.orchestrator.set_capture_on_play(False)

DATA = Path(a.data)
OUT = DATA / "render" / (a.out_name or a.pas)
LOG = OUT / "render_log.jsonl"
HALF_FOV_V = math.atan(a.H / 2 / a.fx)
LABELS = {"object": 1, "hand_left": 2, "hand_right": 3, "support": 4, "arm_left": 5, "arm_right": 6,
          "distractor0": 7, "distractor1": 8, "distractor2": 9}
ARM_LEN, ARM_SEG, ARM_RING = 0.32, 24, 5          # m, cang tay (non thuon tiet dien elip) noi tu co tay
HA = 20.955                                       # mm, khau do ngang (chi can ti le voi tieu cu)
D_MIN, D_MAX = 0.6, 0.9                           # m, khoang cach camera -> tam quy dao


def log(msg):
    print(f"[render {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ tai san
def to_usd(src: Path) -> Path:
    dst = DATA / "assets_usd" / src.parent.name / (src.stem + ".usd")
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)

    async def conv():
        ctx = ac.AssetConverterContext()
        ctx.ignore_materials = False
        ctx.use_meter_as_world_unit = True
        t = ac.get_instance().create_converter_task(str(src), str(dst), None, ctx)
        ok = await t.wait_until_finished()
        return ok, t.get_error_message()

    fut = asyncio.ensure_future(conv())
    while not fut.done():
        app.update()
    ok, err = fut.result()
    if not ok:
        raise RuntimeError(f"chuyen {src} loi: {err}")
    return dst


def mesh_source(meta: dict) -> Path:
    if meta["dataset"] == "hot3d":
        return DATA / "assets" / "hot3d" / meta["mesh"]
    return DATA / "meshes" / meta["mesh"]


def gf(T: np.ndarray) -> Gf.Matrix4d:
    return Gf.Matrix4d(*np.asarray(T, float).T.reshape(-1))


def set_xform(prim, T):
    xf = UsdGeom.Xformable(prim)
    ops = xf.GetOrderedXformOps()
    if len(ops) != 1 or ops[0].GetOpType() != UsdGeom.XformOp.TypeTransform:
        xf.ClearXformOpOrder()
        ops = [xf.AddTransformOp()]
    ops[0].Set(gf(T))


def world_points(prim) -> np.ndarray:
    pts = []
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            P = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
            if len(P):
                M = np.array(cache.GetLocalToWorldTransform(p), float).T      # Gf hang -> cot
                pts.append(P @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def preview_material(stage, path, color=None, tex=None, rough=0.6):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/pbr")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if tex:
        st = UsdShade.Shader.Define(stage, path + "/st")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(stage, path + "/tex")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex))
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def support_texture(rng) -> Path:
    """Anh van go / vai don gian (sinh theo seed) cho mat do."""
    k = int(rng.integers(0, 8))
    p = DATA / "assets" / "support" / f"tex{k}.png"
    if p.exists():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    r = np.random.default_rng(1000 + k)
    base = r.uniform(0.35, 0.8, 3)
    x = np.linspace(0, 1, 512)
    grain = np.sin(2 * np.pi * (x[None, :] * r.uniform(6, 30) + 0.15 * np.sin(2 * np.pi * x[:, None] * r.uniform(1, 4))))
    img = base[None, None] * (0.93 + 0.04 * grain[..., None]) + r.normal(0, 0.02, (512, 512, 3))
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(p)
    return p


FLOOR_DROP = 0.75                                    # m: san duoi mat ban (= support_geom.FLOOR_DROP)


def add_box(stage, path: str, box: dict, Sinv: np.ndarray, mat, uv_m: float = 0.3):
    """Hop (he RIG: center, size, yaw quanh z) -> mesh 6 mat phang trong he canh (p_canh = Sinv p_rig); UV theo met
    (moi uv_m met lap lai texture), nhan 'support' (mask 4)."""
    c = np.asarray(box["center"], float); s = np.asarray(box["size"], float) / 2
    yaw = float(box.get("yaw", 0.0))
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    faces = [((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, -1, 0)), ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
             ((-1, 0, 0), (0, -1, 0), (0, 0, 1)), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1))]
    P, N, UV = [], [], []
    for n_, u_, v_ in faces:
        n_, u_, v_ = np.array(n_, float), np.array(u_, float), np.array(v_, float)
        for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            q = (n_ + a_ * u_ + b_ * v_) * s
            P.append(Rz @ q + c)
            N.append(Rz @ n_)
            UV.append((float(np.dot(q, u_) / uv_m), float(np.dot(q, v_) / uv_m)))
    P = np.array(P) @ Sinv[:3, :3].T + Sinv[:3, 3]
    N = np.array(N) @ Sinv[:3, :3].T
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreateSubdivisionSchemeAttr("none")
    m.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in P])
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr(list(range(24)))
    m.CreateNormalsAttr([Gf.Vec3f(*map(float, n)) for n in N])
    m.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set([Gf.Vec2f(*uv) for uv in UV])
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    add_labels(m.GetPrim(), labels=["support"], instance_name="class")
    return m


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


ARM_FACES = np.array([[r * ARM_SEG + i, r * ARM_SEG + (i + 1) % ARM_SEG, (r + 1) * ARM_SEG + (i + 1) % ARM_SEG]
                      for r in range(ARM_RING - 1) for i in range(ARM_SEG)] +
                     [[r * ARM_SEG + i, (r + 1) * ARM_SEG + (i + 1) % ARM_SEG, (r + 1) * ARM_SEG + i]
                      for r in range(ARM_RING - 1) for i in range(ARM_SEG)] +
                     [[ARM_RING * ARM_SEG, (ARM_RING - 1) * ARM_SEG + (i + 1) % ARM_SEG, (ARM_RING - 1) * ARM_SEG + i]
                      for i in range(ARM_SEG)], np.int32)          # nap dau khuyu


def forearm(j21: np.ndarray) -> np.ndarray:
    """Dinh cang tay (ARM_RING x ARM_SEG + 1, 3) tu 21 khop OpenPose: truc = co tay - khop goc ngon giua; tiet dien elip,
    rong theo huong ngon tro -> ngon ut; bat dau lui 1.5 cm vao long ban tay de khong ho."""
    w, mid, idx, pky = j21[0], j21[9], j21[5], j21[17]
    d = w - mid
    d /= np.linalg.norm(d) + 1e-9
    x = idx - pky
    x -= d * np.dot(x, d)
    x /= np.linalg.norm(x) + 1e-9
    y = np.cross(d, x)
    half_w = max(0.022, 0.45 * np.linalg.norm(idx - pky))
    th = np.linspace(0, 2 * np.pi, ARM_SEG, endpoint=False)
    out = []
    for t in np.linspace(0, 1, ARM_RING):
        c = w + d * (-0.015 + t * ARM_LEN)
        a, b = half_w * (1 + 0.35 * t), 0.7 * half_w * (1 + 0.45 * t)
        out.append(c + np.outer(np.cos(th) * a, x) + np.outer(np.sin(th) * b, y))
    out.append((w + d * (-0.015 + ARM_LEN))[None])                  # tam nap
    return np.concatenate(out)


def skin_rgb(tex: str | None, uv) -> tuple:
    """Mau da trung binh (tuyen tinh) cua texture tai toa do UV cua tay; khong co texture -> mau mac dinh."""
    if not tex or uv is None:
        return (0.80, 0.60, 0.50)
    im = np.asarray(Image.open(tex).convert("RGB"), np.float64) / 255.0
    H, W = im.shape[:2]
    vt = uv["vt"]
    px = im[np.clip(((1 - vt[:, 1]) * (H - 1)).astype(int), 0, H - 1), np.clip((vt[:, 0] * (W - 1)).astype(int), 0, W - 1)]
    return tuple(float(c) for c in np.median(px, 0) ** 2.2)


def hand_textures() -> list:
    if not a.hand_tex:
        return []
    p = Path(a.hand_tex)
    if p.is_dir():
        return sorted(q for q in p.rglob("*") if q.suffix.lower() in (".png", ".jpg", ".jpeg"))
    return [Path(x) for x in a.hand_tex.split(",")]


# ------------------------------------------------------------------ camera
def look_at(eye, target):
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    T = np.eye(4)
    T[:3, :3] = np.stack([r, u, -f], 1)              # truc camera USD: x phai, y len, nhin -z
    T[:3, 3] = eye
    return T


def place_cameras(P: np.ndarray, obj_r: float, rng):
    """4 camera cach nhau 90 do, nang 35 do, nhin tam quy dao. Khoang cach = du de ca quy dao + vat lot khung (du 25 %)
    nhung kep trong [D_MIN, D_MAX] = tam lam viec cua D435 tren ban (rig that co dinh; vat ra khoi mot camera thi
    buoc ghep loai camera do)."""
    c = (P.min(0) + P.max(0)) / 2
    r = float(np.linalg.norm(P - c, axis=1).max()) + obj_r
    d = min(max(D_MIN, 1.25 * r / math.tan(HALF_FOV_V)), D_MAX)
    el = math.radians(35.0)
    az0 = float(rng.uniform(0, 90))
    out = []
    for k in range(4):
        az = math.radians(az0 + 90 * k)
        eye = c + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        out.append(look_at(eye, c))
    return out, c, d


def make_camera(stage, path, T_usd):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(a.fx * HA / a.W)
    cam.CreateHorizontalApertureAttr(HA)
    cam.CreateVerticalApertureAttr(HA * a.H / a.W)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.03, 30.0))
    set_xform(cam.GetPrim(), T_usd)
    return cam


# ------------------------------------------------------------------ mot doan
def render_clip(c: dict):
    z = np.load(DATA / "clips" / f"{c['clip']}.npz", allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    O = z["obj_T"]
    n = len(O)
    if a.limit:
        n = min(n, a.limit)
    if a.rig and c.get("n_rig"):                        # palm.sim.rig_select: cat doan luc vat roi vung nhin
        n = min(n, int(c["n_rig"]))
    seed = int(hashlib.md5(c["clip"].encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    d = OUT / c["clip"]
    if d.exists():
        shutil.rmtree(d)
    usd = to_usd(mesh_source(meta))

    ctx = omni.usd.get_context()
    ctx.new_stage()
    app.update()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    obj = UsdGeom.Xform.Define(stage, "/World/object").GetPrim()
    # tai san tham chieu vao prim CON: xform goc cua tai san (vd scale 0.001 tu glb mm) duoc giu nguyen; pose GT dat o
    # /World/object (dat truc tiep len prim tham chieu se xoa xform goc -> vat to gap 1000 lan, loi da gap 26/11)
    asset = UsdGeom.Xform.Define(stage, "/World/object/asset").GetPrim()
    asset.GetReferences().AddReference(str(usd))
    add_labels(obj, labels=["object"], instance_name="class")
    set_xform(obj, O[0])
    Pw = world_points(obj)
    z_sup = float(Pw[:, 2].min())
    obj_r = float(np.linalg.norm(Pw - Pw.mean(0), axis=1).max())

    sup_mat = preview_material(stage, "/World/mats/support", tex=support_texture(rng), rough=0.7)
    rig2 = bool(a.rig and c.get("table"))               # palm.sim.rig_place: ban huu han + tam do (dung sau khi co S)
    if not rig2:
        # mat do co texture, ngay duoi diem thap nhat cua vat luc dau doan (mat phang lon, kieu cu)
        sup = UsdGeom.Mesh.Define(stage, "/World/support")
        cxy = O[:n, :2, 3].mean(0)
        L = 2.0
        sup.CreatePointsAttr([Gf.Vec3f(float(cxy[0] + sx * L), float(cxy[1] + sy * L), z_sup)
                              for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        sup.CreateFaceVertexCountsAttr([4])
        sup.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        sup.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
        pv = UsdGeom.PrimvarsAPI(sup).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying)
        pv.Set([Gf.Vec2f(0, 0), Gf.Vec2f(6, 0), Gf.Vec2f(6, 6), Gf.Vec2f(0, 6)])
        UsdShade.MaterialBindingAPI.Apply(sup.GetPrim()).Bind(sup_mat)
        add_labels(sup.GetPrim(), labels=["support"], instance_name="class")

    # anh sang (theo seed)
    light = dict(dome=float(rng.uniform(500, 1300)), dist=float(rng.uniform(1500, 3500)),
                 az=float(rng.uniform(0, 360)), el=float(rng.uniform(35, 75)), warm=float(rng.uniform(0.85, 1.0)))
    dome = UsdLux.DomeLight.Define(stage, "/World/dome")
    dome.CreateIntensityAttr(light["dome"])
    dome.CreateColorAttr(Gf.Vec3f(1.0, light["warm"], light["warm"] ** 2))
    dl = UsdLux.DistantLight.Define(stage, "/World/sun")
    dl.CreateIntensityAttr(light["dist"])
    dl.CreateAngleAttr(1.0)
    Rl = Gf.Rotation(Gf.Vec3d(0, 0, 1), light["az"]) * Gf.Rotation(Gf.Vec3d(1, 0, 0), 90 - light["el"])
    q = Rl.GetQuat()
    UsdGeom.Xformable(dl.GetPrim()).AddOrientOp().Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*q.GetImaginary())))

    # tay (luot B)
    hands, tex = {}, None
    if a.pas == "B":
        uv = np.load(a.hand_uv) if a.hand_uv else None
        texs = hand_textures()
        tex = str(texs[int(rng.integers(0, len(texs)))]) if texs else None
        hmat = preview_material(stage, "/World/mats/skin", color=(0.80, 0.60, 0.50), tex=tex, rough=0.55)
        amat = preview_material(stage, "/World/mats/arm", color=skin_rgb(tex, uv), rough=0.6)
        for s in ("left", "right"):
            F = z[f"faces_{s}"]
            m = UsdGeom.Mesh.Define(stage, f"/World/hand_{s}")
            m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
            m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(F.reshape(-1), np.int32)))
            m.CreateSubdivisionSchemeAttr("none")
            m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(z[f"{s}_verts"][0], np.float32)))
            if uv is not None:
                vt, ft = uv["vt"], uv["ft"]
                if s == "left" and "ft_left" in uv:
                    ft = uv["ft_left"]
                st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                          UsdGeom.Tokens.faceVarying)
                st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(vt[ft.reshape(-1)], np.float32)))
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(hmat)
            add_labels(m.GetPrim(), labels=[f"hand_{s}"], instance_name="class")
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertex_normals(z[f"{s}_verts"][0].astype(np.float64), F), np.float32)))
            m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            arm = UsdGeom.Mesh.Define(stage, f"/World/arm_{s}")
            arm.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(ARM_FACES), 3, np.int32)))
            arm.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(ARM_FACES.reshape(-1))))
            arm.CreateSubdivisionSchemeAttr("none")
            arm.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(forearm(z[f"{s}_j21"][0].astype(np.float64)), np.float32)))
            UsdShade.MaterialBindingAPI.Apply(arm.GetPrim()).Bind(amat)
            add_labels(arm.GetPrim(), labels=[f"arm_{s}"], instance_name="class")
            hands[s] = (m, arm, F)

    # camera + annotator
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    rig_info = None
    if a.rig:                                            # rig co dinh: canh tinh tien sang he rig (chi dich, GT giu nguyen)
        R = json.loads(Path(a.rig).read_text())
        off = ([float(v) for v in a.rig_offset.split(",")] if a.rig_offset
               else c.get("rig_offset") or R["work_center"])       # uu tien: dong lenh > theo doan (rig_select) > work_center
        c0 = Pw.mean(0)                                  # tam vat khung 0 (canh)
        t = np.array([off[0] - c0[0], off[1] - c0[1], R["table_z"] - z_sup])   # p_rig = p_canh + t
        S = np.eye(4)
        S[:3, 3] = t
        if c.get("rig_S") is not None:                   # palm.sim.rig_place: xoay quanh z + tinh tien
            S = np.array(c["rig_S"], float)
            off = c.get("rig_xy") or off
        Sinv = np.linalg.inv(S)
        Tus = []
        for rc in R["cams"]:
            Tc = Sinv @ np.array(rc["T_world_cam"], float)   # camera trong he canh
            Tus.append(Tc @ flip)                        # OpenCV -> USD
        center = (Sinv @ np.array([off[0], off[1], R["table_z"], 1.0]))[:3]   # vi tri ban dau cua vat (he canh)
        if rig2:                                         # ban huu han + tam do / be + san (he rig -> he canh)
            add_box(stage, "/World/support_table", c["table"], Sinv, sup_mat)
            for k_, pb in enumerate(c.get("patches", [])):
                add_box(stage, f"/World/support_p{k_}", pb, Sinv, sup_mat)
            wc_ = R["work_center"]
            add_box(stage, "/World/support_floor", dict(center=[wc_[0], wc_[1], R["table_z"] - FLOOR_DROP - 0.01],
                                                        size=[8.0, 8.0, 0.02], yaw=0.0), Sinv,
                    preview_material(stage, "/World/mats/floor", color=(0.35, 0.33, 0.30), rough=0.9), uv_m=1.0)
            z_sup = float(R["table_z"] - S[2, 3])        # mat ban trong he canh (S chi xoay quanh z)
        dist = float(np.mean([np.linalg.norm(T_[:3, 3] - c0) for T_ in Tus]))
        rig_info = dict(rig=str(a.rig), offset=list(off), t_scene_to_rig=S[:3, 3].tolist(), S_scene_to_rig=S.tolist(),
                        cams=[rc["name"] for rc in R["cams"]])
        if rig2:
            rig_info.update(table=c["table"], patches=c.get("patches", []), floor_z_rig=R["table_z"] - FLOOR_DROP)
        if a.distractors:                                # vat nhieu tinh: pose he rig -> he canh (p_canh = Sinv p_rig)
            dl_ = []
            for i, dd in enumerate(c.get("distractors", [])[:3]):
                Tr = Sinv @ np.array(dd["T_rig"], float)
                pr = UsdGeom.Xform.Define(stage, f"/World/distr{i}").GetPrim()
                ch = UsdGeom.Xform.Define(stage, f"/World/distr{i}/asset").GetPrim()
                ch.GetReferences().AddReference(str(to_usd(DATA / "assets" / "hot3d" / f"{dd['id']}.glb")))
                add_labels(pr, labels=[f"distractor{i}"], instance_name="class")
                set_xform(pr, Tr)
                dl_.append(dict(dd, T_world=Tr.tolist(), label=7 + i))
            rig_info["distractors"] = dl_
    else:
        Tus, center, dist = place_cameras(O[:n, :3, 3], obj_r, rng)
    cams, anns, rps = [], [], []
    for k, T in enumerate(Tus):
        cam = make_camera(stage, f"/World/cam{k}", T)
        rp = rep.create.render_product(str(cam.GetPath()), (a.W, a.H))
        dd = {nm: rep.AnnotatorRegistry.get_annotator(nm, init_params={"colorize": False})
              if nm == "semantic_segmentation" else rep.AnnotatorRegistry.get_annotator(nm)
              for nm in ("rgb", "distance_to_image_plane", "semantic_segmentation")}
        for an in dd.values():
            an.attach([rp])
        anns.append(dd)
        rps.append(rp)
        Tw = np.array(UsdGeom.Xformable(cam.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float).T
        cams.append(dict(T_world_cam=(Tw @ flip).tolist(), T_world_cam_usd=Tw.tolist()))
        for sub in ("rgb", "depth", "mask"):
            (d / f"cam{k}" / sub).mkdir(parents=True, exist_ok=True)
    K = [[a.fx, 0.0, (a.W - 1) / 2], [0.0, a.fx, (a.H - 1) / 2], [0.0, 0.0, 1.0]]
    info = dict(clip=c["clip"], pas=a.pas, W=a.W, H=a.H, K=K, cams=cams, z_support=z_sup, center=center.tolist(),
                dist=dist, seed=seed, light=light, n=n, hand_tex=tex if a.pas == "B" else None, obj_radius=obj_r, mesh=str(mesh_source(meta).name),
                usd=str(usd), meta=meta, rig=rig_info)
    for _ in range(4):                                   # bien dich shader / am may
        rep.orchestrator.step(rt_subframes=4, delta_time=0.0)

    t0 = time.time()
    vis = np.zeros((n, 4), np.int32)
    for f in range(n):
        set_xform(obj, O[f])
        for s, (m, arm, F) in hands.items():
            ok = bool(z[f"{s}_ok"][f])
            if ok:
                V = z[f"{s}_verts"][f].astype(np.float64)
                m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(V, np.float32)))
                m.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertex_normals(V, F), np.float32)))
                arm.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(forearm(z[f"{s}_j21"][f].astype(np.float64)), np.float32)))
                UsdGeom.Imageable(m.GetPrim()).MakeVisible()
                UsdGeom.Imageable(arm.GetPrim()).MakeVisible()
            else:
                UsdGeom.Imageable(m.GetPrim()).MakeInvisible()
                UsdGeom.Imageable(arm.GetPrim()).MakeInvisible()
        rep.orchestrator.step(rt_subframes=a.rts, delta_time=0.0)
        for k, dd in enumerate(anns):
            rgb = np.asarray(dd["rgb"].get_data())
            dep = np.asarray(dd["distance_to_image_plane"].get_data())
            for retry in range(5):                       # du lieu chua san sang (khung dau): buoc them roi doc lai
                if rgb.size and dep.size:
                    break
                log(f"annotator rong khung {f} cam {k} (rgb {rgb.shape}, dep {dep.shape}) -> buoc them lan {retry + 1}")
                rep.orchestrator.step(rt_subframes=max(a.rts, 4), delta_time=0.0)
                rgb = np.asarray(dd["rgb"].get_data())
                dep = np.asarray(dd["distance_to_image_plane"].get_data())
            sg = dd["semantic_segmentation"].get_data()
            if rgb.size == 0 or dep.size == 0:
                raise RuntimeError(f"annotator rong o khung {f} cam {k}")
            ids = np.asarray(sg["data"]).astype(np.int64)
            id2 = sg["info"]["idToLabels"]
            lut = np.zeros(max([int(ids.max())] + [int(i) for i in id2]) + 1, np.uint8)
            for i, v in id2.items():
                lut[int(i)] = LABELS.get(v.get("class", ""), 0)
            mask = lut[ids]
            vis[f, k] = int((mask == 1).sum())
            dmm = np.where(np.isfinite(dep) & (dep > 0) & (dep < 65.0), np.round(dep * 1000.0), 0).astype(np.uint16)
            Image.fromarray(rgb[..., :3]).save(d / f"cam{k}" / "rgb" / f"{f:05d}.jpg", quality=95)
            Image.fromarray(dmm).save(d / f"cam{k}" / "depth" / f"{f:05d}.png")
            Image.fromarray(mask).save(d / f"cam{k}" / "mask" / f"{f:05d}.png")
    info["obj_pixels"] = vis.tolist()
    info["sec"] = round(time.time() - t0, 1)
    (d / "cams.json").write_text(json.dumps(info))
    for an_d in anns:
        for an in an_d.values():
            an.detach()
    for rp in rps:
        rp.destroy()
    (d / "DONE").write_text(time.strftime("%F %T"))
    return dict(clip=c["clip"], ok=True, n=n, sec=info["sec"], min_obj_px=int(vis.min()), dist=round(dist, 3))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = Path(a.clips)
    clips = json.loads((p if p.exists() else DATA / a.clips).read_text())
    have = {q.stem for q in (DATA / "clips").glob("*.npz")}
    todo = [c for c in clips if c["clip"] in have and not (OUT / c["clip"] / "DONE").exists()]
    log(f"luot {a.pas}: {len(clips)} doan, co GT {sum(c['clip'] in have for c in clips)}, con lai {len(todo)}")
    t0 = time.time()
    for i, c in enumerate(todo):
        try:
            rec = render_clip(c)
        except Exception as e:                                     # noqa: BLE001
            rec = dict(clip=c["clip"], ok=False, err=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
        with open(LOG, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        log(f"[{i + 1}/{len(todo)} {time.time() - t0:.0f}s] {json.dumps({k: v for k, v in rec.items() if k != 'tb'})}")
    log("XONG")


try:
    main()
finally:
    app.close()
    sys.exit(0)
