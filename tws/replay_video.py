"""Video gripper trong danh gia bam demo (tws.sim_replay): dung lai TU LOG (khong chay vat ly) va render RTX.

Moi khung (30 Hz, moi pha: nam yen / tiep can / khep / mang): dat tu the tung khau gripper Robotiq va vat dung nhu log,
cong bo xuong tay nguoi (21 khop MANO, cam) gan theo VI TRI TUONG DOI tay - vat trong demo GT (cho thay cho nguoi cam so
voi cho gripper kep). Chu: cach, pha, do truot so voi gripper, ket qua. Nhieu "panel" (vd ours | baseline) ghep
ngang cung goc camera.
Dau vao: --cases <json> [{"out": ten, "file": doan, "gripper": g, "title": "...", "panels": [{"run": thu muc ket qua,
"method": cach, "label": nhan}, ...]}]; log = <run>/logs/<doan>__<gripper>.npz (co vO / vL / vph / vS, sim_replay moi).
Panel khong co "method" = o chi co chu ({"label": ..., "text": ...}, vd cach khong co tu the).
Chay tiep: video da co thi bo qua (--force de ve lai); ghi <ten>.part.mp4 roi moi doi ten; loi 1 ca khong dung ca lo.
Dung (PC): C:\\isaacsim\\python.bat tws\\replay_video.py --sim <sim/replay50> --assets <...> --cases <json> --out <thu muc>
"""
from __future__ import annotations

import argparse
import glob
import shutil
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:                                                    # ffmpeg: imageio-ffmpeg if installed, else PATH
    import imageio_ffmpeg
    FFMPEG = [imageio_ffmpeg.get_ffmpeg_exe()]
except ImportError:
    FFMPEG = [shutil.which("ffmpeg") or "ffmpeg"]
PW, PH_ = 800, 600                                   # kich thuoc moi panel
EDGES = [(0, 1), (1, 2), (2, 3), (3, 17), (0, 4), (4, 5), (5, 6), (6, 18), (0, 7), (7, 8), (8, 9), (9, 20), (0, 10),
         (10, 11), (11, 12), (12, 19), (0, 13), (13, 14), (14, 15), (15, 16)]
PHASE = ["vật nằm yên", "tiếp cận", "khép", "mang vật (bám cổ tay người)"]
FAIL = {"": "GIỮ ĐƯỢC", "roi": "RƠI VẬT", "truot": "TRƯỢT (> 20 mm / 15°)", "khong_kep": "KHÔNG KẸP ĐƯỢC",
        "xuyen_ban": "XUYÊN BÀN", "va_cham": "VA CHẠM"}
# --lang en (trang du an): chu tieng Anh tren video
TXT = {"vi": dict(phase=PHASE, fail=FAIL, slip="trượt {:.0f} mm / {:.0f}° (lớn nhất {:.0f} mm)", res="kết quả: {}",
                  ph="pha: {}   {}", g=lambda g: g),
       "en": dict(phase=["object at rest", "approach", "close", "carry (following the human wrist)"],
                  fail={"": "HELD", "roi": "DROPPED", "truot": "SLIPPED (> 20 mm / 15°)", "khong_kep": "NO GRIP",
                        "xuyen_ban": "TABLE PENETRATION", "va_cham": "COLLISION"},
                  slip="slip {:.0f} mm / {:.0f}° (max {:.0f} mm)", res="result: {}", ph="phase: {}   {}",
                  g=lambda g: {"2f85": "2F-85", "hande": "Hand-E", "2f140": "2F-140"}.get(g, g))}
T = TXT["vi"]


def label(img, lines, color_last=(235, 235, 235)):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", 19)
    except OSError:
        font = ImageFont.load_default()
    d.rectangle([0, 0, im.width, 26 * len(lines) + 8], fill=(20, 20, 24))
    for i, s in enumerate(lines):
        d.text((10, 6 + 26 * i), s, fill=color_last if i == len(lines) - 1 else (235, 235, 235), font=font)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pw", type=int, default=800, help="rong moi panel (px)")
    ap.add_argument("--ph", type=int, default=600, help="cao moi panel (px)")
    ap.add_argument("--force", action="store_true", help="ve lai ca video da co (mac dinh: bo qua, chay tiep)")
    ap.add_argument("--lang", choices=("vi", "en"), default="vi", help="ngon ngu chu tren video")
    a = ap.parse_args()
    global PW, PH_, T
    PW, PH_ = a.pw, a.ph
    T = TXT[a.lang]
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": PW, "height": PH_,
                         "anti_aliasing": 3, "enable_crashreporter": False})
    import carb
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.experimental.utils import stage as stage_utils
    from pxr import Gf, Usd, UsdGeom, UsdLux, Vt
    from tws import sim_isaac as SI
    cs = carb.settings.get_settings()
    for k, v in (("/app/player/playSimulations", False), ("/app/asyncRendering", False),
                 ("/app/runLoops/main/rateLimitEnabled", False), ("/rtx/post/dlss/frameGeneration", False)):
        cs.set_bool(k, v)
    sim, out = Path(a.sim), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads(Path(a.cases).read_text(encoding="utf8"))

    def M(T):
        return Gf.Matrix4d(*np.asarray(T, float).T.reshape(-1))

    def xset(prim, T):
        x = UsdGeom.Xformable(prim)
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(M(T))

    def render_panel(case, panel, cam_eye, cam_at):
        name, g = case["file"], case["gripper"]
        L = np.load(Path(panel["run"]) / "logs" / f"{name}__{g}.npz", allow_pickle=False)
        meths = list(L["methods"])
        e = meths.index(panel["method"])
        z = np.load(sim / "items" / f"{name}.npz", allow_pickle=False)
        tr = np.load(sim / "traj" / f"{name}.npz", allow_pickle=False)
        ig = int(tr["i_g"])
        O0 = tr["obj_T"][0].astype(np.float64)
        org = L["origin"][e]
        ctx = omni.usd.get_context()
        ctx.new_stage()
        for _ in range(3):
            app.update()
        st = ctx.get_stage()
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        UsdGeom.Xform.Define(st, "/World")
        Dg = tr["obj_T"][ig].astype(np.float64) @ np.linalg.inv(O0)
        hv = z["hull_v"].astype(np.float64) @ Dg[:3, :3].T + Dg[:3, 3]
        zt, cg = float(hv[:, 2].min()), Dg[:3, :3] @ z["com"] + Dg[:3, 3]
        tb = UsdGeom.Cube.Define(st, "/World/table")
        tb.CreateSizeAttr(1.0)
        UsdGeom.Xformable(tb).AddTranslateOp().Set(Gf.Vec3d(float(cg[0]), float(cg[1]), zt - 0.02))
        UsdGeom.Xformable(tb).AddScaleOp().Set(Gf.Vec3f(1.6, 1.6, 0.04))
        tb.CreateDisplayColorAttr([Gf.Vec3f(0.62, 0.6, 0.57)])
        ob = UsdGeom.Xform.Define(st, "/World/object")
        m = UsdGeom.Mesh.Define(st, "/World/object/visual")
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(z["disp_v"], np.float32)))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(z["disp_f"]), 3, np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(z["disp_f"].reshape(-1), np.int32)))
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateDisplayColorAttr([Gf.Vec3f(0.30, 0.55, 0.85)])
        gp = "/World/grip"
        stage_utils.add_reference_to_stage(usd_path=str(Path(a.assets) / "grippers" / SI.GRIPPERS[g]["usd"] /
                                                       f"{SI.GRIPPERS[g]['usd']}.usda"), path=gp,
                                           variants=[("Physics", SI.GRIPPERS[g]["physics"])])
        links = [(i, str(p)) for i, p in enumerate(L["vlinks"]) if int(L["venv"][i]) == e]
        lprim = []
        for i, p in links:                                  # khau: dat LOCAL = cha^-1 . tu the the gioi trong log
            pr = st.GetPrimAtPath(gp + p.split("/grip", 1)[1])
            Pw = np.array(UsdGeom.Xformable(pr.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            lprim.append((i, pr, np.linalg.inv(Pw)))
        pts = UsdGeom.Points.Define(st, "/World/hand_joints")
        pts.CreateWidthsAttr(Vt.FloatArray([0.009] * 21))
        pts.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.55, 0.1)])
        bones = UsdGeom.BasisCurves.Define(st, "/World/hand_bones")
        bones.CreateTypeAttr("linear")
        bones.CreateCurveVertexCountsAttr(Vt.IntArray([2] * len(EDGES)))
        bones.CreateWidthsAttr(Vt.FloatArray([0.004] * (2 * len(EDGES))))
        bones.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.55, 0.1)])
        UsdLux.DomeLight.Define(st, "/World/dome").CreateIntensityAttr(350)
        dl = UsdLux.DistantLight.Define(st, "/World/sun")
        dl.CreateIntensityAttr(1200)
        UsdGeom.Xformable(dl).AddRotateXYZOp().Set(Gf.Vec3f(-45, 0, 35))
        cam = UsdGeom.Camera.Define(st, "/World/cam")
        cam.CreateFocalLengthAttr(18.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        xset(cam.GetPrim(), np.array(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cam_eye), Gf.Vec3d(*cam_at),
                                                               Gf.Vec3d(0, 0, 1)).GetInverse()).T)
        for _ in range(5):
            app.update()
        rp = rep.create.render_product("/World/cam", (PW, PH_))
        ann = rep.AnnotatorRegistry.get_annotator("rgb")
        ann.attach([rp])
        fail = str(L["vfail"][e])
        ph, vO, vL, vS = L["vph"], L["vO"].astype(np.float64), L["vL"].astype(np.float64), L["vS"]
        n_rep = int((ph == 3).sum())
        frames, k_rep = [], 0
        smax = 0.0
        track = None
        if case.get("track"):                              # camera bam base_link (lam min +-10 khung), cach theo co vat
            ib = next(i for i, p in links if p.endswith("/base_link"))
            Pb = vL[:, ib, :3, 3] - org
            track = np.array([Pb[max(0, f - 10):f + 11].mean(0) for f in range(len(Pb))])
            dist = float(case.get("dist", max(0.35, 2.2 * float(np.ptp(z["hull_v"], 0).max()) + 0.3)))  # "dist": dat tay
            az, el = np.radians(case.get("az", 35)), np.radians(case.get("el", 28))
            dvec = dist * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        for f in range(len(ph)):
            if track is not None:
                xset(cam.GetPrim(), np.array(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(track[f] + dvec)), Gf.Vec3d(*track[f]),
                                                                       Gf.Vec3d(0, 0, 1)).GetInverse()).T)
            Off = np.eye(4)
            Off[:3, 3] = -org
            To = Off @ vO[f, e]
            far = not np.isfinite(To).all() or np.linalg.norm(To[:3, 3] - cg) > 5.0     # vat bi van vang (no so hoc
            UsdGeom.Imageable(ob.GetPrim()).GetVisibilityAttr().Set("invisible" if far else "inherited")   # sau hong)
            xset(ob.GetPrim(), np.eye(4) if far else To)
            for i, pr, Pinv in lprim:
                xset(pr, Pinv @ Off @ vL[f, i])
            fr = ig + 1 + k_rep if ph[f] == 3 else ig                    # khung demo cho bo xuong tay
            fr = min(fr, len(tr["joints"]) - 1)
            Dgt = tr["obj_T"][fr].astype(np.float64) @ np.linalg.inv(O0)
            A = (Off @ vO[f, e]) @ np.linalg.inv(Dgt)                     # tay theo vi tri tuong doi voi vat (GT)
            J = tr["joints"][fr].astype(np.float64) @ A[:3, :3].T + A[:3, 3]
            pts.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(J, np.float32)))
            bones.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(
                np.concatenate([J[[u, w]] for u, w in EDGES]), np.float32)))
            d = None
            for _ in range(10):
                rep.orchestrator.step(rt_subframes=2, pause_timeline=False)
                d = np.asarray(ann.get_data())
                if d.size >= PW * PH_ * 3:
                    break
            if d is None or d.size < PW * PH_ * 3:
                continue
            img = np.ascontiguousarray((d if d.ndim == 3 else d.reshape(PH_, PW, -1))[..., :3]).astype(np.uint8)
            if ph[f] == 3:
                k_rep += 1
                if np.isfinite(vS[f, e, 0]):
                    smax = max(smax, float(vS[f, e, 0]))
                st_txt = T["slip"].format(vS[f, e, 0], vS[f, e, 1], smax) if np.isfinite(vS[f, e, 0]) else ""
            else:
                st_txt = ""
            is_res = (ph[f] == 3 and k_rep >= n_rep - 15) or (fail in ("khong_kep",) and ph[f] >= 2)
            last = T["res"].format(T["fail"].get(fail, fail)) if is_res else \
                T["ph"].format(T["phase"][int(ph[f])], st_txt)
            col = (120, 230, 120) if fail == "" else (255, 110, 90)
            frames.append(label(img, [f"{panel['label']}  -  {T['g'](g)}", last],
                                color_last=col if is_res else (255, 200, 60)))
        ann.detach()
        rp.destroy()
        return frames

    def camera_for(case):
        P = []
        for pnl in case.get("cam_panels", [p for p in case["panels"] if "method" in p]):   # cam_panels: dung chung
            #                                                 camera giua nhieu video; panel chi co chu thi bo qua
            L = np.load(Path(pnl["run"]) / "logs" / f"{case['file']}__{case['gripper']}.npz", allow_pickle=False)
            e = list(L["methods"]).index(pnl["method"])
            P.append(L["vO"][:, e, :3, 3] - L["origin"][e])
        P = np.concatenate(P)
        P = P[np.isfinite(P).all(1)]
        P = P[np.linalg.norm(P - np.median(P, 0), axis=1) < 3.0]   # bo vat bi van vang (no so hoc)
        c = P.mean(0)
        ext = float(np.ptp(P, 0).max())
        dist = max(0.45, 1.6 * ext + 0.35)
        az, el = np.radians(case.get("az", 35)), np.radians(case.get("el", 28))
        return c + dist * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]), c

    import os
    import traceback
    n_ok = n_skip = n_err = 0
    try:
        for case in cases:
            dst, tmp = out / f"{case['out']}.mp4", out / f"{case['out']}.part.mp4"
            if dst.exists() and not a.force:                   # chay tiep: video da xong thi bo qua
                n_skip += 1
                print(f"  {case['out']}: da co, bo qua", flush=True)
                continue
            proc = None
            try:
                eye, at = camera_for(case)
                panels = [render_panel(case, p, eye, at) if "method" in p else None for p in case["panels"]]
                nf = min(len(p) for p in panels if p is not None)
                cols = int(case.get("cols", len(panels)))      # luoi: cols cot, du so hang; o trong = nen toi
                rows_n = (len(panels) + cols - 1) // cols
                w, hgt = cols * PW, rows_n * (PH_ + 0)
                blank = np.full((PH_, PW, 3), 24, np.uint8)
                note = {i: label(blank.copy(), [p["label"], p.get("text", "")], color_last=(255, 110, 90))
                        for i, p in enumerate(case["panels"]) if panels[i] is None}   # panel chi co chu (vd khong co tu the)
                proc = subprocess.Popen([FFMPEG[0], "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt",
                                         "rgb24", "-s", f"{w}x{hgt + 40}", "-r", "30", "-i", "-", "-c:v", "libx264",
                                         "-pix_fmt", "yuv420p", "-crf", "21", str(tmp)], stdin=subprocess.PIPE)
                for f in range(nf):
                    tiles = [note[i] if p is None else p[f] for i, p in enumerate(panels)] + \
                        [blank] * (rows_n * cols - len(panels))
                    grid = np.concatenate([np.concatenate(tiles[r * cols:(r + 1) * cols], axis=1)
                                           for r in range(rows_n)], 0)
                    head = label(np.zeros((40, w, 3), np.uint8), [case["title"]])
                    proc.stdin.write(np.ascontiguousarray(np.concatenate([head, grid], 0), np.uint8).tobytes())
                proc.stdin.close()
                proc.wait(timeout=300)
                if proc.returncode != 0:
                    raise RuntimeError(f"ffmpeg tra ve {proc.returncode}")
                os.replace(tmp, dst)                           # chi doi ten khi da ghi xong (khong de file do dang)
                n_ok += 1
                print(f"  {case['out']}: {nf} khung", flush=True)
            except Exception:                                  # loi 1 ca khong dung ca lo; chay lai se ve tiep
                n_err += 1
                traceback.print_exc()
                print(f"  LOI {case['out']}", flush=True)
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.wait()
                tmp.unlink(missing_ok=True)
                sys.stdout.flush()
                sys.stderr.flush()
    finally:
        app.close()
    print(f"XONG {out}: {n_ok} moi, {n_skip} da co, {n_err} loi", flush=True)


if __name__ == "__main__":
    main()
