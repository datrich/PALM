"""Danh gia pose 6DoF vat bang FoundationPose tren anh render 4 camera (palm.sim.render_isaac), chay tren Linux (env fp).

Khoi tao va dang ky lai DA CAMERA (palm.sim.fp_multi.multiview_register): register o <= REG_MAX camera thay vat ro nhat,
gom top-5 gia thuyet moi camera, cham bang scorer o moi camera thay vat, chon tot nhat, tinh chinh chung. Theo doi: refine
theo lo moi camera dang thay vat tu pose ghep khung truoc (fp_multi.MultiViewTracker, = cau hinh thoi gian thuc), ghep.
Camera nao thay vat: mask (mac dinh; mask render dong vai bo phan doan nhu SAM2) hoac --vis proj (chieu hop bao theo pose
khung truoc, khong can mask khi theo doi). Dang ky lai khi BAD_STREAK khung lien tiep cac camera bat dong (ghep giu <= nua
so camera) hoac khi mat dau. Sai so chi tinh tren khung "trong rig" (>= 2 camera thay vat); khung mat dau tinh la hong.
Ghep: quay = trung binh chordal (vector rieng lon nhat cua sum q q^T) cua cac camera trong pham vi GATE_DEG quanh camera
"trung vi" (tong goc toi cac camera khac nho nhat); tinh tien = trung vi cua cac camera do.
Do sau: sach hoac nhieu kieu D435 (palm.sim.d435, seed theo doan/camera/khung).
Sai so: e_R (do), e_t (mm, goc he vat) CO XET DOI XUNG hinh hoc (min theo nhom doi xung do tu luoi, nhu BOP; ban tho
_raw di kem), ADD / ADD-S (mm, 2000 diem tren mat), va chuyen dong tuong doi so voi
khung 0 (dR_rel, dt_rel). Ra <out>/<ten>/<clip>.npz + summary.partial.jsonl (checkpoint theo doan).
Dung: python -m palm.sim.eval_objpose --data ~/palm_ws/data --pass A --name A_gt_d435_coupled --depth d435 --mode coupled
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from palm.sim import fp_env
from palm.sim.d435 import d435_noise

GATE_DEG = 15.0
MIN_PX, REG_PX, REG_PX_MIN = 200, 1000, 400   # diem mask: dung camera / dang ky bang 1 camera / moi camera khi dang
#                                                ky bang >= 2 camera (cham diem cheo bu cho vat nho)
REG_MAX, BAD_STREAK = 2, 3        # so camera chay register; so khung bat dong lien tiep -> dang ky lai
HEALTH_MIN, HEALTH_REFINE = 0.65, 0.8   # bong hinh (min precision/recall, trung vi camera): < MIN = bat dong (-> dang
#                                         ky lai sau BAD_STREAK khung); < REFINE = tinh chinh them extra_iter vong
RECENTER_MIN = 0.01               # m: chi dich khi lech tam > 1 cm
MAX_JUMP, MAX_FAR = 0.15, 1.5     # m: nhay > MAX_JUMP / khung (4.5 m/s) hoac cach tam rig > MAX_FAR -> mat dau
R_WS = 0.45                       # m, ban kinh vung lam viec quanh tam rig (danh gia chi tren khung vat trong vung nay)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pass", dest="pas", default="A")
    ap.add_argument("--name", required=True)
    ap.add_argument("--depth", choices=["clean", "d435"], default="d435")
    ap.add_argument("--mode", choices=["indep", "coupled"], default="coupled")
    ap.add_argument("--views", default="0,1,2,3")
    ap.add_argument("--health", type=int, default=1, help="1: kiem bong hinh voi mask moi khung -> dang ky lai khi lech")
    ap.add_argument("--predict", type=int, default=1, help="1: khoi tao khung moi bang van toc khong doi")
    ap.add_argument("--recenter", type=int, default=1, help="1: can tam tinh tien theo mask + do sau truoc khi tinh chinh")
    ap.add_argument("--reg_prior", type=float, default=1.0, help="trong so uu tien huong pose tot gan nhat khi dang ky lai (0=tat)")
    ap.add_argument("--health_tol", type=int, default=2, help="px gian mask khi kiem bong hinh (dung sai mep vat mong)")
    ap.add_argument("--skip_trunc", type=int, default=0, help="1: bo camera ma mask vat cham mep anh (neu con camera khac)")
    ap.add_argument("--extra_iter", type=int, default=3, help="so vong tinh chinh them khi bong hinh < HEALTH_REFINE (0 = tat)")
    ap.add_argument("--batched", action="store_true",
                    help="coupled: theo doi ca cac camera thay vat trong 1 lo (palm.sim.fp_multi), giong cau hinh thoi gian thuc")
    ap.add_argument("--mesh", choices=["gt", "recon"], default="gt",
                    help="gt: luoi GT; recon: luoi TSDF dung tu RGB-D 4 camera o cac khung dau (vat dung yen)")
    ap.add_argument("--recon_frames", type=int, default=5)
    ap.add_argument("--recon_filter", type=int, default=0, help="1: dung luoi chi tu cum 3D (vat don le) duoc nhieu camera thay")
    ap.add_argument("--pose_gate", type=int, default=0, help="1: kiem mask du doan moi khung bang pose dang bam (fp_multi.pose_gate)")
    ap.add_argument("--graph", type=int, default=0, help="1 (voi --batched): tinh chinh bang CUDA graph (fp_multi.GraphRefiner)")
    ap.add_argument("--vis", choices=["mask", "proj"], default="mask",
                    help="camera nao thay vat: mask moi khung (vai bo phan doan) hoac chieu hop bao theo pose khung truoc "
                         "(khong can mask, chi dung mask khi khoi tao / mat dau)")
    ap.add_argument("--voxel", type=float, default=0.002)
    ap.add_argument("--reg_iter", type=int, default=5)
    ap.add_argument("--track_iter", type=int, default=2)
    ap.add_argument("--clips", default="", help="json danh sach doan (mac dinh: moi doan da render)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fp", default=str(fp_env.default_fp()))
    ap.add_argument("--mask_src", default="gt", help="gt: mask vat render; <thu muc trong data> = mask du doan "
                    "(palm.sim.target_id). Mask GT van dung de CHON KHUNG CHAM (khong vao pipeline)")
    ap.add_argument("--hand_src", default="gt", help="gt: mask tay render; '<thu muc fit>:<bien the>' = luoi MANO da "
                    "khop + cang tay du doan (palm.sim.pred_masks.HandMasks)")
    return ap.parse_args()


# ------------------------------------------------------------------ hinh hoc
def rot_err_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def chordal_mean(Rs, w=None):
    q = Rotation.from_matrix(np.asarray(Rs)).as_quat()
    w = np.ones(len(q)) if w is None else np.asarray(w, float)
    M = (q * w[:, None]).T @ q
    return Rotation.from_quat(np.linalg.eigh(M)[1][:, -1]).as_matrix()


def fuse(Tw: list[np.ndarray]) -> tuple[np.ndarray | None, list[int]]:
    """Ghep cac pose the gioi <- vat (moi camera mot pose). Tra ve pose ghep + chi so camera duoc dung.
    Bo pose khong huu han (NaN khi theo doi mot camera vo); khong con pose nao -> (None, [])."""
    fin = [i for i, T in enumerate(Tw) if np.isfinite(T).all()]
    if not fin:
        return None, []
    if len(fin) == 1:
        return Tw[fin[0]], fin
    R = {i: Tw[i][:3, :3] for i in fin}
    D = np.array([[rot_err_deg(R[a], R[b]) for b in fin] for a in fin])
    med = int(D.sum(1).argmin())
    keep = [i for j, i in enumerate(fin) if D[med, j] <= GATE_DEG]
    t = np.stack([Tw[i][:3, 3] for i in keep])
    tm = np.median(t, 0)
    keep = [i for i, ti in zip(keep, t) if np.linalg.norm(ti - tm) <= max(0.02, 3 * np.median(np.linalg.norm(t - tm, axis=1)))]
    T = np.eye(4)
    T[:3, :3] = chordal_mean([R[i] for i in keep])
    T[:3, 3] = np.median(np.stack([Tw[i][:3, 3] for i in keep]), 0)
    return T, keep


def proj_visible(T_world_obj, corners, Tcw, K, W=640, H=480):
    """Camera thay vat neu >= 4/8 goc hop bao (he vat) chieu vao trong anh va nam truoc camera."""
    out = []
    for T in Tcw:
        pc = corners @ (T @ T_world_obj)[:3, :3].T + (T @ T_world_obj)[:3, 3]
        z = pc[:, 2]
        u = K[0, 0] * pc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * pc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        out.append(int(((z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)).sum()) >= 4)
    return out


def touches_border(m: np.ndarray, px: int = 3) -> bool:
    """Mask vat cham mep anh (vat bi cat) -> render-so-sanh kem tin cay."""
    return bool(m[:px].any() or m[-px:].any() or m[:, :px].any() or m[:, -px:].any())


def bbox_corners(mesh):
    lo, hi = mesh.bounds
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


RECON_FACES = 30000               # luoi dung lai: giam con <= 30k mat cho toc do render cua FoundationPose
SYM_TOL_MM, SYM_RATIO = 4.0, 0.2  # lech be mat <= 4 mm (= nguong ADD-S G1) VA <= 20 % quang dich chuyen cua phep xoay


def symmetries(mesh: trimesh.Trimesh, pts: np.ndarray, step_deg=10) -> list[np.ndarray]:
    """Doi xung HINH HOC gan dung (he vat): xoay quanh 3 truc chinh qua tam, goc k*step_deg; giu phep xoay ma be mat lech
    trung binh (2000 diem xoay -> tham chieu day 20000 diem) <= SYM_TOL_MM va <= SYM_RATIO x quang dich chuyen trung binh
    cua diem do phep xoay (loai cac goc nho: xoay 10 do vat 10 cm cung chi lech ~4 mm). Truc co du moi goc -> doi xung lien tuc (lay mau 2 do)."""
    ref = cKDTree(trimesh.sample.sample_surface_even(mesh, 20000, seed=1)[0])
    c = pts.mean(0)
    X = pts - c
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    out = []
    for ax in Vt:
        ok = []
        for k in range(1, 360 // step_deg):
            R = Rotation.from_rotvec(ax * np.radians(k * step_deg)).as_matrix()
            dev = ref.query(X @ R.T + c)[0].mean() * 1000
            disp = np.linalg.norm(X @ R.T - X, axis=1).mean() * 1000              # diem dich bao nhieu do phep xoay
            if dev <= SYM_TOL_MM and dev <= SYM_RATIO * disp:
                ok.append(k * step_deg)
        angs = np.arange(2, 360, 2) if len(ok) >= 360 // step_deg - 1 else ok
        for g in angs:
            S = np.eye(4)
            S[:3, :3] = Rotation.from_rotvec(ax * np.radians(g)).as_matrix()
            S[:3, 3] = c - S[:3, :3] @ c
            out.append(S)
    return out


class Metric:
    def __init__(self, mesh: trimesh.Trimesh):
        pts = trimesh.sample.sample_surface_even(mesh, 2000, seed=0)[0]
        self.p = pts
        self.tree = cKDTree(pts)
        self.sym = [np.eye(4)] + symmetries(mesh, pts)
        self.symR = np.stack([S[:3, :3] for S in self.sym])
        self.symt = np.stack([S[:3, 3] for S in self.sym])

    def __call__(self, Tp, Tg):
        a = self.p @ Tp[:3, :3].T + Tp[:3, 3]
        b = self.p @ Tg[:3, :3].T + Tg[:3, 3]
        add = float(np.linalg.norm(a - b, axis=1).mean() * 1000)
        # ADD-S: diem du doan -> diem GT gan nhat (trong he vat GT)
        ai = (a - Tg[:3, 3]) @ Tg[:3, :3]
        adds = float(self.tree.query(ai)[0].mean() * 1000)
        # theo doi xung: so voi moi Tg @ S
        Rg = Tg[:3, :3] @ self.symR                                         # (S,3,3)
        tg = (Tg[:3, :3] @ self.symt.T).T + Tg[:3, 3]
        c = (np.einsum("ij,sij->s", Tp[:3, :3], Rg) - 1) / 2
        eRs = np.degrees(np.arccos(np.clip(c, -1, 1)))
        ets = np.linalg.norm(tg - Tp[:3, 3], axis=1) * 1000
        k = int(np.argmin(eRs + ets / 10.0))
        return dict(eR_raw=rot_err_deg(Tp[:3, :3], Tg[:3, :3]), et_raw=float(np.linalg.norm(Tp[:3, 3] - Tg[:3, 3]) * 1000),
                    eR=float(eRs[k]), et=float(ets[k]), add=add, adds=adds)


def recon_mesh(views0: list, K, Twc, voxel: float, single: bool = False, plane_z: float | None = None) -> trimesh.Trimesh:
    """Luoi vat tu cac khung dau (moi phan tu: list theo camera cua (rgb, depth_m, mask, ...)), chi diem trong mask vat:
    gop dam may diem co mau 4 camera (he the gioi) -> loc ngoai lai -> phap tuyen huong ra ngoai tam -> Poisson -> bo
    dinh mat do thap + cat theo hop bao diem that (+5 mm). Vat nam tren mat do -> mat day do Poisson noi suy (khong quan
    sat duoc, nhu ngoai doi). (TSDF ScalableTSDFVolume cua Open3D 0.20 tra ve rong tren may nay -> dung Poisson.)"""
    import open3d as o3d
    H, W = views0[0][0][1].shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P, C, VID = [], [], []
    for fr in views0:
        for vi, (v, T) in enumerate(zip(fr, Twc)):
            rgb, dep, m = v[0], v[1], v[2]
            sel = m & (dep > 0)
            if sel.sum() < MIN_PX:
                continue
            yy, xx = np.nonzero(sel)
            z = dep[yy, xx]
            pc = np.stack([(xx - cx) * z / fx, (yy - cy) * z / fy, z], 1)
            P.append(pc @ T[:3, :3].T + T[:3, 3])
            C.append(rgb[yy, xx] / 255.0)
            VID.append(np.full(len(z), vi))
    P, C, VID = np.concatenate(P), np.concatenate(C), np.concatenate(VID)
    if single:                                           # vat don le: chi giu cum 3D duoc nhieu camera cung thay
        from palm.sim.mask3d import filter_points
        keep = filter_points(P, VID, plane_z=plane_z)
        P, C = P[keep], C[keep]
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pcd.colors = o3d.utility.Vector3dVector(C)
    pcd = pcd.voxel_down_sample(voxel)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
    ctr = np.asarray(pcd.points).mean(0)
    pcd.orient_normals_towards_camera_location(ctr)
    pcd.normals = o3d.utility.Vector3dVector(-np.asarray(pcd.normals))           # huong ra ngoai tam
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=8)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.05))
    bb = pcd.get_axis_aligned_bounding_box()
    bb = o3d.geometry.AxisAlignedBoundingBox(bb.min_bound - 0.005, bb.max_bound + 0.005)
    mesh = mesh.crop(bb)
    if len(mesh.triangles) > RECON_FACES:
        mesh = mesh.simplify_quadric_decimation(RECON_FACES)
    mesh.compute_vertex_normals()
    tm = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                         vertex_colors=(np.clip(np.asarray(mesh.vertex_colors), 0, 1) * 255).astype(np.uint8), process=False)
    parts = tm.split(only_watertight=False)                 # giu thanh phan lon nhat (bo vun nhieu)
    if len(parts) > 1:
        tm = max(parts, key=lambda x: len(x.faces))
    return tm


# ------------------------------------------------------------------ du lieu
def load_mesh(data: Path, meta: dict) -> trimesh.Trimesh:
    p = data / "assets" / "hot3d" / meta["mesh"] if meta["dataset"] == "hot3d" else data / "meshes" / meta["mesh"]
    m = trimesh.load(p, force="mesh", process=False)
    if not isinstance(m, trimesh.Trimesh):
        raise ValueError(f"luoi {p} khong phai Trimesh")
    mat = getattr(m.visual, "material", None)
    if mat is not None and not hasattr(mat, "image"):      # glb: PBRMaterial -> SimpleMaterial (anh baseColor)
        m.visual.material = mat = mat.to_simple()
    if mat is not None and getattr(mat, "image", None) is None:   # khong co anh texture -> mau dinh tu mau vat lieu
        m.visual = m.visual.to_color()
    return m


def frame_loader(d: Path, views, n, depth_mode, seed0, objm=None, handm=None):
    """-> (f, list theo camera (rgb, do sau m, mask vat [du doan neu objm], mask tay [du doan neu handm], mask vat GT))."""
    def one(f):
        out = []
        for k in views:
            rgb = np.array(Image.open(d / f"cam{k}" / "rgb" / f"{f:05d}.jpg"))[..., :3]
            dep = np.array(Image.open(d / f"cam{k}" / "depth" / f"{f:05d}.png"))
            if depth_mode == "d435":
                dep = d435_noise(dep, seed=(seed0 * 7919 + k * 104729 + f) % (2 ** 32))
            lab = np.array(Image.open(d / f"cam{k}" / "mask" / f"{f:05d}.png"))
            g = lab == 1
            om = objm(f, k) if objm is not None else g
            hm = handm(f, k) if handm is not None else np.isin(lab, (2, 3, 5, 6))      # tay + cang tay
            out.append((rgb, dep.astype(np.float32) / 1000.0, om, hm, g))
        return out

    ex = ThreadPoolExecutor(6)
    futs = [ex.submit(one, f) for f in range(min(n, 8))]
    for f in range(n):
        if f + 8 < n:
            futs.append(ex.submit(one, f + 8))
        yield f, futs[f].result()
        futs[f] = None
    ex.shutdown()


# ------------------------------------------------------------------ chay
def main():
    a = parse()
    # setup_fp chdir vao repo FoundationPose -> doi duong dan tuong doi sang tuyet doi TRUOC (neu khong se tim 0 doan)
    a.data = str(Path(a.data).expanduser().resolve())
    if a.clips:
        a.clips = str(Path(a.clips).expanduser().resolve())
    fp_env.setup_fp(a.fp)
    import torch
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor, dr, set_seed  # noqa: F401
    set_seed(0)
    import logging
    logging.disable(logging.INFO)
    data = Path(a.data).expanduser()
    root = data / "render" / a.pas
    out = data / "eval_obj" / a.name
    out.mkdir(parents=True, exist_ok=True)
    part = out / "summary.partial.jsonl"
    cfg = {k: v for k, v in vars(a).items() if k not in ("clips", "limit")}   # tap doan khong doi ket qua tung doan
    done = set()
    if part.exists():
        lines = [json.loads(x) for x in part.read_text().splitlines() if x.strip()]
        if lines and lines[0].get("cfg") == cfg:
            done = {x["clip"] for x in lines[1:]}
        else:
            part.unlink()
    if not part.exists():
        part.write_text(json.dumps(dict(cfg=cfg)) + "\n")
    clips = sorted(p.parent.name for p in root.glob("*/DONE"))
    if a.clips:
        keep = {c["clip"] for c in json.loads(Path(a.clips).read_text())}
        clips = [c for c in clips if c in keep]
    if a.limit:
        clips = clips[:a.limit]
    views = [int(v) for v in a.views.split(",")]
    scorer, refiner = ScorePredictor(), PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    t_all = time.time()
    for ci, clip in enumerate(clips):
        if clip in done:
            continue
        try:
            run_clip(a, data, root, out, part, clip, ci, len(clips), t_all, scorer, refiner, glctx, views)
        except Exception as e:                                       # noqa: BLE001
            import traceback
            print(f"[{ci + 1}/{len(clips)}] LOI {clip}: {type(e).__name__}: {e}", flush=True)
            print(traceback.format_exc()[-1200:], flush=True)
            torch.cuda.empty_cache()
    print("XONG", flush=True)


def run_clip(a, data, root, out, part, clip, ci, nclips, t_all, scorer, refiner, glctx, views):
    import torch
    from estimater import FoundationPose
    if True:
        d = root / clip
        info = json.loads((d / "cams.json").read_text())
        z = np.load(data / "clips" / f"{clip}.npz")
        G = z["obj_T"][:info["n"]]
        n = len(G)
        mesh = load_mesh(data, info["meta"])
        metric = Metric(mesh)
        corners = bbox_corners(mesh)
        K = np.array(info["K"])
        Twc = [np.array(info["cams"][k]["T_world_cam"]) for k in views]
        Tcw = [np.linalg.inv(T) for T in Twc]
        objm = handm = None
        if a.mask_src != "gt":
            from palm.sim.pred_masks import ObjMasks
            objm = ObjMasks(data, a.mask_src, clip)           # goi (f, camera id) nhu frame_loader
        if a.hand_src != "gt":
            from palm.sim.pred_masks import HandMasks
            handm = HandMasks(data, a.hand_src, clip, info)
        Trec = np.eye(4)                                     # he luoi recon -> he vat GT (cho cham diem)
        fpmesh = mesh
        if a.mesh == "recon":
            nf = a.recon_frames if info["meta"].get("pre_static", False) else 1
            v0 = [fr for _, fr in zip(range(nf), (x for _, x in frame_loader(d, views, n, a.depth, int(info["seed"]), objm, handm)))]
            fpmesh = recon_mesh(v0, K, Twc, a.voxel, single=bool(a.recon_filter), plane_z=info.get("z_support"))
            c0 = fpmesh.vertices.mean(0)
            fpmesh.vertices -= c0                             # goc he recon = tam luoi, truc = truc the gioi luc dau
            C0 = np.eye(4)
            C0[:3, 3] = c0
            Trec = np.linalg.inv(C0) @ G[0]                   # T_obj = T_rec @ Trec  (chi dung de cham diem)
            fpmesh.export(out / f"{clip}_recon.ply")
        ests = [FoundationPose(model_pts=fpmesh.vertices, model_normals=fpmesh.vertex_normals, mesh=fpmesh, scorer=scorer,
                               refiner=refiner, glctx=glctx, debug=0, debug_dir=str(out / "dbg")) for _ in views]
        from palm.sim.fp_multi import MultiViewTracker, multiview_register, pose_gate, recenter, silhouette_health
        mvt = MultiViewTracker(ests[0], Twc, K, iteration=a.track_iter, graph=bool(a.graph) and a.batched)
        per_view = np.full((n, len(views), 4, 4), np.nan)
        fused = np.full((n, 4, 4), np.nan)
        used = np.zeros((n, len(views)), bool)
        mpx = np.zeros((n, len(views)), np.int64)
        mpx_gt = np.zeros((n, len(views)), np.int64)      # chi de chon khung cham
        n_reg = 0
        t_track = []
        seed0 = int(info["seed"])
        health = np.full(n, np.nan)
        nfull = np.zeros(n, np.int64)                        # so camera thay TRON vat (khong cham mep, >= MIN_PX)
        last_fused = prev_fused = last_good = None
        n_extra = n_guard = n_recenter = 0
        bad = 0
        gate_modes = []
        rad = float(np.linalg.norm(fpmesh.vertices, axis=1).max())          # ban kinh luoi quanh tam (he luoi recon)
        for f, frames in frame_loader(d, views, n, a.depth, seed0, objm, handm):
            t0 = time.time()
            if a.pose_gate and objm is not None and last_fused is not None and bad == 0 and not (f > 0 and health[f - 1] < HEALTH_MIN):
                Tp = last_fused if prev_fused is None else (last_fused @ np.linalg.inv(prev_fused)) @ last_fused
                frames, gm = pose_gate(ests[0], Tp @ np.linalg.inv(Trec), frames, Tcw, K, rad)
                gate_modes.append(gm)
            mpx[f] = [int(fr_[2].sum()) for fr_ in frames]
            mpx_gt[f] = [int(fr_[4].sum()) for fr_ in frames]
            nfull[f] = sum(1 for fr_ in frames if fr_[4].sum() >= MIN_PX and not touches_border(fr_[4]))
            seen = [i for i in range(len(views)) if mpx[f, i] >= MIN_PX]          # bo phan doan thay vat
            if a.skip_trunc:                                                 # bo camera ma vat cham mep anh
                full = [i for i in seen if not touches_border(frames[i][2])]
                if full:
                    seen = full
            if a.vis == "proj" and last_fused is not None:
                pv = proj_visible(last_fused, corners, Tcw, K)
                act = [i for i in range(len(views)) if pv[i]]
            else:
                act = seen
            Tw, src = [], []
            reg = []
            if last_fused is None or bad >= BAD_STREAK:                      # (dang ky lai) da camera
                cand = sorted([i for i in seen if mpx[f, i] >= REG_PX_MIN], key=lambda i: -mpx[f, i])
                ok_reg = bool(cand) and (mpx[f, cand[0]] >= REG_PX or len(cand) >= 2)   # 1 camera ro, hoac >= 2 camera
                reg = cand[:REG_MAX] if ok_reg else []
                if reg:
                    fr = [fr_[:3] for fr_ in frames]
                    pr = (last_good @ np.linalg.inv(Trec)) if (a.reg_prior and last_good is not None) else None
                    Tb, _ = multiview_register(ests, fr, reg, seen, Twc, K, w_score={i: min(1.0, mpx[f, i] / 2000) for i in seen},
                                               iteration=a.reg_iter, prior=pr, prior_w=a.reg_prior)
                    Tw, src = [T_ @ Trec for T_ in Tb], list(seen)
                    n_reg += 1
                    bad = 0
            if not reg and last_fused is not None and act:                 # theo doi (ke ca khi chua dang ky lai duoc)
                init = last_fused
                if a.predict and prev_fused is not None:                   # van toc khong doi (he the gioi)
                    init = (last_fused @ np.linalg.inv(prev_fused)) @ last_fused
                if a.recenter and a.vis == "mask":                          # can tam theo mask + do sau
                    hv1 = [i for i in seen if mpx[f, i] >= MIN_PX]
                    Tm, dlt = recenter(ests[0], init @ np.linalg.inv(Trec), hv1, Tcw, K, [x[1] for x in frames],
                                       [x[2] for x in frames], [x[3] for x in frames])
                    if dlt > RECENTER_MIN:
                        init = Tm @ Trec
                        n_recenter += 1
                Tb = mvt.step(init @ np.linalg.inv(Trec), np.stack([frames[i][0] for i in act]),
                              np.stack([frames[i][1] for i in act]), act)
                Tw, src = [T_ @ Trec for T_ in Tb], list(act)
                if a.health and a.extra_iter:                               # tinh chinh them khi bong hinh lech
                    hv0 = [i for i in seen if mpx[f, i] >= REG_PX_MIN]
                    T1 = fuse(Tw)[0] if hv0 else None
                    if T1 is not None:
                        h1 = float(np.median(silhouette_health(ests[0], T1 @ np.linalg.inv(Trec), hv0, Tcw, K,
                                                               [x[2] for x in frames], [x[3] for x in frames], tol_px=a.health_tol)))
                        if h1 < HEALTH_REFINE:
                            Tb2 = mvt.step(T1 @ np.linalg.inv(Trec), None, None, act, it=a.extra_iter, prepped=mvt.last_prep)
                            Tw2 = [T_ @ Trec for T_ in Tb2]
                            T2, _ = fuse(Tw2)
                            h2 = -np.inf if T2 is None else float(np.median(silhouette_health(
                                ests[0], T2 @ np.linalg.inv(Trec), hv0, Tcw, K,
                                [x[2] for x in frames], [x[3] for x in frames], tol_px=a.health_tol)))
                            n_extra += 1
                            if h2 > h1:
                                Tw = Tw2
            Tf, keep = fuse(Tw) if Tw else (None, [])
            if Tf is None:                                                  # moi camera deu vo (NaN) -> mat dau
                Tw = []
            if Tw:
                jump = last_fused is not None and np.linalg.norm(Tf[:3, 3] - last_fused[:3, 3]) > MAX_JUMP
                far = np.linalg.norm(Tf[:3, 3] - np.array(info["center"])) > MAX_FAR
                if (jump and not reg) or far:                               # vo ly vat ly -> mat dau, dang ky lai
                    n_guard += 1
                    Tw = []
            if Tw:
                fused[f] = Tf
                used[f, [src[k] for k in keep]] = True
                for k, i in enumerate(src):
                    per_view[f, i] = Tcw[i] @ Tw[k]
                prev_fused = last_fused if f > 0 and np.isfinite(fused[f - 1]).all() else None
                last_fused = Tf
                disagree = len(src) >= 3 and len(keep) * 2 <= len(src) - (len(src) % 2 == 0)
                hv = [i for i in seen if mpx[f, i] >= REG_PX_MIN]
                if a.health and hv and not reg:
                    hl = silhouette_health(ests[0], Tf @ np.linalg.inv(Trec), hv, Tcw, K, [x[2] for x in frames],
                                           [x[3] for x in frames], tol_px=a.health_tol)
                    health[f] = float(np.median(hl))
                    disagree = disagree or health[f] < HEALTH_MIN
                    if health[f] >= HEALTH_REFINE:
                        last_good = Tf
                bad = bad + 1 if disagree else 0
            else:
                last_fused = prev_fused = None
            torch.cuda.synchronize()
            if f > 0:
                t_track.append(time.time() - t0)
        # sai so tren cac khung "trong rig" (>= 2 camera thay vat >= MIN_PX diem)
        ctr = np.array(info["center"])
        inws = np.linalg.norm(G[:, :3, 3] - ctr, axis=1) <= R_WS
        inrig = ((mpx_gt >= MIN_PX).sum(1) >= 2) & inws
        valid = np.isfinite(fused).all((1, 2))
        err = {k: np.full(n, np.nan) for k in ("eR", "et", "eR_raw", "et_raw", "add", "adds", "dR_rel", "dt_rel")}
        err_view = np.full((n, len(views), 2), np.nan)
        f0 = int(np.flatnonzero(valid)[0]) if valid.any() else None
        for f in np.flatnonzero(valid):
            m = metric(fused[f], G[f])
            for k in ("eR", "et", "eR_raw", "et_raw", "add", "adds"):
                err[k][f] = m[k]
            Dp = fused[f] @ np.linalg.inv(fused[f0])
            Dg = G[f] @ np.linalg.inv(G[f0])
            err["dR_rel"][f] = rot_err_deg(Dp[:3, :3], Dg[:3, :3])
            err["dt_rel"][f] = np.linalg.norm(Dp[:3, 3] - Dg[:3, 3]) * 1000
            for i in range(len(views)):
                Tw_i = Twc[i] @ per_view[f, i]
                if np.isfinite(Tw_i).all():
                    err_view[f, i] = (rot_err_deg(Tw_i[:3, :3], G[f][:3, :3]), np.linalg.norm(Tw_i[:3, 3] - G[f][:3, 3]) * 1000)
        fps = float(z["fps"]) if "fps" in z else 30.0
        speed = np.r_[0.0, np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1)] * fps    # m/s, toc do GT cua vat
        np.savez_compressed(out / f"{clip}.npz", fused=fused, per_view=per_view, used=used, gt=G, mpx=mpx, mpx_gt=mpx_gt, inrig=inrig, speed=speed,
                            nfull=nfull, infull=inws & (nfull >= 2),
                            health=health, inws=inws,
                            err_view=err_view, t_track=np.array(t_track), **err)
        ev = inrig
        lost = ev & ~valid
        fail = lost | (ev & valid & ((np.nan_to_num(err["et"], nan=1e9) > 20) | (np.nan_to_num(err["eR"], nan=1e9) > 15)))
        q = lambda k, p: float(np.percentile(err[k][ev & valid], p)) if (ev & valid).any() else None   # noqa: E731
        slow = ev & (speed <= 1.0)
        rec = dict(clip=clip, n=n, n_eval=int(ev.sum()), cover=float(ev.mean()), dataset=info["meta"]["dataset"],
                   fast_frac=float((speed[ev] > 1.0).mean()) if ev.any() else None,
                   fail_slow=float(fail[slow].mean()) if slow.any() else None,
                   static=bool(info["meta"].get("pre_static", True)), n_reg=n_reg, n_extra=n_extra, n_guard=n_guard, n_recenter=n_recenter,
                   eR_med=q("eR", 50), et_med=q("et", 50), adds_med=q("adds", 50), add_med=q("add", 50),
                   eR_p95=q("eR", 95), et_p95=q("et", 95), eR_raw_med=q("eR_raw", 50), n_sym=len(metric.sym) - 1, dR_rel_med=q("dR_rel", 50), dt_rel_med=q("dt_rel", 50),
                   fail_frac=float(fail[ev].mean()) if ev.any() else None, lost_frac=float(lost[ev].mean()) if ev.any() else None,
                   ms_track=float(np.median(t_track) * 1000) if t_track else None,
                   views_used=float(used[ev].sum(1).mean()) if ev.any() else None)
        with open(part, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        print(f"[{ci + 1}/{nclips} {time.time() - t_all:.0f}s] {json.dumps(rec)}", flush=True)
        for e in ests:                                    # FoundationPose ghi luoi tam /tmp/<uuid>.obj (+mtl, texture)
            if e.mesh_path:
                for q in Path(e.mesh_path).parent.glob(Path(e.mesh_path).stem + "*"):
                    q.unlink(missing_ok=True)
        del ests
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
