"""Do phu be mat vat cua rig camera (anh render Isaac): bao nhieu % be mat vat duoc camera nhin thay / co trong point
cloud D435, o khung dau (vat dung yen, truoc khi cham) va theo thoi gian. GT: luoi + pose vat cua bo du lieu.

Be mat lay mau deu theo dien tich tren luoi GT (N diem). Moi camera k, khung f:
  thay (hinh hoc)  : diem chieu vao trong anh, z > 0, |z - do sau render sach| < TOL_VIS va mask = vat (khong bi che)
  co trong D435    : co diem do that (do sau nhieu D435, palm.sim.d435) trong mask vat cach diem be mat < TOL_PC
Bao: % be mat (toan bo / bo phan mat day ap xuong ban), theo tung camera va hop 4 camera; mat do diem; sai so point
cloud so voi be mat GT; do phu theo khung. Ghi <data>/coverage/<run>__<clip>.json (+ du lieu ve 3D).
Dung: python -m palm.sim.coverage --run A_rig --clip hot3d__P0003_173ffd89__1
"""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from palm.sim import fp_env

TOL_VIS, TOL_PC = 0.004, 0.005        # m
N_SURF = 40000
DOWN_DEG = 30.0                         # mat co phap tuyen lech < 30 do so voi -z (ap xuong ban) = "day"


def load_frame(root, k, f, seed):
    from palm.sim.d435 import d435_noise
    dd = np.array(Image.open(root / f"cam{k}" / "depth" / f"{f:05d}.png"))
    m = np.array(Image.open(root / f"cam{k}" / "mask" / f"{f:05d}.png"))
    rgb = np.array(Image.open(root / f"cam{k}" / "rgb" / f"{f:05d}.jpg"))[..., :3]
    dn = d435_noise(dd, seed=seed).astype(np.float32) / 1000.0
    return dd.astype(np.float32) / 1000.0, dn, m, rgb


def project(X, Tcw, K):
    pc = X @ Tcw[:3, :3].T + Tcw[:3, 3]
    z = pc[:, 2]
    uv = (pc @ K.T)[:, :2] / np.maximum(z[:, None], 1e-9)
    return uv, z


def visible(X, Tcw, K, dclean, mask, W, H):
    uv, z = project(X, Tcw, K)
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ins = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ok = np.zeros(len(X), bool)
    i = np.flatnonzero(ins)
    d = dclean[v[i], u[i]]
    ok[i] = (mask[v[i], u[i]] == 1) & (d > 0) & (np.abs(d - z[i]) < TOL_VIS)
    return ok


def backproject(dn, mask, K, Twc, rgb=None):
    v, u = np.nonzero((mask == 1) & (dn > 0))
    z = dn[v, u]
    p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    P = p @ Twc[:3, :3].T + Twc[:3, 3]
    return P, (rgb[v, u] if rgb is not None else None)


def jpg64(img, w=320):
    im = Image.fromarray(img)
    im = im.resize((w, int(round(img.shape[0] * w / img.shape[1]))))
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=80)
    return base64.b64encode(b.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(fp_env.default_data()))
    ap.add_argument("--run", required=True, help="thu muc render/<run>")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--static", type=int, default=10, help="so khung dau (vat dung yen) gop point cloud")
    ap.add_argument("--viz_pts", type=int, default=5000, help="so diem moi camera cho ban ve 3D")
    a = ap.parse_args()
    import trimesh
    from palm.sim.eval_objpose import load_mesh
    data = Path(a.data)
    root = data / "render" / a.run / a.clip
    info = json.loads((root / "cams.json").read_text())
    K = np.array(info["K"], float)
    W, H, n = info["W"], info["H"], info["n"]
    Twc = [np.array(c["T_world_cam"], float) for c in info["cams"]]
    Tcw = [np.linalg.inv(T) for T in Twc]
    V = len(Twc)
    G = np.load(data / "clips" / f"{a.clip}.npz")["obj_T"][:n]
    mesh = load_mesh(data, info["meta"])
    rng = np.random.default_rng(0)
    S, fi = trimesh.sample.sample_surface(mesh, N_SURF, seed=0)
    Nrm = mesh.face_normals[fi]
    t_rig = np.array(info["rig"]["t_scene_to_rig"]) if info.get("rig") else np.zeros(3)

    def world(f):
        T = G[f]
        return S @ T[:3, :3].T + T[:3, 3], Nrm @ T[:3, :3].T

    # ---- khung dau (tinh): hinh hoc + point cloud D435 gop `static` khung
    X0, N0 = world(0)
    bottom = N0[:, 2] < -np.cos(np.radians(DOWN_DEG))
    vis_k, pc_k, col_k, npx = [], [], [], []
    for k in range(V):
        dcl, dn, m, rgb = load_frame(root, k, 0, seed=k)
        vis_k.append(visible(X0, Tcw[k], K, dcl, m, W, H))
        npx.append(int((m == 1).sum()))
        Ps, Cs = [], []
        for f in range(min(a.static, n)):
            dcl_f, dn_f, m_f, rgb_f = load_frame(root, k, f, seed=f * V + k)
            P, C = backproject(dn_f, m_f, K, Twc[k], rgb_f)
            Tf = G[f] @ np.linalg.inv(G[0])                    # vat gan nhu dung yen; dua ve pose khung 0 cho chac
            P = (P - Tf[:3, 3]) @ Tf[:3, :3]
            Ps.append(P); Cs.append(C)
        pc_k.append(np.concatenate(Ps)); col_k.append(np.concatenate(Cs))
    vis = np.stack(vis_k)                                      # (V, N)
    cov_geo = vis.any(0)
    # tom tat theo thoi gian se them o duoi; o day: ti le khung vat con trong tam >= 2 camera (>= 400 px)
    dense = trimesh.sample.sample_surface(mesh, 200000, seed=1)[0] @ G[0][:3, :3].T + G[0][:3, 3]
    tree_s = cKDTree(dense)
    cov_pc_k, err_k = [], []
    for k in range(V):
        P = pc_k[k]
        if len(P):
            dd, _ = cKDTree(P).query(X0, distance_upper_bound=TOL_PC)
            # chi tinh diem camera k THAY ve hinh hoc: vat thanh mong (coc), mat khuat cach mat thay < TOL_PC -> neu khong
            # loc se dem nham mat trong / mat ngoai khuat la "co du lieu"
            cov_pc_k.append(np.isfinite(dd) & vis[k])
            err_k.append(tree_s.query(P)[0])
        else:
            cov_pc_k.append(np.zeros(len(X0), bool)); err_k.append(np.array([]))
    cov_pc = np.stack(cov_pc_k).any(0)
    allerr = np.concatenate([e for e in err_k if len(e)]) if any(len(e) for e in err_k) else np.array([np.nan])

    def pct(x, sel=None):
        x = x if sel is None else x[sel]
        return round(float(x.mean()) * 100, 1)
    side = ~bottom
    res = dict(clip=a.clip, run=a.run, obj=info["meta"].get("obj_name") or info["meta"].get("mesh_key"),
               diameter_mm=round(float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])) * 1000, 1),
               bottom_frac=pct(bottom),
               frame0=dict(
                   geo_all=pct(cov_geo), geo_no_bottom=pct(cov_geo, side),
                   pc_all=pct(cov_pc), pc_no_bottom=pct(cov_pc, side),
                   per_cam=[dict(cam=info["rig"]["cams"][k] if info.get("rig") else f"cam{k}", obj_px=npx[k],
                                 geo=pct(vis[k]), pc=pct(cov_pc_k[k]),
                                 dist_m=round(float(np.linalg.norm(Twc[k][:3, 3] - X0.mean(0))), 2),
                                 pc_err_med_mm=round(float(np.median(err_k[k])) * 1000, 2) if len(err_k[k]) else None)
                            for k in range(V)],
                   n_views_hist=[pct(vis.sum(0) == j) for j in range(V + 1)],
                   pc_err_med_mm=round(float(np.nanmedian(allerr)) * 1000, 2),
                   pc_err_p95_mm=round(float(np.nanpercentile(allerr, 95)) * 1000, 2)))
    # ---- theo thoi gian (hinh hoc, moi 3 khung)
    ts = []
    for f in range(0, n, 3):
        Xf, Nf = world(f)
        vk = []
        for k in range(V):
            dcl, _, m, _ = load_frame(root, k, f, seed=0)
            vk.append(visible(Xf, Tcw[k], K, dcl, m, W, H))
        vk = np.stack(vk)
        ts.append(dict(f=f, cov=pct(vk.any(0)), n_views_ge2=pct(vk.sum(0) >= 2), cams_seeing=int((vk.any(1)).sum()),
                       dist_from_start_cm=round(float(np.linalg.norm(G[f][:3, 3] - G[0][:3, 3])) * 100, 1)))
    res["timeline"] = ts
    px = np.array(info["obj_pixels"])                          # (n, V) diem anh vat moi camera (render)
    res["frames_ge2cams_400px"] = pct((px >= 400).sum(1) >= 2)
    res["frames_any_cam"] = pct((px > 0).any(1))
    res["max_dist_from_start_cm"] = round(float(max(t["dist_from_start_cm"] for t in ts)), 1)
    hz = np.array([G[f][2, 3] for f in range(n)]) + t_rig[2]
    res["max_height_above_table_cm"] = round(float((hz.max() - (hz[0] if True else 0))) * 100, 1)
    print(json.dumps({k: v for k, v in res.items() if k != "timeline"}, indent=1))
    print("theo thoi gian (khung, do phu %, % thay >=2 cam, so cam thay, dich cm):",
          [(t["f"], t["cov"], t["n_views_ge2"], t["cams_seeing"], t["dist_from_start_cm"]) for t in ts[::5]])
    # ---- du lieu ve (he rig: tinh tien t_rig)
    sel = rng.choice(len(X0), 6000, replace=False)
    viz = dict(surface=dict(xyz=np.round(X0[sel] + t_rig, 4).tolist(), geo=cov_geo[sel].astype(int).tolist(),
                            pc=cov_pc[sel].astype(int).tolist(), bottom=bottom[sel].astype(int).tolist()),
               clouds=[], cams=[], images=[])
    for k in range(V):
        P, C = pc_k[k], col_k[k]
        if len(P) > a.viz_pts:
            j = rng.choice(len(P), a.viz_pts, replace=False)
            P, C = P[j], C[j]
        viz["clouds"].append(dict(xyz=np.round(P + t_rig, 4).tolist(), rgb=C.astype(int).tolist()))
        c = Twc[k][:3, 3] + t_rig
        corners = []
        for (u, v) in ((0, 0), (W, 0), (W, H), (0, H)):
            ray = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]) * 0.12
            corners.append((Twc[k][:3, :3] @ ray + Twc[k][:3, 3] + t_rig).round(4).tolist())
        viz["cams"].append(dict(name=res["frame0"]["per_cam"][k]["cam"], center=c.round(4).tolist(), corners=corners))
        _, _, m, rgb = load_frame(root, k, 0, seed=0)
        viz["images"].append(jpg64(rgb))
    traj = np.array([G[f][:3, 3] for f in range(n)]) + t_rig
    viz["traj"] = np.round(traj[::2], 4).tolist()
    if info.get("rig"):
        R = json.loads(Path(info["rig"]["rig"]).read_text())
        viz["table_map"] = R.get("table_map")
        viz["all_rig_cams"] = [rc["name"] for rc in R["cams"]]
    out = data / "coverage"
    out.mkdir(exist_ok=True)
    (out / f"{a.run}__{a.clip}.json").write_text(json.dumps(dict(result=res, viz=viz)))
    print("ghi", out / f"{a.run}__{a.clip}.json")


if __name__ == "__main__":
    main()
