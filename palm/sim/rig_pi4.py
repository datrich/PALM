"""Rig 4 D435 dat dung vi tri / huong cua rig Pi that (cameras.yaml, palm.mocap.cameras.v1): moi cap stereo Pi lay 1
camera (mac dinh cam1, cam3, cam5, cam7), thay bang D435 (RGB 640x480, fx 615, do sau canh theo RGB).
He rig = he cube AprilTag luc chup extrinsic: goc o tam cube 60 mm, z huong len -> mat ban z = -0,03 m.

Ra <palm_sim>/rig_pi4.json (render_isaac --rig) va in ban do tren mat ban: moi diem (o do cao h tren ban) duoc bao
nhieu camera nhin thay (trong khung anh co le, tam do 0,3-3 m), de chon vung dat vat.
Dung: python -m palm.sim.rig_pi4 [--yaml ...] [--cams cam1,cam3,cam5,cam7]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from palm.sim import fp_env

YAML = Path(__file__).resolve().parents[2] / "rig" / "calibration" / "cameras.yaml"   # real-rig calibration
W, H, FX = 640, 480, 615.0
TABLE_Z = -0.03
D_MIN, D_MAX = 0.3, 3.0          # m, tam do D435 (do sau canh theo RGB)


def load_rig(yaml_path, names):
    import yaml
    d = yaml.safe_load(Path(yaml_path).read_text())
    cams = []
    for n in names:
        c = d["cameras"][n]
        T = np.linalg.inv(np.array(c["T_cam_world"], float))                  # he rig <- camera (OpenCV)
        cams.append(dict(name=n, ros=c.get("ros_camera"), T_world_cam=T.tolist(), std_position_mm=c.get("std_position_mm"),
                         std_rotation_deg=c.get("std_rotation_deg")))
    return dict(source=str(yaml_path), calibration_id=d.get("calibration_id"), world_frame=d.get("world_frame"),
                table_z=TABLE_Z, W=W, H=H, K=[[FX, 0, (W - 1) / 2], [0, FX, (H - 1) / 2], [0, 0, 1]], cams=cams)


def n_views(rig, P, margin=20):
    """P (N,3) he rig -> so camera thay moi diem (trong khung anh cach mep >= margin px, do sau trong tam)."""
    K = np.array(rig["K"])
    cnt = np.zeros(len(P), int)
    for c in rig["cams"]:
        Tcw = np.linalg.inv(np.array(c["T_world_cam"]))
        pc = P @ Tcw[:3, :3].T + Tcw[:3, 3]
        z = pc[:, 2]
        uv = (pc @ K.T)[:, :2] / np.maximum(z[:, None], 1e-9)
        ok = (z > D_MIN) & (z < D_MAX) & (uv[:, 0] >= margin) & (uv[:, 0] < W - margin) & (uv[:, 1] >= margin) & (uv[:, 1] < H - margin)
        cnt += ok
    return cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", default=str(YAML))
    ap.add_argument("--cams", default="cam1,cam3,cam5,cam7")
    ap.add_argument("--out", default=str(fp_env.default_data() / "rig_pi4.json"))
    ap.add_argument("--h", type=float, default=0.06, help="m, do cao diem kiem tra tren mat ban (~ nua chieu cao coc)")
    a = ap.parse_args()
    rig = load_rig(a.yaml, a.cams.split(","))
    xs = np.arange(-0.6, 0.61, 0.02)
    ys = np.arange(-0.4, 0.91, 0.02)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, TABLE_Z + a.h)], 1)
    cnt = n_views(rig, P).reshape(X.shape)
    rig["table_map"] = dict(h=a.h, xs=xs.round(3).tolist(), ys=ys.round(3).tolist(), n_views=cnt.tolist())
    for k in range(5):
        print(f"diem thay boi >= {k} camera: {(cnt >= k).mean() * 100:5.1f} % luoi")
    four = np.argwhere(cnt == 4)
    if len(four):
        cx, cy = X[cnt == 4].mean(), Y[cnt == 4].mean()
        print(f"vung 4 camera: {len(four) * 4} cm^2, tam ({cx:.2f}, {cy:.2f}) m, x [{X[cnt == 4].min():.2f}, "
              f"{X[cnt == 4].max():.2f}], y [{Y[cnt == 4].min():.2f}, {Y[cnt == 4].max():.2f}]")
        rig["work_center"] = [round(float(cx), 3), round(float(cy), 3)]
    print("cube (0,0) duoc thay boi", int(n_views(rig, np.array([[0, 0, TABLE_Z + a.h]]))[0]), "camera")
    Path(a.out).write_text(json.dumps(rig))
    print("ghi", a.out)


if __name__ == "__main__":
    main()
