"""Doc GT tung dataset ve mot dang chung: cac vat cung (pose theo khung) + 2 tay MANO (HandSeq).

TACO  (Hand_Poses/<bo ba>/<ma>/, Object_Poses/...): mesh *_cm.obj x0.01; pose vat (N,4,4) vat->the gioi, z len;
      tay manopth flat_hand_mean, center_idx=0; 30 fps; co video egocentric + K + extrinsic the gioi->camera.
ARCTIC (raw_seqs/<sX>/<vat>_<hanh dong>_<nn>.*.npy): vat co khop = 2 phan top/bottom (meta/object_vtemplates, mm);
      object.npy = [goc khop (rad), xoay axis-angle, dich (mm)], top xoay them quanh truc -z cua vat;
      tay smplx MANO flat_hand_mean=False, + transl (m); 30 fps.
V2D   (v2d/<chuoi>/motion_v1.parquet): TACO retarget sang tay robot Sharpa, xem robot.py.
HOT3D (hot3d/sequences/<ma>/{ground_truth,hand_data}, hot3d/assets/<uid>.glb, m): Aria + Quest, the gioi z len;
      truc thoi gian = luong RGB Aria 214-1 (Quest: moi timestamp co pose vat); tay MANO PCA 15 + hands_mean (smplx
      flat_hand_mean=False), sua shapedirs tay trai; chi giu vat duoc di chuyen (>= 2 cm hoac 10 do).
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass, field
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .hands import SIDES, HandSeq, mano_layer, mano_seq

# raw datasets root: PALM_DATASETS (default ~/taskgrasp_ws); layout <root>/datasets/{taco,arctic,hot3d}
ROOT = Path(os.environ.get("PALM_DATASETS", Path.home() / "taskgrasp_ws"))
DATA = ROOT / "datasets"
MANO_DIR = ROOT / "mano"


@dataclass
class Part:
    name: str                # tool / target (TACO), top / bottom (ARCTIC)
    mesh_key: str            # khoa tai san: "taco/061", "arctic/box_top"
    T: np.ndarray            # (N, 4, 4) phan -> the gioi


@dataclass
class Seq:
    dataset: str
    name: str                # duong dan tuong doi, vd "(cut, knife, plate)/20231013_105", "s01/box_use_01"
    fps: float
    parts: list[Part]
    hands: dict[str, HandSeq]
    exclude: list[tuple[str, str]] = field(default_factory=list)   # cap phan khong tinh va cham
    ego: dict | None = None
    extra: dict = field(default_factory=dict)
    robot: dict | None = None        # V2D: tay robot thay cho tay MANO (xem robot.py)

    @property
    def n(self) -> int:
        return len(self.parts[0].T)

    @property
    def key(self) -> str:
        return seq_key(self.name)


def seq_key(name: str) -> str:
    """Ten thu muc ket qua: "(cut, knife, plate)/20231013_105" -> "cut__knife__plate__20231013_105"."""
    return name.replace("(", "").replace(")", "").replace(", ", "__").replace(" ", "_").replace("/", "__")


def mesh_file(mesh_key: str) -> tuple[Path, float]:
    ds, k = mesh_key.split("/")
    if ds == "taco":
        return DATA / "taco/object_models_released" / f"{k}_cm.obj", 0.01
    if ds == "hot3d":
        return DATA / "hot3d/assets" / f"{k}.glb", 1.0
    obj, part = k.rsplit("_", 1)
    return DATA / "arctic/meta/object_vtemplates" / obj / f"{part}.obj", 0.001


# ---------------------------------------------------------------- TACO
def taco_list(root: Path = DATA / "taco") -> list[str]:
    return sorted(f"{d.parent.name}/{d.name}" for d in (root / "Hand_Poses").glob("*/*")
                  if (d / "right_hand.pkl").exists() and (root / "Object_Poses" / d.parent.name / d.name).is_dir())


def taco_load(name: str, root: Path = DATA / "taco", mano_dir: Path = MANO_DIR) -> Seq:
    parts = []
    for f in sorted((root / "Object_Poses" / name).glob("*.npy"), reverse=True):     # tool truoc target
        role, oid = f.stem.split("_")
        parts.append(Part(role, f"taco/{oid}", np.load(f).astype(np.float64)))
    hands = {}
    for side in SIDES:
        poses = pickle.load(open(root / "Hand_Poses" / name / f"{side}_hand.pkl", "rb"))
        beta = pickle.load(open(root / "Hand_Poses" / name / f"{side}_hand_shape.pkl", "rb"))["hand_shape"]
        ks = sorted(poses)
        th = np.stack([np.asarray(poses[k]["hand_pose"].detach().cpu(), np.float32) for k in ks])
        tr = np.stack([np.asarray(poses[k]["hand_trans"].detach().cpu(), np.float32) for k in ks])
        hands[side] = mano_seq(mano_layer(mano_dir, side, True), side, th[:, :3], th[:, 3:],
                               np.asarray(beta.detach().cpu()).reshape(10), tr, center_root=True)
    n = min([len(p.T) for p in parts] + [len(h.verts) for h in hands.values()])
    for p in parts:
        p.T = p.T[:n]
    for h in hands.values():
        _trim(h, n)
    ego = None
    E = root / "Egocentric_Camera_Parameters" / name
    if (E / "egocentric_frame_extrinsic.npy").exists():
        ego = dict(K=np.loadtxt(E / "egocentric_intrinsic.txt"), X=np.load(E / "egocentric_frame_extrinsic.npy"),
                   video=str(root / "Egocentric_RGB_Videos" / name / "color.mp4"))
    return Seq("taco", name, 30.0, parts, hands, ego=ego)


# ---------------------------------------------------------------- ARCTIC
def arctic_list(root: Path = DATA / "arctic") -> list[str]:
    return sorted(f"{p.parent.name}/{p.name[:-len('.mano.npy')]}" for p in (root / "raw_seqs").glob("*/*.mano.npy"))


def arctic_load(name: str, root: Path = DATA / "arctic", mano_dir: Path = MANO_DIR) -> Seq:
    base = root / "raw_seqs" / name
    o = np.load(f"{base}.object.npy").astype(np.float64)
    obj = Path(name).name.split("_")[0]
    Tb = np.tile(np.eye(4), (len(o), 1, 1))
    Rg = Rotation.from_rotvec(o[:, 1:4])
    Tb[:, :3, :3] = Rg.as_matrix()
    Tb[:, :3, 3] = o[:, 4:7] / 1000.0
    Tt = Tb.copy()
    Tt[:, :3, :3] = (Rg * Rotation.from_rotvec(np.outer(o[:, 0], [0.0, 0.0, -1.0]))).as_matrix()
    parts = [Part("top", f"arctic/{obj}_top", Tt), Part("bottom", f"arctic/{obj}_bottom", Tb)]
    m = np.load(f"{base}.mano.npy", allow_pickle=True).item()
    hands = {s: mano_seq(mano_layer(mano_dir, s, False), s, m[s]["rot"], m[s]["pose"], m[s]["shape"], m[s]["trans"],
                         center_root=False) for s in SIDES}
    return Seq("arctic", name, 30.0, parts, hands, exclude=[("top", "bottom")],
               extra=dict(articulation=o[:, 0], fitting_err={s: np.asarray(m[s]["fitting_err"]) for s in SIDES}))


def _trim(h: HandSeq, n: int):
    h.verts, h.T_seg, h.rigid_err = h.verts[:n], h.T_seg[:n], h.rigid_err[:n]


# ---------------------------------------------------------------- HOT3D
HOT3D = DATA / "hot3d"
HOT3D_RGB = "214-1"
MOVE_M, MOVE_DEG = 0.02, 10.0
HAND_AWAY = np.array([0.0, 0.0, -100.0])        # khung thieu pose tay: dat tay rat xa -> khong cham gi


def hot3d_list(root: Path = HOT3D) -> list[str]:
    """Chuoi co GT tay + vat (tap test HOT3D khong co)."""
    return sorted(p.parent.parent.name for p in (root / "sequences").glob("*/ground_truth/metadata.json")
                  if json.loads(p.read_text()).get("have_hand_object_pose_gt", True)
                  and (p.parent.parent / "hand_data/mano_hand_pose_trajectory.jsonl").exists())


def _hot3d_ts(seq: Path, hand_ts) -> tuple[np.ndarray, str]:
    """Truc thoi gian HOT3D: timestamp luong RGB Aria (mask_hand_pose_available) hoac, voi Quest, timestamp pose vat;
    chi giu timestamp co dong pose tay. Tra ve (ts, thiet bi)."""
    ts, mask = None, seq / "ground_truth/masks/mask_hand_pose_available.csv"
    if mask.exists():
        m = np.genfromtxt(mask, delimiter=",", skip_header=1, usecols=(0, 1), dtype=str)
        if (m[:, 1] == HOT3D_RGB).any():
            ts = np.unique(m[m[:, 1] == HOT3D_RGB, 0].astype(np.int64))
    device = "aria" if ts is not None else "quest"
    if ts is None:
        ts = np.unique(np.genfromtxt(seq / "ground_truth/dynamic_objects.csv", delimiter=",", skip_header=1,
                                     usecols=1, dtype=np.int64))
    hand_ts = set(hand_ts)
    return np.array([x for x in ts if x in hand_ts], np.int64), device


def hot3d_timestamps(name: str, root: Path = HOT3D) -> tuple[np.ndarray, str]:
    """Truc thoi gian cua hot3d_load ma khong dung tay MANO (cho camera ego)."""
    seq = root / "sequences" / name
    with open(seq / "hand_data/mano_hand_pose_trajectory.jsonl") as f:
        return _hot3d_ts(seq, (json.loads(line)["timestamp_ns"] for line in f))


def _fill(ok: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Khung thieu gia tri lay khung hop le gan nhat."""
    idx = np.flatnonzero(ok)
    near = idx[np.clip(np.searchsorted(idx, np.arange(len(ok))), 0, len(idx) - 1)]
    prev = idx[np.clip(np.searchsorted(idx, np.arange(len(ok))) - 1, 0, len(idx) - 1)]
    pick = np.where(np.abs(prev - np.arange(len(ok))) < np.abs(near - np.arange(len(ok))), prev, near)
    return x[pick]


def hot3d_load(name: str, root: Path = HOT3D, mano_dir: Path = MANO_DIR) -> Seq:
    seq = root / "sequences" / name
    meta = json.loads((seq / "ground_truth/metadata.json").read_text())
    names = dict(zip(map(str, meta["object_uids"]), meta["object_names"]))
    rows, betas = {}, None
    with open(seq / "hand_data/mano_hand_pose_trajectory.jsonl") as f:
        for line in f:
            d = json.loads(line)
            row = {}
            for k, side in (("0", "left"), ("1", "right")):
                h = d["hand_poses"].get(k)
                if h and "wrist_xform" in h and "pose" in h:
                    row[side] = (h["wrist_xform"]["q_wxyz"], h["wrist_xform"]["t_xyz"], h["pose"])
                    if betas is None and "betas" in h:
                        betas = h["betas"]
            rows[d["timestamp_ns"]] = row
    obj = np.genfromtxt(seq / "ground_truth/dynamic_objects.csv", delimiter=",", skip_header=1, dtype=np.float64)
    uid = np.genfromtxt(seq / "ground_truth/dynamic_objects.csv", delimiter=",", skip_header=1, usecols=0, dtype=str)
    ts, device = _hot3d_ts(seq, rows.keys())
    T, idx = len(ts), {x: i for i, x in enumerate(ts)}
    parts, used = [], set()
    for u in np.unique(uid):
        ok, P = np.zeros(T, bool), np.tile(np.eye(4), (T, 1, 1))
        for r in obj[uid == u]:
            i = idx.get(int(r[1]))
            if i is not None and np.isfinite(r[2:9]).all():
                ok[i] = True
                P[i, :3, 3] = r[2:5]
                P[i, :3, :3] = Rotation.from_quat(r[5:9], scalar_first=True).as_matrix()
        if ok.sum() < 2:
            continue
        P = _fill(ok, P)
        rot = np.degrees(np.linalg.norm(Rotation.from_matrix(P[0, :3, :3].T @ P[:, :3, :3]).as_rotvec(), axis=1))
        if np.linalg.norm(P[:, :3, 3] - P[0, :3, 3], axis=1).max() < MOVE_M and rot.max() < MOVE_DEG:
            continue
        nm = re.sub(r"\W+", "_", names.get(str(u), str(u))).strip("_") or str(u)
        nm = nm if nm not in used else f"{nm}_{u}"
        used.add(nm)
        parts.append(Part(nm, f"hot3d/{u}", P))
    if not parts:
        raise ValueError("khong co vat nao duoc di chuyen")
    with open(mano_dir / "MANO_RIGHT.pkl", "rb") as f:
        comps = {"right": pickle.load(f)["hands_components"][:15]}
    with open(mano_dir / "MANO_LEFT.pkl", "rb") as f:
        comps["left"] = pickle.load(f)["hands_components"][:15]
    layers = {s: mano_layer(mano_dir, s, False) for s in SIDES}
    if (layers["left"].shapedirs[:, 0, :] - layers["right"].shapedirs[:, 0, :]).abs().sum() < 1:
        layers["left"].shapedirs[:, 0, :] *= -1          # loi shapedirs tay trai cua MANO (smplx #48), nhu toolkit HOT3D
    hands, hand_ok = {}, {}
    for side in SIDES:
        ok, rot, pca, tr = np.zeros(T, bool), np.zeros((T, 3)), np.zeros((T, 15)), np.tile(HAND_AWAY, (T, 1))
        for i, x in enumerate(ts):
            r = rows[x].get(side)
            if r is not None:
                ok[i] = True
                rot[i] = Rotation.from_quat(r[0], scalar_first=True).as_rotvec()
                tr[i], pca[i] = r[1], r[2]
        hands[side] = mano_seq(layers[side], side, rot, np.asarray(pca) @ np.asarray(comps[side]),
                               np.asarray(betas, np.float64).reshape(10), tr, center_root=False)
        hand_ok[side] = ok
    fps = 1e9 / float(np.median(np.diff(ts))) if T > 1 else 30.0
    return Seq("hot3d", name, round(fps, 2), parts, hands, extra=dict(device=device, hand_ok=hand_ok, timestamps_ns=ts))


def _v2d_list():
    from .robot import v2d_list
    return v2d_list()


def _v2d_load(name: str):
    from .robot import v2d_load
    return v2d_load(name)


LOADERS = {"taco": (taco_list, taco_load), "arctic": (arctic_list, arctic_load), "v2d": (_v2d_list, _v2d_load),
           "hot3d": (hot3d_list, hot3d_load)}
