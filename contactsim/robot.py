"""V2D (NVIDIA Video-to-Data): chuyen dong TACO da retarget sang 2 tay robot Sharpa Wave (22 khop / tay).

motion_v1.parquet (1 dong): co tay robot (vi tri + wxyz, khung the gioi V2D, z len, ban ~0.56 m), 22 goc khop
theo ten khop MJCF, pose cac vat (tool/target, wxyz) cung khung; mesh vat = mesh TACO (<ma>_cm.obj).
Tay: MJCF sharpawave cua repo video_to_data (mesh STL qua git lfs), gan vao mocap body tai co tay.
Geom va chay cua robot = group 3 (group 1 la hinh hien thi).
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from .datasets import DATA, ROOT, Part, Seq
from .hands import PARTS, SIDES

V2D = DATA / "v2d"
SHARPA = ROOT / "repos/video_to_data/robotic_grounding/source/robotic_grounding/robotic_grounding/assets/xmls/sharpawave"


def finger_of(body: str) -> int:
    for i, f in enumerate(PARTS[:5]):
        if f in body:
            return i
    return PARTS.index("palm")


def _file(name: str) -> Path:
    p = V2D / name / "motion_v1.parquet"
    return p if p.exists() else V2D / "taco" / name / "motion_v1.parquet"


def v2d_list() -> list[str]:
    return sorted({p.parent.name for p in V2D.glob("*/motion_v1.parquet")} |
                  {p.parent.name for p in V2D.glob("taco/*/motion_v1.parquet")})


def v2d_load(name: str) -> Seq:
    r = pq.read_table(_file(name)).to_pylist()[0]
    pos, quat = np.asarray(r["object_body_position"]), np.asarray(r["object_body_wxyz"])
    parts = []
    for i, (bn, mp) in enumerate(zip(r["object_body_names"], r["object_mesh_paths"])):
        T = np.tile(np.eye(4), (len(pos), 1, 1))
        T[:, :3, :3] = Rotation.from_quat(quat[:, i], scalar_first=True).as_matrix()
        T[:, :3, 3] = pos[:, i]
        parts.append(Part(bn, f"taco/{Path(mp).name.split('_')[0]}", T))
    robot = {s: dict(xml=SHARPA / f"{s}_sharpawave.xml", wrist_pos=np.asarray(r[f"robot_{s}_wrist_position"]),
                     wrist_quat=np.asarray(r[f"robot_{s}_wrist_wxyz"]), joints=list(r[f"{s}_robot_finger_joint_names"]),
                     q=np.asarray(r[f"robot_{s}_finger_joints"]), frames=np.asarray(r[f"robot_{s}_frames"]),
                     frame_names=list(r[f"{s}_robot_frame_names"])) for s in SIDES}
    return Seq("v2d", name, float(r["fps"]), parts, hands={}, robot=robot,
               extra=dict(raw_motion_file=r["raw_motion_file"], robot_name=str(r.get("robot_name", "sharpawave"))))


def add_robot_hands(spec: mujoco.MjSpec, seq: Seq, margin: float) -> list[str]:
    """Gan 2 tay Sharpa vao spec (mocap w_<side> + frame); tra ve ten cac body tay (tien to '<side>/')."""
    bodies = []
    for side in SIDES:
        rb = seq.robot[side]
        child = mujoco.MjSpec.from_file(str(rb["xml"]))
        xml_dir = Path(rb["xml"]).parent
        for me in child.meshes:
            me.file = str((xml_dir / child.meshdir / me.file).resolve())
        child.meshdir = ""
        for g in child.geoms:
            col = g.group == 3
            g.contype, g.conaffinity = (2, 0) if col else (0, 0)
            g.margin = margin if col else 0.0
        root = child.worldbody.first_body()
        for b in child.bodies:
            if b.name != "world":
                b.mass, b.inertia, b.explicitinertial = 0.01, [1e-6] * 3, True
        w = spec.worldbody.add_body(name=f"w_{side}", mocap=True)
        w.add_frame().attach_body(root, f"{side}/", "")
        bodies += [b.name for b in spec.bodies if b.name.startswith(f"{side}/")]
    return list(dict.fromkeys(bodies))
