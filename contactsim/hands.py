"""Tay MANO -> luoi theo tung khung + 16 khau cung de dua vao mo phong.

Khau j = cac dinh co trong so skinning lon nhat thuoc khop j, toa do tu the nghi v_shaped (da cong shape, chua
xoay). Pose the gioi cua khau T_j(t) = offset(t) * A_j(t) (A = bien doi tuong doi cua LBS), nen
v_world ~= T_j v_rest; chi bo qua blend shape theo tu the (sai so do bang rigid_err).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import smplx
import torch
from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

PARTS = ["thumb", "index", "middle", "ring", "pinky", "palm"]
# thu tu khop MANO trong smplx: 0 co tay, 1-3 tro, 4-6 giua, 7-9 ut, 10-12 ap ut, 13-15 cai
JOINT_PART = np.array([5, 1, 1, 1, 2, 2, 2, 4, 4, 4, 3, 3, 3, 0, 0, 0])
SEG_NAMES = ["palm"] + [f"{f}{k}" for f in ("index", "middle", "pinky", "ring", "thumb") for k in (1, 2, 3)]
SIDES = ["left", "right"]


@dataclass
class HandSeq:
    side: str
    verts: np.ndarray        # (N, 778, 3) the gioi
    faces: np.ndarray        # (1538, 3)
    T_seg: np.ndarray        # (N, 16, 4, 4) khau -> the gioi
    v_rest: np.ndarray       # (778, 3) tu the nghi (he khau)
    seg: np.ndarray          # (778,) khau cua tung dinh
    rigid_err: np.ndarray    # (N,) sai so trung binh (m) giua khau cung va LBS


def mano_layer(mano_dir: Path, side: str, flat_hand_mean: bool):
    return smplx.create(str(mano_dir / f"MANO_{side.upper()}.pkl"), "mano", use_pca=False,
                        flat_hand_mean=flat_hand_mean, is_rhand=(side == "right"))


def mano_seq(layer, side: str, rot, pose, betas, trans, center_root: bool) -> HandSeq:
    """rot (N,3), pose (N,45), betas (10,), trans (N,3).
    center_root=True (TACO, manopth center_idx=0): v = out - khop goc + trans; False (ARCTIC): v = out + trans."""
    rot, pose = torch.as_tensor(rot).float(), torch.as_tensor(pose).float()
    N = len(rot)
    b = torch.as_tensor(betas).float().reshape(1, 10)
    with torch.no_grad():
        out = layer(global_orient=rot, hand_pose=pose, betas=b.expand(N, -1))
        v_shaped = layer.v_template[None] + blend_shapes(b, layer.shapedirs)
        J = vertices2joints(layer.J_regressor, v_shaped)                          # (1,16,3)
        full = torch.cat([rot, pose], 1) + layer.pose_mean
        R = batch_rodrigues(full.reshape(-1, 3)).reshape(N, -1, 3, 3)
        _, A = batch_rigid_transform(R, J.expand(N, -1, -1).contiguous(), layer.parents)
    off = np.asarray(trans, np.float64) - (J[0, 0].numpy() if center_root else 0.0)
    verts = out.vertices.numpy() + off[:, None]
    A = A.numpy().astype(np.float64)
    A[:, :, :3, 3] += off[:, None]
    v_rest = v_shaped[0].numpy()
    seg = layer.lbs_weights.argmax(1).numpy()
    As = A[:, seg]
    rig = np.einsum("nvij,vj->nvi", As[..., :3, :3], v_rest) + As[..., :3, 3]
    err = np.linalg.norm(rig - verts, axis=2).mean(1)
    return HandSeq(side, verts.astype(np.float32), np.asarray(layer.faces, np.int64), A, v_rest, seg, err)
