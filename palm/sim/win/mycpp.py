"""Thay the module mycpp (C++/pybind11 + Eigen + Boost cua FoundationPose) khi chay tren Windows.

FoundationPose chi goi mot ham: mycpp.cluster_poses(angle_diff_deg, dist_diff_m, poses, symmetry_tfs) trong
estimater.make_rotation_grid (mot lan moi khi tao estimator). Day la ban sao dung thuat toan cua
mycpp/src/app/pybind_api.cpp: gom tham lam theo thu tu, pose thu i la cum moi neu KHONG co cum nao vua gan ve vi
tri (< dist_diff) vua co goc quay geodesic (sau khi nhan cur_pose voi mot phep doi xung tf) < angle_diff.
Tinh bang float32 nhu Eigen::Matrix4f. Kiem tra bang check_mycpp_shim.py (so voi ban C++ tren Linux).
Thu muc nay (palm/sim/win) phai nam tren PYTHONPATH truoc thu muc goc FoundationPose.
"""
import numpy as np


def cluster_poses(angle_diff, dist_diff, poses_in, symmetry_tfs):
    P = np.asarray(poses_in, dtype=np.float32).reshape(-1, 4, 4)
    S = np.asarray(symmetry_tfs, dtype=np.float32).reshape(-1, 4, 4)
    print(f"num original candidates = {len(P)}")
    thr = np.float32(angle_diff / 180.0 * np.pi)
    out = [P[0]]
    for i in range(1, len(P)):
        C = np.stack(out)                                            # (K,4,4) cac cum hien co
        near = np.linalg.norm(C[:, :3, 3] - P[i, :3, 3], axis=1) < dist_diff
        if near.any():
            R1 = (P[i] @ S)[:, :3, :3]                               # (M,3,3) cur_pose * tf
            tr = np.einsum("mij,kij->km", R1, C[near, :3, :3])       # trace(R1 R2^T)
            cos = np.clip((tr - 1) / 2, -1, 1)
            if (np.arccos(cos) < thr).any():
                continue
        out.append(P[i])
    print(f"num of pose after clustering: {len(out)}")
    return np.stack(out)
