"""Chay WiLoR bang CUDA graph (bat san theo kich thuoc lo) de bo chi phi khoi chay ~hang tram kernel nho moi lan goi.

Tren Windows (driver WDDM) moi lan khoi chay kernel / dong bo dat hon Linux 2-4 lan; luot chay thuan WiLoR (ViT + MANO
+ mang tinh chinh) gan nhu chi bi gioi han boi so lan khoi chay. Bat 1 lan, phat lai (replay) moi khung.

Dieu kien bat duoc graph:
  1. WiLoR da va bang palm/sim/win/patch_wilor_graph.py (chi so list [:, [0]] -> lat cat [:, 0:1]).
  2. smplx.lbs.batch_rigid_transform dung parents[i] (tensor CUDA) lam chi so list -> dong bo GPU->CPU; thay luc chay
     bang ban dung danh sach Python (tinh 1 lan) - cung phep tinh.
Lo duoc dem (pad 0) len kich thuoc da bat gan nhat; ViT/MANO o che do eval xu ly tung mau doc lap nen phan dem khong anh
huong ket qua. Lo lon hon kich thuoc lon nhat -> chay thuong (eager).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_PARENTS: dict = {}


def _brt_safe(rot_mats, joints, parents, dtype=torch.float32):
    """Ban sao smplx.lbs.batch_rigid_transform, chi doi: duyet chuoi khop bang danh sach parents Python."""
    from smplx.lbs import transform_mat
    key = (parents.data_ptr(), parents.numel())
    pl = _PARENTS.get(key)
    if pl is None:                                   # chi xay ra o lan khoi dong (truoc khi bat graph)
        pl = _PARENTS[key] = [int(v) for v in parents.tolist()]
    joints = torch.unsqueeze(joints, dim=-1)
    rel_joints = joints.clone()
    rel_joints[:, 1:] -= joints[:, parents[1:]]
    transforms_mat = transform_mat(rot_mats.reshape(-1, 3, 3), rel_joints.reshape(-1, 3, 1)).reshape(
        -1, joints.shape[1], 4, 4)
    chain = [transforms_mat[:, 0]]
    for i in range(1, len(pl)):
        chain.append(torch.matmul(chain[pl[i]], transforms_mat[:, i]))
    transforms = torch.stack(chain, dim=1)
    posed_joints = transforms[:, :, :3, 3]
    joints_homogen = F.pad(joints, [0, 0, 0, 1])
    rel_transforms = transforms - F.pad(torch.matmul(transforms, joints_homogen), [3, 0, 0, 0, 0, 0, 0, 0])
    return posed_joints, rel_transforms


def install_graph_safe_smplx():
    import smplx.lbs
    smplx.lbs.batch_rigid_transform = _brt_safe


class GraphWiLoR:
    """forward(img (n,3,S,S) cuda float) -> dict(pred_cam (n,3), pred_keypoints_3d (n,21,3)) float32."""

    KEYS = ("pred_cam", "pred_keypoints_3d")

    def __init__(self, model, image_size: int, sizes=(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16), fp16: bool = True):
        install_graph_safe_smplx()
        self.model, self.fp16, self.sizes = model, fp16, sorted(sizes)
        self.pool = torch.cuda.graph_pool_handle()
        self.g, self.inp, self.out = {}, {}, {}
        for n in reversed(self.sizes):               # lo lon truoc: bo nho chung cua pool du cho lo nho
            self._capture(n, image_size)

    def _fwd(self, x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16, cache_enabled=False):
            o = self.model({"img": x})
        return {k: o[k].float() for k in self.KEYS}

    def _capture(self, n, S):
        x = torch.zeros(n, 3, S, S, device="cuda")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._fwd(x)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out = self._fwd(x)
        self.g[n], self.inp[n], self.out[n] = g, x, out

    def __call__(self, img):
        n = img.shape[0]
        b = next((m for m in self.sizes if m >= n), None)
        if b is None:
            return self._fwd(img)
        x = self.inp[b]
        x[:n].copy_(img)
        if b > n:
            x[n:].zero_()
        self.g[b].replay()
        return {k: v[:n].clone() for k, v in self.out[b].items()}
