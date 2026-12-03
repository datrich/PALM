"""Baseline: 3D AffordanceNet (Deng et al., 2021) DGCNN partial view HUAN LUYEN TREN NHAN CUA TA (nguoi dung yeu cau
25/11/2026), boc lai de chay trong cung khung huan luyen / danh gia (train_contact, model="affnet").

Muc dich: tach phan hon cua ours do DU LIEU (nhan cham tay nguoi tu TACO / HOT3D / ARCTIC) khoi phan do KIEN TRUC + DAU
VAO + HAM MAT MAT. Ban zero-shot (tws/aff/train_affnet.py, hoc tren 3D AffordanceNet / PartNet) khac ours ca hai mat.
Giong M1: cung doan huan luyen / val / test (fold theo vat), cung point cloud 3 view nhieu D435 (ContactSet, ladder A3 de goc
toa do va diem trung tung diem voi M1 -> bam diem dau vao khop pred_test cua M1), cung nhan 3 kenh (ngon cai / ngon khac /
long ban tay), cung tieu chi giu ckpt_best (val F1@0.2 tren 400 doan moi eval_every buoc), cung cau noi gripper va mo phong.
Giu NGUYEN theo ma goc (third_party/AffordanceNet3D, MIT):
  - DGCNN_Estimation k = 40, emb 1024, moi kenh mot dau rieng, sigmoid (utils/trainer.py);
  - dau vao CHI xyz, pc_normalize (tru trung binh, chia ban kinh lon nhat) -> khong co phap tuyen, mat do, TWS, vung tac
    dong, khong giu ti le that;
  - EstimationLoss (CE + Dice duong / am, loss.py) tren nhan mem [0, 1] nhu nhan mem cua ho;
  - SGD lr 0.01 momentum 0.9 wd 1e-4, cosine toi eta_min 1e-3 (config/dgcnn/partial_cfg.py), 200 epoch, lo 16, khong
    cat gradient, khong EMA, fp32 (dat qua CLI: --opt sgd --lr 0.01 --wd 1e-4 --warmup 0 --lr-min 0.001 --clip 0 --ema 0
    --amp none);
  - BatchNorm tinh tren tung 8 mau (micro-batch 8 x 2 = DataParallel 2 GPU x 8 mau cua goc), loss tren ca lo 16.
Khac goc (ghi ro khi bao cao): 3 dau ra (kenh cua ta) thay vi 18 affordance; cosine theo buoc thay vi theo epoch; augment
cua ContactSet (chon 2-3 view, nhieu D435, xoay quanh truc dung) thay cho du lieu partial cua ho.
Ma goc tim o $AFFNET_REPO (lab: ~/ros2_ws/taskgrasp_train/baselines/affnet/repo), mac dinh <repo>/third_party/AffordanceNet3D.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(os.environ.get("AFFNET_REPO", Path(__file__).resolve().parents[2] / "third_party" / "AffordanceNet3D"))
K_NN, EMB, MICRO, N_CH = 40, 1024, 8, 3
_MOD: dict = {}


def load_mod(name: str, path: Path):
    if name not in _MOD:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _MOD[name] = m
    return _MOD[name]


def pc_normalize(x: torch.Tensor) -> torch.Tensor:
    """pc_normalize cua goc cho ca lo (B, N, 3): tru trung binh, chia khoang cach lon nhat toi tam."""
    x = x - x.mean(1, keepdim=True)
    return x / x.norm(dim=2).amax(1).clamp_min(1e-9).view(-1, 1, 1)


class AffNetOurs(nn.Module):
    def __init__(self, micro: int = MICRO):
        super().__init__()
        dg = load_mod("affnet_dgcnn", REPO / "models" / "dgcnn.py")
        self.net = dg.DGCNN_Estimation(argparse.Namespace(k=K_NN, emb_dims=EMB), N_CH)
        self.crit = load_mod("affnet_loss", REPO / "loss.py").EstimationLoss()
        self.micro = micro

    def prob(self, b: dict) -> torch.Tensor:
        """-> (B, N, 3) xac suat. Khi huan luyen: chay tung micro-batch (BN tinh rieng moi phan, nhu DataParallel)."""
        x = pc_normalize(b["pts"].float()).transpose(1, 2).contiguous()          # (B, 3, N)
        parts = x.split(self.micro) if self.training and self.micro else (x,)
        return torch.cat([torch.sigmoid(self.net(p)) for p in parts]).transpose(1, 2)

    def loss(self, b: dict) -> torch.Tensor:
        return self.crit(self.prob(b), b["y"].float())

    @torch.no_grad()
    def predict(self, b: dict, k: int = 1, **_) -> torch.Tensor:
        return self.prob(b)[:, None]                                            # (B, 1, N, 3)
