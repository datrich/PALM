"""Baseline #8-#9: ban do AFFORDANCE 3D (khong biet tay nguoi) -> vung dan duong cho CUNG cau noi gripper cua ta.
  openad : OpenAD (Nguyen et al., IROS 2023), PointNet++ partial view, CHECKPOINT CHINH THUC (MIT), mo tu vung: truy van
           du 19 nhan cua tac gia, xac suat cham tay = P(grasp) + P(wrap_grasp) + P(lift) (softmax tren 19 nhan).
  affnet : 3D AffordanceNet (Deng et al., 2021), DGCNN partial view, HUAN LUYEN LAI bang tws/aff/train_affnet.py
           (tac gia khong cong bo trong so), xac suat = max sigmoid(grasp, wrap_grasp, lift).
  vrb    : VRB (Bahl et al., 2023), CHECKPOINT CHINH THUC (MIT), du doan diem cham tren ANH RGB that (video ego TACO,
           khung t_pre truoc luc cham, tws.vrb_prep) -> heatmap nhu inference.py -> chieu len diem nhin thay. Chi TACO
           (HOT3D / ARCTIC khong co anh RGB tren PC).
openad / affnet hoc tren PartNet (truc y huong len, dao / thia dung doc). Dau vao: dam may diem 3 view tung phan cua mau test (he G,
z huong len) -> doi truc (x, y, z) -> (x, z, -y), pc_normalize (tam + hinh cau don vi) nhu dataloader goc; lay mau lai
2048 diem (so diem cua ho) roi noi suy ve N diem cua ta bang lang gieng gan nhat. TTA: trung binh tren NROT goc xoay quanh
truc dung (vat cua ta xoay tuy y quanh truc dung so voi tu the chuan PartNet).
Kenh cua ta: ngon cai = ngon khac = a / max(a) (cau noi chon cap diem trong vung a >= 0.5 max, 2 ma kep doi xung; khong
co kenh ngon cai rieng), long ban tay = 0.
Dau ra: <run>/pred_test/<so>.npz dung dinh dang train_contact.predict_test (names, hashes, preds float16 (n, 1, N, 3)) +
config.json cua luot tham chieu + PRED_DONE -> do do bang `python -m tws.train_contact physics_bridge --name <run>`.
Dung (venv aff, PC): python -I tws/ext_affordance.py --model openad --items <goi mau> --ref-config <config.json> --run <dir>
                     (vrb: --items <thu muc tws.vrb_prep> --ckpt third_party/vrb/models/model_checkpoint_1249.pth.tar)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
TP = ROOT / "third_party"
OPENAD_LABELS = ['grasp', 'contain', 'lift', 'openable', 'layable', 'sittable', 'support', 'wrap_grasp', 'pourable',
                 'move', 'displaY', 'pushable', 'pull', 'listen', 'wear', 'press', 'cut', 'stab', 'none']
AFF = OPENAD_LABELS[:-1]
HAND = ("grasp", "wrap_grasp", "lift")
NPT = 2048


def iter_packs(d: Path):
    for f in sorted(d.glob("[0-9]*.npz")):
        yield f, np.load(f, allow_pickle=False)


def to_partnet(P: np.ndarray, yaw: float) -> np.ndarray:
    """He G (z len) -> xoay yaw quanh z -> truc PartNet (y len): (x, y, z) -> (x, z, -y); roi pc_normalize."""
    c, s = np.cos(yaw), np.sin(yaw)
    Q = P @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    Q = np.stack([Q[:, 0], Q[:, 2], -Q[:, 1]], 1)
    Q = Q - Q.mean(0)
    return Q / np.linalg.norm(Q, axis=1).max()


class OpenAD:
    def __init__(self, dev):
        sys.path.insert(0, str(TP / "OpenAD"))
        from models.openad_pn2 import OpenAD_PN2          # noqa: E402  (nap CLIP ViT-B/32 khi import)
        self.m = OpenAD_PN2(None, len(OPENAD_LABELS)).to(dev)
        sd = torch.load(TP / "OpenAD/pretrained/Checkpoints/best_model_openad_pn2_partial.t7", map_location=dev,
                        weights_only=True)
        self.m.load_state_dict(sd, strict=True)
        self.m.eval()
        self.idx = [OPENAD_LABELS.index(h) for h in HAND]

    @torch.no_grad()
    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        """X (B, 2048, 3) -> (B, 2048) xac suat cham tay."""
        lp = self.m(X.permute(0, 2, 1), OPENAD_LABELS)       # (B, 19, N) log_softmax
        return lp.exp()[:, self.idx].sum(1)


class AffNet:
    def __init__(self, dev, ckpt: Path):
        sys.path.insert(0, str(Path(__file__).resolve().parent / "aff"))
        from train_affnet import make_model                 # noqa: E402
        self.m = make_model().to(dev)
        self.m.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model"], strict=True)
        self.m.eval()
        self.idx = [AFF.index(h) for h in HAND]

    @torch.no_grad()
    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(self.m(X.permute(0, 2, 1)).float())  # (B, 18, N)
        return p[:, self.idx].amax(1)


def predict_item(model, pts: np.ndarray, nrot: int, rng: np.random.Generator, dev) -> np.ndarray:
    """-> a (N,) xac suat cham tay tren diem cua ta (trung binh TTA)."""
    sel = rng.choice(len(pts), NPT, replace=len(pts) < NPT)
    sub = pts[sel]
    X = np.stack([to_partnet(sub, 2 * np.pi * r / nrot) for r in range(nrot)]).astype(np.float32)
    p = model(torch.from_numpy(X).to(dev)).float().mean(0).cpu().numpy()
    _, nn = cKDTree(sub).query(pts)
    return p[nn]


class VRB:
    """VRB (Bahl et al., 2023): anh RGB that (tws.vrb_prep) -> 5 diem cham du doan trong khung cat -> GMM 3 thanh
    phan, lay 50 mau, Gaussian blur k = sqrt(W H) / 6 (y het inference.py) -> heatmap anh -> gia tri tai pixel (u, v) cua
    moi diem NHIN THAY (diem bi che = 0). Bo tang cuong anh luc suy luan cua demo (RandomGrayscale / ColorJitter) cho tat
    dinh. Tham so mo hinh = mac dinh demo.py."""

    def __init__(self, dev, ckpt: Path):
        sys.path.insert(0, str(TP / "vrb"))
        from networks.model import VRBModel                 # noqa: E402
        from networks.traj import TrajAffCVAE               # noqa: E402
        from torchvision import transforms
        hand_head = TrajAffCVAE(in_dim=2 * 5, hidden_dim=192, latent_dim=4, condition_dim=256, coord_dim=64, traj_len=5)
        self.m = VRBModel(src_in_features=512, num_patches=1, hidden_dim=192, hand_head=hand_head,
                          encoder_time_embed_type="sin", num_frames_input=10, resnet_type="resnet18", embed_dim=256,
                          coord_dim=64, num_heads=8, enc_depth=6, attn_kp=1, attn_kp_fc=1, n_maps=5)
        self.m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
        self.m = self.m.to(dev).eval()
        self.dev = dev
        self.tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    @torch.no_grad()
    def heat(self, img_rgb: np.ndarray, box, seed: int) -> np.ndarray:
        import cv2
        from PIL import Image
        from sklearn.mixture import GaussianMixture
        c1, r1, c2, r2 = box
        crop = img_rgb[r1:r2, c1:c2]
        _, pc = self.m.inference(self.tf(Image.fromarray(crop)).unsqueeze(0).to(self.dev), None, None)
        sm = pc[0, 0].float().cpu().numpy() * np.array([crop.shape[1], crop.shape[0]])   # (5, 2) = (cot, hang)
        cp, _ = GaussianMixture(n_components=3, covariance_type="diag", random_state=seed).fit(sm).sample(50)
        cp = cp + np.array([c1, r1])
        H, W = img_rgb.shape[:2]
        hm = np.zeros((W, H), np.float32)
        for x, y in cp:
            hm[min(max(int(x), 0), W - 1), min(max(int(y), 0), H - 1)] += 1.0
        k = int(np.sqrt(W * H) / 6.0)
        k += 1 - k % 2
        hm = cv2.GaussianBlur(hm, (k, k), 0).T
        return hm / hm.max() if hm.max() > 0 else hm


def run_vrb(a, run: Path, dev):
    import cv2
    model = VRB(dev, Path(a.ckpt))
    n = 0
    for f in sorted(Path(a.items).glob("[0-9]*.npz")):
        o = run / "pred_test" / f.name
        z = np.load(f, allow_pickle=False)
        if o.exists():
            n += len(z["names"])
            continue
        preds, off = [], z["jpg_off"]
        for j in range(len(z["names"])):
            img = cv2.cvtColor(cv2.imdecode(z["jpg"][off[j]:off[j + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            hm = model.heat(img, z["box"][j], int(z["hashes"][j]) & 0x7FFFFFFF)
            uv, vis = z["uv"][j], z["vis"][j]
            u = np.clip(np.round(uv[:, 0]).astype(int), 0, img.shape[1] - 1)
            v = np.clip(np.round(uv[:, 1]).astype(int), 0, img.shape[0] - 1)
            p = np.where(vis, hm[v, u], 0.0)
            if p.max() <= 0:                     # heatmap khong roi vao diem nhin thay nao -> ca vung nhin thay
                p = vis.astype(np.float64)
            p = p / max(p.max(), 1e-9)
            preds.append(np.stack([p, p, np.zeros_like(p)], 1)[None].astype(np.float16))
        tmp = run / "pred_test" / (f.stem + ".tmp.npz")
        np.savez_compressed(tmp, names=z["names"], hashes=z["hashes"], preds=np.stack(preds))
        os.replace(tmp, o)
        n += len(z["names"])
        print(f"  {f.name}: {n} doan", flush=True)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["openad", "affnet", "vrb"], required=True)
    ap.add_argument("--ckpt", default="", help="affnet: ckpt_best.pt cua train_affnet")
    ap.add_argument("--items", required=True)
    ap.add_argument("--ref-config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--nrot", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="chay thu: so goi dau")
    a = ap.parse_args()
    dev = torch.device("cuda")
    run = Path(a.run)
    (run / "pred_test").mkdir(parents=True, exist_ok=True)
    shutil.copy(a.ref_config, run / "config.json")
    (run / "baseline.json").write_text(json.dumps(dict(model=a.model, ckpt=a.ckpt, nrot=a.nrot, hand=HAND, npt=NPT,
                                                       items=a.items)), encoding="utf8")
    if a.model == "vrb":                         # --items = thu muc tws.vrb_prep (chi doan TACO co video ego)
        n = run_vrb(a, run, dev)
        (run / "PRED_DONE").write_text(json.dumps(dict(n=n, k=1, model=a.model)), encoding="utf8")
        print("XONG", n, flush=True)
        return
    model = OpenAD(dev) if a.model == "openad" else AffNet(dev, Path(a.ckpt))
    n = 0
    for k, (f, z) in enumerate(iter_packs(Path(a.items))):
        if a.limit and k >= a.limit:
            break
        o = run / "pred_test" / f.name
        if o.exists():
            n += len(z["names"])
            continue
        preds = []
        for j in range(len(z["names"])):
            pts = z["pts"][j].astype(np.float64)
            rng = np.random.default_rng(int(z["hashes"][j]) & 0xFFFFFFFF)
            p = predict_item(model, pts, a.nrot, rng, dev)
            p = p / max(p.max(), 1e-9)
            preds.append(np.stack([p, p, np.zeros_like(p)], 1)[None].astype(np.float16))
        tmp = run / "pred_test" / (f.stem + ".tmp.npz")
        np.savez_compressed(tmp, names=z["names"], hashes=z["hashes"], preds=np.stack(preds))
        os.replace(tmp, o)
        n += len(z["names"])
        print(f"  {f.name}: {n} doan", flush=True)
    if not a.limit:
        (run / "PRED_DONE").write_text(json.dumps(dict(n=n, k=1, model=a.model)), encoding="utf8")
    print("XONG", n, flush=True)


if __name__ == "__main__":
    main()
