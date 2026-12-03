"""Huan luyen lai baseline 3D AffordanceNet (Deng et al., 2021) - DGCNN, thiet lap partial view - vi tac gia KHONG
cong bo trong so. Mo hinh / ham mat mat / sieu tham so lay NGUYEN tu repo goc (third_party/AffordanceNet3D, MIT):
DGCNN_Estimation k=40 emb 1024, 18 dau sigmoid; EstimationLoss (CE + Dice); SGD lr 0.01 momentum 0.9 wd 1e-4; cosine
T_max=200 eta_min 1e-3; batch 16; pc_normalize (tam + hinh cau don vi). Khac goc (ghi ro trong bao cao):
  - 1 GPU, --micro 8: tich luy gradient 2 x 8 mau = DUNG nhu goc (DataParallel 2 GPU x 8 mau, BN tung 8 mau, loss
    tren ca 16);
  - --rot so3: xoay ngau nhien SO(3) moi mau khi huan luyen (nhu thiet lap rotation-invariant cua chinh bai bao) vi vat
    cua ta nam tuy y tren ban (dao / thia nam ngang, trong PartNet dung doc);
  - danh gia val (mAP nhu utils/eval.py) moi --val-every epoch, giu ckpt_best theo mAP val (nhu Trainer goc).
CHECKPOINT: ckpt_last.pt moi --ckpt-every buoc va cuoi moi epoch (mo hinh, optimizer, scheduler, epoch, buoc trong epoch,
RNG) -> chay lai lenh = tiep tuc dung cho do (thu tu tron cua epoch sinh tu hat giong + epoch). File STOP trong work dir
-> luu va thoat sach. Uu tien tien trinh BELOW_NORMAL.
Dung (venv aff): python -I train_affnet.py --data <npz> --work <thu muc> [--epochs 200 --rot so3]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("AFFNET_REPO", Path(__file__).resolve().parents[3] / "third_party" / "AffordanceNet3D"))
AFF = ['grasp', 'contain', 'lift', 'openable', 'layable', 'sittable', 'support', 'wrap_grasp', 'pourable', 'move',
       'displaY', 'pushable', 'pull', 'listen', 'wear', 'press', 'cut', 'stab']


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_model():
    dg = load_mod("affnet_dgcnn", REPO / "models" / "dgcnn.py")
    args = argparse.Namespace(k=40, emb_dims=1024)
    return dg.DGCNN_Estimation(args, len(AFF))


def rand_so3(n: int, gen: torch.Generator) -> torch.Tensor:
    """Xoay deu tren SO(3) (quaternion chuan hoa tu phan phoi chuan)."""
    q = torch.randn(n, 4, generator=gen)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).view(n, 3, 3)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """pc_normalize cua goc cho ca batch (B, N, 3)."""
    x = x - x.mean(1, keepdim=True)
    return x / x.norm(dim=2).amax(1).view(-1, 1, 1)


def low_priority():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


@torch.no_grad()
def evaluate(model, xyz, lab, dev, bs=32, rot=None, seed=0):
    """mAP / mAUC / maIOU nhu utils/eval.py goc (moi mau x moi affordance co diem duong, roi trung binh)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    AP, AUC, IOU = [], [], []
    thr = np.linspace(0, 1, 20)
    for s in range(0, len(xyz), bs):
        x = torch.from_numpy(xyz[s:s + bs]).float()
        if rot == "so3":
            x = x @ rand_so3(len(x), gen).transpose(1, 2)
        x = normalize(x.to(dev))
        p = torch.sigmoid(model(x.permute(0, 2, 1))).permute(0, 2, 1).float().cpu().numpy()
        t = lab[s:s + bs].astype(np.float32) >= 0.5
        for i in range(len(p)):
            ap, au, io = np.full(len(AFF), np.nan), np.full(len(AFF), np.nan), np.full(len(AFF), np.nan)
            for j in range(len(AFF)):
                tt = t[i, :, j]
                if tt.sum() == 0:
                    continue
                ap[j] = average_precision_score(tt, p[i, :, j])
                au[j] = roc_auc_score(tt, p[i, :, j])
                pm = p[i, :, j][None] >= thr[:, None]
                io[j] = np.mean((pm & tt).sum(1) / (pm | tt).sum(1))
            AP.append(ap), AUC.append(au), IOU.append(io)
    model.train()
    ap, au, io = (np.nanmean(np.array(v), 0) for v in (AP, AUC, IOU))
    return dict(mAP=float(np.mean(ap)), mAUC=float(np.mean(au)), maIOU=float(np.mean(io)),
                AP={a: float(v) for a, v in zip(AFF, ap)})


def save(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="thu muc partial_{train,val}.npz (convert_affnet.py)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--tmax", type=int, default=200, help="T_max cosine (goc 200)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rot", choices=["none", "so3"], default="so3")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--val-n", type=int, default=0, help="0 = toan bo val")
    ap.add_argument("--bench", type=int, default=0, help="chi do toc do N buoc roi thoat")
    ap.add_argument("--amp", choices=["none", "bf16"], default="none", help="bf16 autocast (goc: fp32)")
    ap.add_argument("--micro", type=int, default=0, help="micro-batch (tich luy gradient); 8 = dung nhu goc DataParallel "
                                                         "2 GPU x 8 mau (BN tinh tren tung 8 mau)")
    a = ap.parse_args()
    low_priority()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    log = open(work / "train.log", "a", encoding="utf8")

    def P(s):
        s = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    dev = torch.device("cuda")
    tr = np.load(Path(a.data) / "partial_train.npz")
    xyz, lab = tr["xyz"], tr["lab"]
    va = np.load(Path(a.data) / "partial_val.npz")
    vxyz, vlab = va["xyz"], va["lab"]
    if a.val_n:
        sel = np.random.default_rng(0).choice(len(vxyz), a.val_n, replace=False)
        vxyz, vlab = vxyz[np.sort(sel)], vlab[np.sort(sel)]
    loss_mod = load_mod("affnet_loss", REPO / "loss.py")
    torch.manual_seed(a.seed)
    model = make_model().to(dev)
    crit = loss_mod.EstimationLoss()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.tmax, eta_min=1e-3)
    nb = len(xyz) // a.batch                                   # drop_last nhu goc
    st = dict(epoch=0, it=0, best=-1.0, hist=[])
    ck = work / "ckpt_last.pt"
    if ck.exists() and not a.bench:
        c = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sch.load_state_dict(c["sch"])
        st = c["state"]
        P(f"tiep tuc tu epoch {st['epoch']} buoc {st['it']}/{nb}")
    else:
        (work / "config.json").write_text(json.dumps(vars(a), indent=1), encoding="utf8")
        P(f"bat dau: {len(xyz)} mau train, {len(vxyz)} val, {nb} buoc/epoch, rot={a.rot}")

    def snapshot():
        save(ck, dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), state=st))

    model.train()
    while st["epoch"] < a.epochs:
        ep = st["epoch"]
        perm = np.random.default_rng([a.seed, ep]).permutation(len(xyz))
        gen = torch.Generator().manual_seed(a.seed * 100003 + ep)
        R = rand_so3(nb * a.batch, gen) if a.rot == "so3" else None
        t0, run_loss, n_loss = time.time(), 0.0, 0
        while st["it"] < nb:
            i = st["it"]
            idx = np.sort(perm[i * a.batch:(i + 1) * a.batch])
            x = torch.from_numpy(xyz[idx]).to(dev, non_blocking=True)
            y = torch.from_numpy(lab[idx].astype(np.float32)).to(dev, non_blocking=True)
            if R is not None:
                x = x @ R[i * a.batch:(i + 1) * a.batch].to(dev).transpose(1, 2)
            x = normalize(x)
            opt.zero_grad(set_to_none=True)
            mb = a.micro or a.batch
            loss = 0.0
            for s in range(0, a.batch, mb):              # CE (trung binh theo mau) va Dice (trung binh theo mau) tuyen
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp == "bf16"):   # tinh -> tong / so phan
                    logit = model(x[s:s + mb].permute(0, 2, 1))                                 # = loss batch day du
                pred = torch.sigmoid(logit.float()).permute(0, 2, 1).contiguous()
                part = crit(pred, y[s:s + mb]) * (mb / a.batch)
                part.backward()
                loss = loss + part.detach()
            opt.step()
            run_loss += float(loss.detach())
            n_loss += 1
            st["it"] = i + 1
            if a.bench and st["it"] == 10:
                torch.cuda.synchronize()
                t0 = time.time()
            if a.bench and st["it"] >= a.bench:
                torch.cuda.synchronize()
                dt = (time.time() - t0) / (a.bench - 10)
                P(f"BENCH {dt * 1000:.1f} ms/buoc -> {dt * nb / 60:.1f} phut/epoch, "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
                return
            if st["it"] % a.ckpt_every == 0:
                snapshot()
                P(f"ep {ep} buoc {st['it']}/{nb} loss {run_loss / n_loss:.4f} {(time.time() - t0) / n_loss * 1000:.0f} ms/buoc")
            if (work / "STOP").exists():
                snapshot()
                P("STOP: da luu, thoat")
                return
        sch.step()
        st["epoch"], st["it"] = ep + 1, 0
        rec = dict(epoch=ep + 1, loss=run_loss / max(n_loss, 1), lr=opt.param_groups[0]["lr"], sec=time.time() - t0)
        if (ep + 1) % a.val_every == 0 or ep + 1 == a.epochs:
            m = evaluate(model, vxyz, vlab, dev, rot=a.rot)
            rec.update(mAP=m["mAP"], mAUC=m["mAUC"], maIOU=m["maIOU"], AP_grasp=m["AP"]["grasp"],
                       AP_wrap=m["AP"]["wrap_grasp"])
            if m["mAP"] > st["best"]:
                st["best"] = m["mAP"]
                save(work / "ckpt_best.pt", dict(model=model.state_dict(), epoch=ep + 1, val=m))
        st["hist"].append(rec)
        snapshot()
        P(json.dumps(rec))
    (work / "DONE").write_text(json.dumps(dict(best=st["best"], epochs=a.epochs)), encoding="utf8")
    P(f"XONG, mAP val tot nhat {st['best']:.4f}")


if __name__ == "__main__":
    main()
