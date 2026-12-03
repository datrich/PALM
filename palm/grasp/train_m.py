"""Mo hinh M (docs/05 muc 4.2): kien truc M1 (PointNet++ + FiLM TWS, 3 kenh), cung du lieu / view / nhieu / so buoc voi
cau hinh chinh M1 (m1_A3v3g05), nhung NHAN = heat quan trong GWS (m_data.ImpSet) va them FLOW_DIM kenh luong 3D tung
diem. Dung lai vong tws.train_contact.train (EMA, bf16, checkpoint + tiep tuc, heartbeat, STOP); chi thay so kenh dau vao.

  python -m palm.grasp.train_m train   --fold 1 --seed 0 [--ladder A3 | A0 --no-flow]   (ten: mg_<ladder><f|n>_f<fold>_s<seed>)
  python -m palm.grasp.train_m predict --run <ten> --part test|val    -> <run>/pred_<part>/<so>.npz (names, hashes, preds)
Ablation G4: --ladder A0 --no-flow (chi xyz + phap tuyen, goc = trong tam diem thay) tren cung nhan.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from palm.grasp import m_data as MD
from tws import build as B
from tws import contact_data as D
from tws import contact_model as CMod
from tws import train_contact as T

REF_CFG = B.ROOT / "contact_runs_3060/m1_A3v3g05_f1_s0/config.json"
RUNS = Path(os.environ.get("PALM_RUNS", Path(__file__).resolve().parents[2] / "checkpoints"))


def run_name(ladder: str, flow: bool, fold: int, seed: int) -> str:
    return f"mg_{ladder}{'f' if flow else 'n'}_f{fold}_s{seed}"


def make_cfg(fold: int, seed: int, ladder: str, name: str, steps: int) -> T.TrainCfg:
    c = json.loads(REF_CFG.read_text(encoding="utf8"))["cfg"]
    c.update(fold=fold, seed=seed, ladder=ladder, name=name, steps=steps, workers=8)
    c["data"] = dict(c["data"], ladder=ladder)
    return T.TrainCfg(**{k: tuple(v) if k == "datasets" else v for k, v in c.items()})


def patch_model(flow: bool, hand: bool = False):
    def make_model(cfg):
        dc = cfg.data_cfg()
        extra = (MD.FLOW_DIM if flow else 0) + (MD.HAND_DIM if hand else 0)
        return CMod.build(cfg.model, dc.feat_dim() + extra, dc.glob_dim(), dc.flags["tws"],
                          cfg.width, gws=(cfg.gws_cov, cfg.gws_shape, cfg.gws_dirs))
    T.make_model = make_model


def cmd_train(a):
    flow = not a.no_flow
    name = a.name or run_name(a.ladder, flow, a.fold, a.seed)
    cfg = make_cfg(a.fold, a.seed, a.ladder, name, a.steps)
    patch_model(flow, a.hand)
    sp = D.load_splits()
    ep = D.episodes(cfg.datasets)
    dc = cfg.data_cfg()
    tr = MD.ImpSet(D.select(ep, sp, cfg.fold, "train")["path"].tolist(), dc, cfg.seed, train=True, imp=a.imp, flow=flow,
                   hand=a.hand, hand_aug=a.hand_aug, perc_aug=a.perc_aug)
    va = MD.ImpSet(D.select(ep, sp, cfg.fold, "val")["path"].tolist(), dc, cfg.seed, train=False, imp=a.imp, flow=flow,
                   hand=a.hand)
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "m_args.json").write_text(json.dumps(dict(vars(a), flow=flow), indent=1))
    print(f"{name}: huan luyen {len(tr)} doan, val {len(va)}, nhan {a.imp}, luong 3D {flow}, tay {a.hand} "
          f"(tang cuong {a.hand_aug}), kieu rig {a.perc_aug}", flush=True)
    r = T.train(cfg, run, tr, va, sp["hash"], fresh=a.fresh, log=lambda s: print(s, flush=True))
    if r["status"] == "paused":
        sys.exit(3)
    (run / "TRAINED").write_text("ok")
    print("XONG huan luyen", flush=True)


@torch.no_grad()
def cmd_predict(a):
    m1 = not (RUNS / a.run / "m_args.json").exists()           # luot M1 cu (duong dan day du): ContactSet goc
    run = Path(a.run) if m1 else RUNS / a.run
    cfg, test_paths = T.load_run(run, None)
    if not m1:
        ma = json.loads((run / "m_args.json").read_text())
        patch_model(ma["flow"], ma.get("hand", False))
    if a.part == "files":                                       # danh sach doan tuy y (vd. names.txt cua thu muc canh)
        want = set(Path(a.files).read_text(encoding="utf8").split())
        ep = D.episodes(cfg.datasets)
        paths = ep[ep["file"].isin(want)]["path"].tolist()
    else:
        paths = test_paths if a.part == "test" else \
            D.select(D.episodes(cfg.datasets), D.load_splits(), cfg.fold, a.part)["path"].tolist()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(run / "ckpt_best.pt", map_location=dev, weights_only=False)
    model = T.make_model(cfg).to(dev)
    model.load_state_dict(ck["ema"])
    model.eval()
    # --item-seed: mau danh gia theo seed khac seed huan luyen (vd fold 0: canh / giai tich dung mau cua luot M1
    # tham chieu seed 2, eval_analytic.REF_RUN); trong so mo hinh khong doi, chi cach lay mau diem cua item
    iseed = cfg.seed if a.item_seed < 0 else a.item_seed
    ds = D.ContactSet(paths, cfg.data_cfg(), iseed, train=False) if m1 else \
        MD.ImpSet(paths, cfg.data_cfg(), iseed, train=False, imp=ma["imp"], flow=ma["flow"], hand=ma.get("hand", False))
    out = Path(a.out) if a.out else run / f"pred_{a.part}"
    out.mkdir(parents=True, exist_ok=True)
    for s0 in range(0, len(ds), T.SHARD):
        f = out / f"{s0 // T.SHARD:04d}.npz"
        if f.exists():
            continue
        names, hashes, preds = [], [], []
        for j in range(s0, min(s0 + T.SHARD, len(ds)), cfg.batch):
            chunk = list(range(j, min(j + cfg.batch, s0 + T.SHARD, len(ds))))
            items = [ds[i] for i in chunk]
            b = T.to_dev(D.collate(items), dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                p = model.predict(b)
            preds.append(p.float().clamp(0, 1).cpu().numpy().astype(np.float16))
            names += [Path(paths[i]).stem for i in chunk]
            hashes += [T.item_hash(it) for it in items]
        tmp = out / f".{s0 // T.SHARD:04d}.tmp"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, names=np.array(names), hashes=np.array(hashes, np.int64), preds=np.concatenate(preds))
        os.replace(tmp, f)
        print(f"  du doan {min(s0 + T.SHARD, len(ds))}/{len(ds)}", flush=True)
    (out / "DONE").write_text(str(len(ds)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict"])
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ladder", default="A3")
    ap.add_argument("--no-flow", action="store_true")
    ap.add_argument("--imp", default="gt_t0")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--name", default="")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--run", default="")
    ap.add_argument("--part", default="test", choices=["test", "val", "files"])
    ap.add_argument("--files", default="", help="predict --part files: file chua ten doan (vd. <sim>/names.txt)")
    ap.add_argument("--out", default="", help="predict: thu muc ra (mac dinh <run>/pred_<part>; luot M1 cu: dat rieng)")
    ap.add_argument("--item-seed", type=int, default=-1, help="predict: seed lay mau item (mac dinh = seed cua luot)")
    ap.add_argument("--hand", action="store_true", help="M + tay: 4 kenh tay (docs/05 muc 15)")
    ap.add_argument("--hand-aug", type=float, default=0.0, help="cuong do mo phong loi giai doan 2 khi huan luyen")
    ap.add_argument("--perc-aug", type=float, default=0.0,
                    help="xac suat item kieu nhan thuc khi huan luyen: 4 camera rig + cua so khung + nhieu chuyen dong")
    a = ap.parse_args()
    (cmd_train if a.cmd == "train" else cmd_predict)(a)


if __name__ == "__main__":
    main()
