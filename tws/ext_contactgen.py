"""Baseline #2: ContactGen (Liu et al., ICCV 2023), MA + CHECKPOINT CHINH THUC (huan luyen tren GRAB), dung khong
huan luyen lai (zero-shot) tren mau test cua ta.

Giu dung cach dung trong demo.py cua ho: vat can tam theo trung binh diem, dac trung = phap tuyen, model.sample(...)
-> ban do cham (sigmoid), ban do phan tay (16 phan theo thu tu khop MANO), ban do huong (khong dung). Chi khac: dau vao
la dam may diem 3 view tung phan cua ta (phap tuyen uoc luong) thay vi 2048 diem lay mau tren mesh day du.
Doi 16 phan tay -> 3 kenh cua ta (da kiem bang dinh dau ngon MANO trong assets/hand_part_label.pkl: ngon cai 744 ->
phan 15, tro 320 -> 3, giua 443 -> 6, ap ut 555 -> 12, ut 672 -> 9, long ban tay -> 0):
  ngon cai = c * sum p[13..15],  ngon khac = c * sum p[1..12],  long ban tay = c * p[0]   (p = softmax phan tay)
K = 8 mau / doan (hat giong theo ten doan -> tat dinh), nhu so mau M2 khi so best-of-K.
Dau ra: <run>/pred_test/<so>.npz dung dinh dang train_contact.predict_test (names, hashes, preds float16 (n, K, N, 3))
+ config.json cua luot tham chieu + PRED_DONE -> cac daemon do do tren 3060 cham nhu mo hinh cua ta.
Dung: CUDA_VISIBLE_DEVICES=1 python -m tws.ext_contactgen --items <goi mau> --ref-config <config.json> --run <thu muc>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("CGEN_REPO", Path.home() / "ros2_ws/taskgrasp_train/baselines/repos/contactgen"))
K, SHARD = 8, 64
THUMB, FINGERS, PALM = slice(13, 16), slice(1, 13), 0


def to_channels(contacts: torch.Tensor, partition: torch.Tensor) -> torch.Tensor:
    """contacts (B, N, 1) xac suat cham, partition (B, N, 16) logit -> (B, N, 3) ngon cai / ngon khac / long ban tay."""
    p = partition.softmax(-1)
    c = contacts[..., 0]
    return torch.stack([c * p[..., THUMB].sum(-1), c * p[..., FINGERS].sum(-1), c * p[..., PALM]], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--ref-config", required=True, help="config.json cua luot tham chieu (de daemon dung lai mau)")
    ap.add_argument("--run", required=True, help="thu muc luot dau ra (vd .../contact_runs/cgen_A3v3_f1_s0)")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    from contactgen.model import ContactGenModel
    from contactgen.utils.cfg_parser import Config
    cwd = os.getcwd()
    os.chdir(REPO)                                     # Config / checkpoint dung duong dan tuong doi nhu demo.py
    cfg = Config(default_cfg_path="contactgen/configs/default.yaml")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ContactGenModel(cfg).to(dev)
    model.load_state_dict(torch.load("checkpoint/checkpoint.pt", map_location=dev)["state_dict"], strict=True)
    model.eval()
    os.chdir(cwd)
    run = Path(a.run)
    (run / "pred_test").mkdir(parents=True, exist_ok=True)
    shutil.copy(a.ref_config, run / "config.json")
    n_items = 0
    for f in sorted(Path(a.items).glob("[0-9]*.npz")):
        o = run / "pred_test" / f.name
        z = np.load(f, allow_pickle=False)
        n_items += len(z["names"])
        if o.exists():
            continue
        preds = []
        for j, name in enumerate(z["names"]):
            v = torch.as_tensor(z["pts"][j], dtype=torch.float32)
            v = (v - v.mean(0)).to(dev)[None].repeat(K, 1, 1)
            vn = torch.as_tensor(z["nrm"][j], dtype=torch.float32).to(dev)[None].repeat(K, 1, 1)
            np.random.seed(zlib.crc32(str(name).encode()))            # model.sample lay mau tiem an bang np.random
            with torch.no_grad():
                contacts, partition, _ = model.sample(v, vn)
            preds.append(to_channels(contacts, partition).clamp(0, 1).cpu().numpy().astype(np.float16))
        tmp = run / "pred_test" / f"{f.stem}.tmp.npz"
        np.savez_compressed(tmp, names=z["names"], hashes=z["hashes"].astype(np.int64), preds=np.stack(preds))
        os.replace(tmp, o)
        print(f"  {f.name}", flush=True)
    (run / "PRED_DONE").write_text(json.dumps(dict(n=n_items, k=K, shards=len(list((run / "pred_test").glob(
        "[0-9]*.npz"))), baseline="ContactGen (ICCV 2023) zero-shot, checkpoint goc")), encoding="utf8")
    print("XONG", n_items, "doan", flush=True)


if __name__ == "__main__":
    main()
