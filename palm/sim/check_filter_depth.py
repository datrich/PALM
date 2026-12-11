"""So filter_depth_batch (torch, theo lo) voi erode_depth + bilateral_filter_depth goc (warp) cua FoundationPose tren
anh do sau D435 co nhieu that cua 1 doan render, 4 camera x vai khung. In sai khac lon nhat, ti le diem khac 0/khac,
va thoi gian. Dung: PYTHONPATH=<task_grasp_data> python -m palm.sim.check_filter_depth
"""
import json
import time

import numpy as np

from palm.sim import fp_env


def main():
    data = fp_env.default_data()
    fp_env.setup_fp()
    import torch
    from PIL import Image
    from Utils import bilateral_filter_depth, erode_depth
    from palm.sim.d435 import d435_noise
    from palm.sim.fp_multi import filter_depth_batch
    root = sorted(p for p in (data / "render" / "B").iterdir() if (p / "cams.json").exists())[0]
    n = json.loads((root / "cams.json").read_text())["n"]
    worst, nz_mis, tot = 0.0, 0, 0
    tw, tt = [], []
    for f in np.linspace(0, n - 1, 6).astype(int):
        deps = np.stack([d435_noise(np.array(Image.open(root / f"cam{k}" / "depth" / f"{f:05d}.png")), seed=int(f) * 4 + k)
                         .astype(np.float32) / 1000 for k in range(4)])
        torch.cuda.synchronize(); t0 = time.perf_counter()
        ref = torch.stack([bilateral_filter_depth(erode_depth(torch.as_tensor(d, device="cuda"), radius=2, device="cuda"),
                                                  radius=2, device="cuda") for d in deps])
        torch.cuda.synchronize(); tw.append((time.perf_counter() - t0) * 1000); t0 = time.perf_counter()
        out = filter_depth_batch(torch.as_tensor(deps, device="cuda"))
        torch.cuda.synchronize(); tt.append((time.perf_counter() - t0) * 1000)
        worst = max(worst, float((out - ref).abs().max()))
        nz_mis += int(((out > 0) != (ref > 0)).sum())
        tot += out.numel()
    print(f"sai khac lon nhat {worst * 1000:.6f} mm | diem lech 0/khac-0: {nz_mis}/{tot} | "
          f"warp {np.median(tw[1:]):.2f} ms, torch lo {np.median(tt[1:]):.2f} ms (4 camera)")
    print("KET QUA:", "GIONG" if worst < 1e-5 and nz_mis == 0 else "KHAC")


if __name__ == "__main__":
    main()
