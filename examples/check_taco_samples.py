"""Reproduce PALM on five TACO test episodes (CPU is enough) and compare with the reference outputs.

  python examples/check_taco_samples.py            (from the repository root; PALM_DATA defaults to ./data)

Steps
  1. D + GWS: contact importance from the demonstration (palm.grasp.run_importance) -> compare with the shipped labels.
  2. M + hand: importance predicted by the fold checkpoint that never saw the object (palm.grasp.train_m predict)
     -> compare with the reference predictions (same items: identical point hashes).
  3. Jaw selection C1 + analytic check (palm.grasp.eval_analytic) for 2F-85, Hand-E and 2F-140:
     a) with the reference predictions  -> must match the reference rows exactly;
     b) with the predictions of step 2  -> grasp found / feasible / distance to the human contact.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("PALM_DATA", str(REPO / "data"))
OUT = REPO / "examples" / "_out"
REF = REPO / "examples" / "reference"
SAMPLES = {int(k): v for k, v in json.loads((REPO / "examples" / "samples.json").read_text()).items()}
GRIP = ("2f85", "hande", "2f140")


def run(args: list[str]):
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONIOENCODING="utf8")
    r = subprocess.run([sys.executable, "-u", "-m", *args], cwd=str(REPO), env=env, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:])
        raise SystemExit(f"failed: {' '.join(args)}")


def step1():
    print("\n[1] D + GWS: contact importance from the demonstration")
    run(["palm.grasp.run_importance", "--name", "check", "--out", str(OUT / "imp")])
    ref = Path(os.environ["PALM_DATA"]) / "palm_grasp" / "imp_gt" / "gt_t0" / "taco"
    for f in sorted(x for v in SAMPLES.values() for x in v):
        a, b = np.load(OUT / "imp" / "check" / "taco" / f"{f}.npz"), np.load(ref / f"{f}.npz")
        dh = float(np.abs(a["heat"] - b["heat"]).max())
        ia, ib = np.sort(a["centers_G"]["I"])[::-1], np.sort(b["centers_G"]["I"])[::-1]
        di = float(np.abs(ia - ib).max()) if len(ia) == len(ib) else np.inf
        print(f"    {f:46s} centres {len(ia)} (ref {len(ib)})  max|dI| {di:.2e}  max|d heat| {dh:.2e}")


def step2():
    print("\n[2] M + hand: importance predicted by the checkpoint of the object's test fold")
    for f, fs in SAMPLES.items():
        lst = OUT / f"names_f{f}.txt"
        lst.write_text("\n".join(fs))
        args = ["palm.grasp.train_m", "predict", "--run", f"mh_A3f_l2r10_f{f}_s0", "--part", "files",
                "--files", str(lst), "--out", str(OUT / f"m_f{f}" / "pred_test")]
        if f == 0:                                   # fold 0 items use the sampling seed of its reference run
            args += ["--item-seed", "2"]
        run(args)
        new = np.load(sorted((OUT / f"m_f{f}" / "pred_test").glob("[0-9]*.npz"))[0])
        ref = np.load(REF / f"m_hand_pred_f{f}.npz")
        for j, n in enumerate(ref["names"]):
            k = list(new["names"]).index(n)
            same = int(new["hashes"][k]) == int(ref["hashes"][j])
            d = np.abs(new["preds"][k].astype(np.float32) - ref["preds"][j].astype(np.float32))
            print(f"    fold {f}  {str(n):46s} same points {same}  MAE {d.mean():.4f}  max {d.max():.3f}")


def select(f: int, pred_dir: Path) -> dict:
    import palm.grasp.eval_analytic as EA
    from tws import build as B
    EA._init(str(B.ROOT / EA.REF_RUN[f]), f, "test", "gt_t0", str(pred_dir))
    return {r["file"]: r for r in (EA.one(i) for i in range(len(EA._W["ds"])))}


def step3():
    print("\n[3] GWS-anchored jaw selection (C1) + analytic check")
    keys = ("found", "feas", "dh")
    for f, fs in SAMPLES.items():
        ref_rows = {json.loads(ln)["file"]: json.loads(ln)
                    for ln in (REF / f"analytic_f{f}.jsonl").read_text().splitlines() if ln.strip()}
        rp = OUT / f"ref_f{f}" / "pred_test"                  # reference predictions as a prediction shard
        rp.mkdir(parents=True, exist_ok=True)
        shutil.copy(REF / f"m_hand_pred_f{f}.npz", rp / "0000.npz")
        a = select(f, rp.parent)
        b = select(f, OUT / f"m_f{f}")
        for n in fs:
            exact = all(np.isclose(a[n].get(f"gwsC1_{g}_{k}", np.nan), ref_rows[n].get(f"gwsC1_{g}_{k}", np.nan),
                                   equal_nan=True) for g in GRIP for k in keys)
            cells = []
            for g in GRIP:
                r = b[n]
                cells.append(f"{g}: found {r.get(f'gwsC1_{g}_found', np.nan):.0f} feas {r.get(f'gwsC1_{g}_feas', np.nan):.2f}"
                             f" Dh {r.get(f'gwsC1_{g}_dh', np.nan):.1f} mm")
            print(f"    fold {f}  {n:46s} ref preds -> reference rows exact: {exact}")
            print(f"           new preds: " + " | ".join(cells))


if __name__ == "__main__":
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    step1()
    step2()
    step3()
    print("\ndone; outputs in", OUT)
