"""So cap 2 luot danh gia pose vat (cung luot render) tren CUNG cac khung (tap chinh cua luot goc: >= 2 camera thay tron
vat, trong vung lam viec): so lieu gop cua tung luot + trung vi hieu tung doan (Y - X) voi khoang tin cay bootstrap 95 %.
Dung de quyet cau hinh (vd 1 vs 2 vong tinh chinh, CUDA graph vs ban goc).
Dung: python -m palm.sim.compare_runs --data ~/palm_ws/data --base B_gt_d435_v5 --runs B_gt_d435_v5_it1,B_gt_d435_v5_g2
"""
import argparse
import json
from pathlib import Path

import numpy as np

from palm.sim.agg_objpose import load, pooled

LOI5 = ("mug_patterned", "holder_black", "dumbbell_5lb", "spoon_wooden", "bottle_mustard")   # gan doi xung truc


def boot_med(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = np.median(rng.choice(x, (n, len(x)), replace=True), 1)
    return round(float(np.median(x)), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)


def objects(data: Path, pas: str, clips):
    out = {}
    for c in clips:
        p = data / "render" / pas / c / "cams.json"
        out[c] = json.dumps(json.loads(p.read_text())["meta"]) if p.exists() else ""
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pass", dest="pas", default="B")
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    data = Path(a.data).expanduser()
    X = load(data / "eval_obj" / a.base)
    meta = objects(data, a.pas, X)
    rep = {}
    for name in a.runs.split(","):
        Y = load(data / "eval_obj" / name)
        common = sorted(set(X) & set(Y))
        frames = {c: X[c]["infull"] & X[c]["inrig"] for c in common}
        dt, dr = [], []
        for c in common:
            ev = frames[c]
            if not ev.any():
                continue
            dt.append(np.median(np.nan_to_num(Y[c]["et"][ev], nan=1e3)) - np.median(np.nan_to_num(X[c]["et"][ev], nan=1e3)))
            dr.append(np.median(np.nan_to_num(Y[c]["eR"][ev], nan=180)) - np.median(np.nan_to_num(X[c]["eR"][ev], nan=180)))
        no5 = [c for c in common if not any(s in meta.get(c, "") for s in LOI5)]
        r = dict(n_clips=len(dt),
                 base=pooled({c: X[c] for c in common}, frames), run=pooled({c: Y[c] for c in common}, frames),
                 base_no5=pooled({c: X[c] for c in no5}, {c: frames[c] for c in no5}),
                 run_no5=pooled({c: Y[c] for c in no5}, {c: frames[c] for c in no5}),
                 d_et_med_ci=boot_med(dt), d_eR_med_ci=boot_med(dr),
                 frac_clips_d_et_le_0p5mm=round(float(np.mean(np.abs(dt) <= 0.5)), 3))
        rep[name] = r
        print(f"== {name} so voi {a.base} ({r['n_clips']} doan)")
        for k in ("base", "run", "base_no5", "run_no5"):
            s = r[k]
            print(f"  {k:9s} eR {s['eR_med']:.2f} deg | et {s['et_med']:.2f} mm | ADD-S {s['adds_med']:.2f} | "
                  f"eR95 {s['eR_p95']:.1f} | et95 {s['et_p95']:.1f} | hong {s['fail'] * 100:.2f} % | track {s['ms_track_med']:.0f} ms")
        print(f"  hieu trung vi tung doan: et {r['d_et_med_ci']} mm, eR {r['d_eR_med_ci']} deg | "
              f"|d_et| <= 0.5 mm: {r['frac_clips_d_et_le_0p5mm'] * 100:.0f} % doan")
    (data / "eval_obj" / f"compare_{a.base}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
