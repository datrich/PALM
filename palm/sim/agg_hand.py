"""Tong hop danh gia 21 diem tay (palm.sim.eval_hand) theo G3: MPJPE trung vi <= 12 mm, p95 <= 25 mm, co tay <= 10 mm,
ti le co ket qua >= 98 % tren khung tay hien >= 2 camera, LOAI khung > 30 % dinh tay GT nam duoi mat do nhan tao (tay xuyen
qua mat ban chi co trong sim: HOT3D dat vat tren ke/be mat cao, mat do dat ngay duoi vat). Bao theo phuong an ghep (tri / lift / hyb / mv = ghep da camera co gom cum + sua trai/phai + do bu) va theo tay.
Dung: python -m palm.sim.agg_hand --data ~/palm_ws/data --runs B_wilor,B_hamer,B_rtmpose,B_mediapipe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

G3 = dict(mpjpe_med=12.0, mpjpe_p95=25.0, wrist_med=10.0, det=0.98)


UNDER_MAX = 0.3                   # loai khung > 30 % dinh tay nam duoi mat do nhan tao (tay "xuyen ban": chi co trong sim)


_UNDER = {}


def under_plane(data: Path, pas: str, clip: str, frames: np.ndarray) -> np.ndarray:
    """(F,2) ti le dinh tay MANO GT bi mat do NHAN TAO nuot: canh cu (mat phang vo han) = duoi z_support - 1 cm; canh
    palm.sim.rig_place (ban huu han + tam do, cams.json rig.table) = nam TRONG hop ban / tam do (tay buong ngoai mep ban
    van hop le)."""
    key = (pas, clip)
    if key not in _UNDER:
        info = json.loads((data / "render" / pas / clip / "cams.json").read_text())
        cz = np.load(data / "clips" / f"{clip}.npz")
        rig = info.get("rig") or {}
        if rig.get("table"):
            from palm.sim.support_geom import in_box
            S = np.array(rig["S_scene_to_rig"], float)
            boxes = [rig["table"]] + list(rig.get("patches", []))
            out = []
            for s in ("left", "right"):
                V = cz[f"{s}_verts"][frames].astype(np.float64) @ S[:3, :3].T + S[:3, 3]
                out.append(np.any([in_box(V, b, -0.005) for b in boxes], axis=0).mean(1))
            _UNDER[key] = np.stack(out, 1)
        else:
            zs = info["z_support"]
            _UNDER[key] = np.stack([(cz[f"{s}_verts"][frames][:, :, 2] < zs - 0.01).mean(1) for s in ("left", "right")], 1)
    return _UNDER[key]


def summarize(run: Path, data: Path | None = None, pas: str = "B"):
    out = {}
    n_under = 0
    for m in ("tri", "lift", "hyb", "mv"):
        mp, wr, pa, ev_n, ok_n, ms = [], [], [], 0, 0, []
        for p in sorted(run.glob("*.npz")):
            z = np.load(p)
            if f"{m}_mpjpe" not in z:
                continue
            ev = z["ev"]
            if data is not None:
                u = under_plane(data, pas, p.stem, z["frames"]) > UNDER_MAX
                if m == "tri":
                    n_under += int((ev & u).sum())
                ev = ev & ~u
            e = z[f"{m}_mpjpe"]
            ok = ev & np.isfinite(e)
            ev_n += int(ev.sum()); ok_n += int(ok.sum())
            mp.append(e[ok]); wr.append(z[f"{m}_wrist"][ok]); pa.append(z[f"{m}_pa"][ok])
        if not mp or ok_n == 0:
            continue
        mp, wr, pa = map(np.concatenate, (mp, wr, pa))
        s = dict(n_eval=ev_n, det=ok_n / max(ev_n, 1), mpjpe_med=float(np.median(mp)), mpjpe_p95=float(np.percentile(mp, 95)),
                 wrist_med=float(np.median(wr)), pa_med=float(np.median(pa)))
        s["pass"] = {k: (s[k] >= v if k == "det" else s[k] <= v) for k, v in G3.items()}
        out[m] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}
    lines = [json.loads(x) for x in (run / "summary.partial.jsonl").read_text().splitlines()[1:] if x.strip()]
    ms = [x["ms_per_view"] for x in lines if x.get("ms_per_view")]
    out["ms_per_view_med"] = round(float(np.median(ms)), 1) if ms else None
    out["n_clips"] = len(lines)
    out["excluded_under_plane"] = n_under
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    base = Path(a.data).expanduser() / "eval_hand"
    print(json.dumps({r: summarize(base / r, Path(a.data).expanduser()) for r in a.runs.split(",")}, indent=1))


if __name__ == "__main__":
    main()
