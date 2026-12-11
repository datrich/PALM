"""Tong hop nhan dien vat dich (palm.sim.target_id) theo nhom: tat ca / dev / test / co vat nhieu cung loai / khong.
Chi so: ty le dung (vat chon = vat GT), GT co trong tap gia thuyet, chon nham vat nhieu, IoU mask (khung dau, trung vi
theo thoi gian, p10), ly do chon (cham / ten), khung cham. KTC 95 % bootstrap theo doan.
Dung: python -m palm.sim.agg_tid --data <palm_sim> --runs A_rigd_text,A_rigd_v1,B_rigd_v1 --clips clips_rig_full_d3.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from palm.sim import fp_env


def load(data, run):
    p = data / "target_id" / run / "summary.partial.jsonl"
    rows = {}
    for ln in p.read_text().splitlines():
        if ln.strip() and '"clip"' in ln:
            r = json.loads(ln)
            rows[r["clip"]] = r
    return rows


def ci(x, B=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [round(float(np.percentile(m, 2.5)) * 100, 1), round(float(np.percentile(m, 97.5)) * 100, 1)]


def summ(rs):
    if not rs:
        return dict(n=0)
    ok = [bool(r.get("correct")) for r in rs]
    iou = [r["iou_med"] for r in rs if r.get("iou_med") is not None]
    iou_ok = [r["iou_med"] for r in rs if r.get("iou_med") is not None and r.get("correct")]
    q = lambda x, p: round(float(np.percentile(x, p)), 3) if len(x) else None   # noqa: E731
    return dict(n=len(rs), correct=round(float(np.mean(ok)) * 100, 1), ci=ci(ok),
                gt_in_hyps=round(float(np.mean([bool(r.get("gt_in_hyps")) for r in rs])) * 100, 1),
                distractor=round(float(np.mean([bool(r.get("distractor_hit")) for r in rs])) * 100, 1),
                iou_med=q(iou, 50), iou_med_correct=q(iou_ok, 50), iou_p10_correct=q(iou_ok, 10),
                why=dict(Counter(r.get("why") for r in rs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(fp_env.default_data()))
    ap.add_argument("--runs", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    data = Path(a.data).resolve()
    cl = {c["clip"]: c for c in json.loads((data / a.clips).read_text())}
    res = {}
    for run in a.runs.split(","):
        rows = load(data, run)
        rs = [dict(r, split=cl[c]["split"], same=any(d.get("same_cat") for d in cl[c].get("distractors", [])))
              for c, r in rows.items() if c in cl]
        groups = {"all": rs, "dev": [r for r in rs if r["split"] == "dev"], "test": [r for r in rs if r["split"] == "test"],
                  "cung_loai": [r for r in rs if r["same"]], "khac_loai": [r for r in rs if not r["same"]]}
        res[run] = {g: summ(x) for g, x in groups.items()}
        res[run]["sai"] = sorted((r["clip"], r["obj"], r.get("why"), r.get("distractor_hit")) for r in rs if not r.get("correct"))
        for g in groups:
            print(run, g, json.dumps(res[run][g], ensure_ascii=False), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
