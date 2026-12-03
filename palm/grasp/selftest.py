"""Kiem thu tong hop cho palm.grasp.physics (docs/05 muc 7.1) + kiem tra tren du lieu that neu co.

Chay: python -m palm.grasp.selftest            (tong hop)
      python -m palm.grasp.selftest --real     (them 1 doan TACO + 1 doan HOT3D Quest + 1 doan ARCTIC)
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from palm.grasp import physics as P

G = 9.81
L = 0.05
OK = []


def check(name: str, cond: bool, info: str = ""):
    OK.append(bool(cond))
    print(f"[{'OK ' if cond else 'LOI'}] {name}{(': ' + info) if info else ''}")


def box_contacts(which):
    """Hop canh 6 cm, z len; diem cham giua cac mat. which: chuoi ky tu x+, x-, y+, y-, z+, z-."""
    pos = {"x+": [0.03, 0, 0], "x-": [-0.03, 0, 0], "y+": [0, 0.03, 0], "y-": [0, -0.03, 0],
           "z+": [0, 0, 0.03], "z-": [0, 0, -0.03]}
    p = np.array([pos[k] for k in which], float)
    n = p / np.linalg.norm(p, axis=1, keepdims=True)
    return p, n


def frame(t, which, w, finger=None):
    p, n = box_contacts(which)
    return dict(t=t, w=np.asarray(w, float), p=p, n=n, finger=np.arange(len(p)) if finger is None else np.array(finger),
                conf=np.ones(len(p)), sigma=np.full(len(p), 0.004))


def cube_mesh(s=1.0):
    V = np.array([[x, y, z] for x in (0, s) for y in (0, s) for z in (0, s)], float)
    F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    return V, F


def synthetic():
    hold = [0, 0, G, 0, 0, 0]                    # giu yen: tay phai tao luc len = -g (tren don vi khoi luong)

    # 1. khoi luong
    V, F = cube_mesh(2.0)
    vol, com, I = P.mass_properties(V, F)
    check("khoi luong: lap phuong canh 2", abs(vol - 8) < 1e-9 and np.allclose(com, 1) and
          np.allclose(I, np.eye(3) * (2 * 2 ** 2) / 12), f"V={vol:.3f} com={com} Ixx={I[0, 0]:.4f}")
    R = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    vol2, com2, I2 = P.mass_properties(V @ R.T + [0.3, -1, 2], F)
    check("khoi luong: bat bien khi xoay + dich", abs(vol2 - vol) < 1e-9 and np.allclose(I2, R @ I @ R.T))

    # 2. kep hai ngon: chia deu, ca hai thiet yeu
    fr = [frame(t, ["x+", "x-"], hold) for t in range(10)]
    r = P.importance(fr, L)
    c = r["centers"]
    check("kep 2 ngon: kha thi", r["feas"].all())
    check("kep 2 ngon: phan luc 0.5 / 0.5", np.allclose(np.sort(c["I"]), [0.5, 0.5], atol=0.02), str(c["I"]))
    check("kep 2 ngon: ca hai thiet yeu", c["essential"].all(), str(c["loo_ratio"]))
    fr0 = fr[0]
    mm = P.distribute_minmax(fr0["p"], fr0["n"], fr0["w"], L, fr0["sigma"])
    check("kep 2 ngon: luc toi thieu (LP) ~ g / (2 mu) = 9.81, min-norm >= LP",
          abs(mm["fmax"] - 9.81) / 9.81 < 0.05 and r["fmax"][0] >= mm["fmax"] - 1e-6,
          f"LP {mm['fmax']:.2f}, min-norm {r['fmax'][0]:.2f}")

    # 3. do day + hai ben: ngon do day quan trong nhat, sigma nho nhat
    fr = [frame(t, ["z-", "x+", "x-"], hold) for t in range(10)]
    r = P.importance(fr, L)
    c = r["centers"]
    top = c[0]
    check("do day: ngon do day dung dau", int(top["finger"]) == 0 and top["I"] > 0.6, f"I={c['I']} finger={c['finger']}")
    check("do day: sigma do day nho nhat", top["sigma"] == c["sigma"].min(), f"sigma={c['sigma']}")

    # 4. diem cham thua (mat tren, chi day xuong) -> bi loai
    fr = [frame(t, ["x+", "x-", "z+"], hold) for t in range(10)]
    r = P.importance(fr, L)
    c = r["centers"]
    zt = c[c["finger"] == 2][0]
    check("cham thua mat tren: I ~ 0, bi loai", zt["I"] < 0.05 and not zt["keep"] and not zt["essential"],
          f"I={zt['I']:.3f} keep={zt['keep']}")

    # 5. bat bien khi xoay ca canh (diem, phap tuyen, wrench)
    fr0 = [frame(t, ["z-", "x+", "x-", "y+"], [1.0, 0.5, G, 0.0, 0.2, 0.0]) for t in range(6)]
    fr1 = [dict(f, p=f["p"] @ R.T, n=f["n"] @ R.T, w=np.r_[R @ f["w"][:3], R @ f["w"][3:]]) for f in fr0]
    a, b = P.importance(fr0, L), P.importance(fr1, L)
    ia = dict(zip(a["centers"]["finger"], a["centers"]["I"]))
    ib = dict(zip(b["centers"]["finger"], b["centers"]["I"]))
    err = max(abs(ia[k] - ib[k]) for k in ia)
    check("bat bien khi xoay (sai so do roi rac non 8 canh)", err < 0.05, f"max |dI| = {err:.3f}")

    # 6. gop theo thoi gian: ngon do chi xuat hien 5 khung, luc do vat tang toc len
    fr = []
    for t in range(30):
        if 10 <= t < 15:
            fr.append(frame(t, ["x+", "x-", "z-"], [0, 0, 3 * G, 0, 0, 0]))
        else:
            fr.append(frame(t, ["x+", "x-"], hold))
    r = P.importance(fr, L)
    c = r["centers"]
    zb = c[c["finger"] == 2][0]
    check("gop thoi gian: ngon do ngan han van quan trong nhat", c[0]["finger"] == 2 and zb["n_frames"] == 5,
          f"I={c['I']} finger={c['finger']}")
    r2 = P.importance([f for f in fr if not (12 <= f["t"] < 15)], L)   # chi con 2 khung co ngon do
    c2 = r2["centers"]
    check("gop thoi gian: cum < 3 khung -> I = 0", float(c2[c2["finger"] == 2][0]["I"]) == 0.0)

    # 7. khong kha thi: mot diem cham, wrench co mo men
    r = P.distribute(*box_contacts(["x+"]), np.array([0, 0, G, 0, 3.0, 0]), L)
    check("mot diem + mo men: khong kha thi", not r["feas"], f"resid={r['resid']:.3f}")

    # 8. heat
    c = np.zeros(1, P.CENTER_DT)
    c["mu"], c["n"], c["I"], c["sigma"], c["keep"] = [0, 0, 0.03], [0, 0, 1], 1.0, 0.003, True
    pts = np.array([[0, 0, 0.03], [0.003, 0, 0.03], [0, 0, 0.0302]], float)
    nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, -1]], float)
    H = P.heat(pts, nrm, c)
    check("heat: tam = 1, 1 sigma = e^-0.5, mat nguoc phap tuyen = 0",
          np.allclose(H, [1, np.exp(-0.5), 0], atol=1e-3), str(np.round(H, 3)))

    # 9. on dinh theo dieu chuan eps (1e-3 .. 1e-5)
    fr = frame(0, ["z-", "x+", "x-", "y+"], [0.5, 0.0, G, 0.0, 0.3, 0.0])
    sh = [P.distribute(fr["p"], fr["n"], fr["w"], L, sigma=fr["sigma"], eps=e)["share"] for e in (1e-3, 1e-4, 1e-5)]
    d = max(np.abs(sh[0] - sh[1]).max(), np.abs(sh[2] - sh[1]).max())
    check("phan luc on dinh khi eps doi 10x", d < 0.03, f"max |d share| = {d:.4f}")
    b = P.distribute_minmax(fr["p"], fr["n"], fr["w"], L, sigma=fr["sigma"])
    print(f"     (tham khao) min-norm {np.round(sh[1], 2)} vs min-max LP {np.round(b['share'], 2)}: LP chia deu, "
          "chi dung de tinh luc toi thieu")

    # 10. toc do
    rng = np.random.default_rng(0)
    p = rng.normal(size=(16, 3))
    p = 0.04 * p / np.linalg.norm(p, axis=1, keepdims=True)
    n = p / np.linalg.norm(p, axis=1, keepdims=True)
    t0 = time.perf_counter()
    for _ in range(50):
        P.distribute(p, n, np.array(hold, float), L, sigma=np.full(16, 0.004))
    ms = (time.perf_counter() - t0) / 50 * 1e3
    check("toc do: 16 diem cham (80 diem dat luc, 640 bien) < 20 ms / khung", ms < 20, f"{ms:.2f} ms")
    t0 = time.perf_counter()
    for _ in range(20):
        P.distribute_minmax(p, n, np.array(hold, float), L, sigma=np.full(16, 0.004))
    ms = (time.perf_counter() - t0) / 20 * 1e3
    check("toc do LP min-max: 16 diem cham < 100 ms", ms < 100, f"{ms:.2f} ms")


def real():
    from palm.grasp import gt_source as S
    ep = S.episodes()
    picks = []
    for ds, cond in (("taco", None), ("hot3d", "y"), ("arctic", None)):
        e = ep[ep["dataset"] == ds]
        if cond == "y":                                          # chuoi Quest (y len)
            import json
            from tws import build as B
            keys = [k for k in e["key"].unique()[:80]
                    if json.loads(str(np.load(B.DATA / ds / f"{k}.npz")["meta"]))["up"][1] > 0.5]
            e = e[e["key"].isin(keys)]
        if len(e):
            picks.append(e.iloc[len(e) // 2])
    for row in picks:
        t0 = time.perf_counter()
        seq = S.Sequence(row.dataset, row.key)
        sg = S.segment(seq, row)
        r = P.importance(sg["frames"], sg["L"], surf=sg["surf_b"])
        dt = time.perf_counter() - t0
        F = np.array([f["w"][:3] for f in sg["frames"]])
        fn = np.linalg.norm(F, axis=1)
        nc = np.array([len(f["p"]) for f in sg["frames"]])
        c = r["centers"]
        check(f"{row.dataset} {row.file}: so khung dang cam = episodes.csv", len(sg["t_held"]) == int(row.n_held),
              f"{len(sg['t_held'])} vs {row.n_held}")
        # trong luc trong he vat: |F| trung vi ~ g khi vat gan nhu dung yen
        check(f"{row.dataset}: |F/m| trung vi gan g", 7.0 < np.median(fn) < 14.0, f"{np.median(fn):.2f} m/s^2")
        print(f"     diem cham/khung trung vi {np.median(nc):.0f}, khung kha thi {r['feas'].mean():.0%}, "
              f"cum {len(c)} (giu {int(c['keep'].sum())}, thiet yeu {int(c['essential'].sum())}), "
              f"I dau {np.round(c['I'][:4], 2)}, ngon {c['finger'][:4]}, sigma mm {np.round(c['sigma'][:4] * 1e3, 1)}, "
              f"{dt:.1f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    synthetic()
    if a.real:
        real()
    print(f"{sum(OK)}/{len(OK)} dat")
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
