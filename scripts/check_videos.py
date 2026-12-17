"""Kiểm MỌI kết quả đều có video (không để lần chạy nào thiếu video).

Với mỗi task trong results/<env>/:
  * demo_video.mp4        video demo gốc của dữ liệu (rig4)
  * demo_video_ditto_cam.mp4  video demo quay từ camera demo của DITTO (work/<env>/<task>/ditto_cam/demo_cam.mp4)
  * <ditto|ditto_palm>/run<k>/video.mp4   mọi lần chạy, kể cả lần không mô phỏng (video ảnh tĩnh ghi lý do) và lần gripper nổ

  python3 scripts/check_videos.py [--env hocap ...] [--runs 3]   # chỉ báo, thoát mã 1 nếu thiếu
  python3 scripts/check_videos.py --fill                         # bù video còn thiếu (ảnh tĩnh ghi lý do / chép demo_cam)
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from dittopalm import envs as E  # noqa: E402

MODES = ("ditto", "ditto_palm")


def ok_video(p):
    """File có và đọc được (ffprobe thấy ≥ 1 khung)."""
    p = Path(p)
    if not p.exists() or p.stat().st_size < 1000:
        return False
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split()[0]) >= 1
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", nargs="*", default=list(E.ENVS))
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--runs", type=int, default=3, help="số lần mỗi cách phải có (thiếu thư mục run<k> cũng tính thiếu)")
    ap.add_argument("--modes", nargs="*", default=list(MODES), help="chỉ kiểm các cách này")
    ap.add_argument("--run", type=int, default=None, help="chỉ kiểm lần này (mặc định mọi lần 1..--runs)")
    ap.add_argument("--fill", action="store_true", help="bù: chép demo_cam, làm video ảnh tĩnh cho lần chạy thiếu video")
    a = ap.parse_args()
    miss, n_ok, filled = [], 0, 0
    for env in a.env:
        rdir = E.results_dir(env)
        if not rdir.exists():
            continue
        for tdir in sorted(p for p in rdir.glob("*") if p.is_dir() and p.name != "logs"):
            task = tdir.name
            if a.tasks and task not in a.tasks:
                continue
            src = E.work_dir(env, task, create=False) / "ditto_cam" / "demo_cam.mp4"
            for name, source in (("demo_video_ditto_cam.mp4", src), ("demo_video.mp4", None)):
                if ok_video(tdir / name):
                    n_ok += 1
                elif a.fill and source is not None and source.exists():
                    shutil.copy(source, tdir / name); filled += 1
                else:
                    miss.append(f"{env}/{task}/{name}")
            for mode in a.modes:
                for k in ([a.run] if a.run else range(1, a.runs + 1)):
                    rd = tdir / mode / f"run{k}"
                    if ok_video(rd / "video.mp4"):
                        n_ok += 1
                        continue
                    if a.fill and rd.exists():
                        from dittopalm import fail_video as FV
                        if not (rd / "metrics.json").exists():     # runner bị giết (timeout / hết bộ nhớ): ghi hỏng, không im lặng
                            (rd / "metrics.json").write_text(json.dumps(dict(
                                env=env, task=task, mode=mode, run=k, fail="killed", simulated=False, objects=[],
                                fail_detail="runner không kết thúc (timeout hoặc bị giết), không có metrics.json"), indent=1, ensure_ascii=False))
                        m = json.loads((rd / "metrics.json").read_text())
                        if m.get("simulated"):                     # chạy xong mà thiếu video: KHÔNG làm ảnh "không mô phỏng" giả
                            miss.append(f"{env}/{task}/{mode}/run{k}/video.mp4 (đã mô phỏng xong: phải chạy lại)")
                            continue
                        FV.status_video(rd, env, task, mode, k, m.get("fail") or "khong_ro", m.get("fail_detail", ""))
                        filled += 1
                    else:
                        miss.append(f"{env}/{task}/{mode}/run{k}/video.mp4")
    print(f"[check_videos] có {n_ok} video" + (f", bù {filled}" if filled else "") + f", THIẾU {len(miss)}")
    for m in miss[:80]:
        print("  thiếu:", m)
    sys.exit(1 if miss else 0)


if __name__ == "__main__":
    main()
