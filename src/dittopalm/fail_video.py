"""Video cho MỌI lần chạy robot, kể cả lần không mô phỏng được (không để lần nào thiếu video).

  * `status_video`: lần KHÔNG mô phỏng (bước DITTO hỏng, PALM không ra tư thế, ...). Không có robot chạy nên video là ảnh tĩnh
    3 ô như video thường: trái = camera live (robot ở HOME, ảnh work/<env>/<task>/ditto/live/rgb.png), giữa = camera demo DITTO
    khung 0 (work/.../ditto_cam/cam0/rgb/00000.jpg), phải = chữ ghi RÕ "KHÔNG MÔ PHỎNG" và lý do. Không cần Isaac.
  * `crash_video`: gripper nổ giữa chừng: giữ các khung đã quay và nối thêm vài giây khung cuối có băng chữ đỏ.
  * `encode`: ffmpeg -> video.mp4 (VP9, như runner).
Mọi hàm chỉ cần numpy / PIL / ffmpeg (không import Isaac) nên gọi được trước khi bật Isaac.
"""
import json
import subprocess
import tempfile
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from dittopalm import envs as E

W_TILE, H_TILE = 480, 360
HOLD_S = 3.0           # giây của video ảnh tĩnh
BANNER_S = 2.0         # giây khung cuối có băng chữ khi gripper nổ

REASON = {
    "palm_no_pose": "PALM không ra tư thế kẹp (found = 0); không dùng grasp của DITTO thay",
    "ditto_cgn_no_feasible": "DITTO bước 4: Contact-GraspNet có grasp nhưng không cái nào qua lọc khả thi (IK / xuyên bàn)",
    "ditto_cgn_no_grasp": "DITTO bước 4: Contact-GraspNet không ra grasp nào trên mask vật",
    "ditto_mask_live_rong": "DITTO bước 4: mask vật warp sang ảnh live rỗng",
    "ditto_hands23_no_grasp": "DITTO bước 1: Hands23 không thấy tay đang cầm vật",
    "ditto_hands23_no_object": "DITTO bước 1: Hands23 thấy tay cầm nhưng không ra mask vật",
    "gripper_unstable": "mô phỏng gripper 2F-85 (mimic) nổ, runner dừng",
}


def encode(frames_dir, out_mp4, fps=15):
    """ffmpeg: frames_dir/%05d.png -> out_mp4 (VP9). Ném lỗi nếu ffmpeg hỏng (không nuốt lỗi)."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(Path(frames_dir) / "%05d.png"),
                    "-c:v", "libvpx-vp9", "-crf", "34", "-b:v", "0", "-row-mt", "1", "-cpu-used", "4", "-pix_fmt", "yuv420p",
                    str(out_mp4)], check=True)


def _tile(path, label):
    try:
        im = Image.open(path).convert("RGB").resize((W_TILE, H_TILE))
    except Exception:                                # thiếu ảnh -> ô xám, ghi chú
        im = Image.new("RGB", (W_TILE, H_TILE), (60, 60, 60))
        label += " (thiếu ảnh)"
    ImageDraw.Draw(im).text((8, 6), label, fill=(255, 255, 0), font=E.font())
    return np.asarray(im)


def _prompt(env, task):
    p = E.work_dir(env, task, create=False) / "meta.json"
    try:
        return json.loads(p.read_text()).get("prompt", "")
    except Exception:
        return ""


def status_video(out_dir, env, task, mode, run, fail, detail=""):
    """Video ảnh tĩnh cho lần không mô phỏng. Trả về đường dẫn video.mp4."""
    out_dir = Path(out_dir)
    wd = E.work_dir(env, task, create=False)
    left = _tile(wd / "ditto" / "live" / "rgb.png", "D435 ngoài (camera DITTO live), robot ở HOME")
    mid = _tile(wd / "ditto_cam" / "cam0" / "rgb" / "00000.jpg", "camera demo DITTO (khung 0)")
    info = Image.new("RGB", (W_TILE, H_TILE), (0, 0, 0))
    d = ImageDraw.Draw(info)
    y = 6
    for txt, col, size in ((f"{task}", (255, 255, 0), 14), (_prompt(env, task), (255, 255, 0), 14),
                           (f"{mode} run{run}", (255, 255, 0), 14), ("KHÔNG MÔ PHỎNG: robot không chạy lần này", (255, 90, 90), 17),
                           (f"mã lỗi: {fail}", (255, 90, 90), 14), (REASON.get(fail, ""), (255, 255, 255), 14),
                           (detail, (200, 200, 200), 13)):
        for line in textwrap.wrap(str(txt), 42) or [""]:
            d.text((8, y), line, fill=col, font=E.font(size)); y += size + 6
        y += 4
    img = np.concatenate([left, mid, np.asarray(info)], 1)
    with tempfile.TemporaryDirectory() as td:
        n = int(HOLD_S * 15)
        for i in range(n):
            Image.fromarray(img).save(Path(td) / f"{i:05d}.png")
        out = out_dir / "video.mp4"
        encode(td, out)
    return out


def crash_video(fdir, out_dir, text, fps=15):
    """Gripper nổ giữa chừng: frames đã quay trong fdir + khung cuối có băng chữ đỏ BANNER_S giây -> video.mp4, xoá fdir."""
    fdir, out_dir = Path(fdir), Path(out_dir)
    files = sorted(fdir.glob("*.png"))
    if not files:
        return None
    last = Image.open(files[-1]).convert("RGB")
    d = ImageDraw.Draw(last)
    d.rectangle([0, last.height - 70, last.width, last.height], fill=(150, 0, 0))
    for i, line in enumerate(textwrap.wrap(text, 120)[:2]):
        d.text((10, last.height - 64 + i * 26), line, fill=(255, 255, 255), font=E.font(18))
    n0 = len(files)
    for i in range(int(BANNER_S * fps)):
        last.save(fdir / f"{n0 + i:05d}.png")
    out = out_dir / "video.mp4"
    encode(fdir, out, fps)
    for f in fdir.iterdir():
        f.unlink()
    fdir.rmdir()
    return out
