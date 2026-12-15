"""Viết lại đường dẫn tuyệt đối trong gói dữ liệu đã giải nén cho đúng máy mới.

Gói dữ liệu (README mục 3) gồm các thư mục <root>/{arena,hocap,hot3d}_ws_sim/{human_data, assets_usd}. Các file
meta.json, cams.json, scene.json và *.usda ghi đường dẫn tuyệt đối của máy đã dựng dữ liệu
(.../<env>_ws_sim/...). Script này thay phần đứng trước `<env>_ws_sim` bằng <root>; các file khác (ảnh, depth, .npz,
USD nhị phân) không bị đụng tới. Chạy lại nhiều lần vẫn cho cùng kết quả.

  python3 scripts/relocate_data.py /đường/dẫn/DD_PALM_data [--dry_run]
"""
import argparse
import re
from pathlib import Path

ENVS = ("arena", "hocap", "hot3d")
PAT = re.compile(r"/[^\"'@\s]*?/((?:arena|hocap|hot3d)_ws_sim)(?=/)")
EXT = {".json", ".usda"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="thư mục chứa {arena,hocap,hot3d}_ws_sim sau khi giải nén")
    ap.add_argument("--dry_run", action="store_true", help="chỉ đếm, không ghi")
    a = ap.parse_args()
    root = Path(a.root).expanduser().resolve()
    envs = [e for e in ENVS if (root / f"{e}_ws_sim").is_dir()]
    if not envs:
        raise SystemExit(f"không thấy thư mục <env>_ws_sim nào trong {root}")
    n_files = n_sub = 0
    for e in envs:
        for p in (root / f"{e}_ws_sim").rglob("*"):
            if p.suffix not in EXT or not p.is_file():
                continue
            s = p.read_text(errors="strict")
            s2, k = PAT.subn(lambda m: f"{root}/{m.group(1)}", s)
            if k and s2 != s:
                n_files += 1
                n_sub += k
                if not a.dry_run:
                    p.write_text(s2)
    print(f"{'(dry run) ' if a.dry_run else ''}{n_files} file, {n_sub} đường dẫn -> {root}/<env>_ws_sim "
          f"(env: {', '.join(envs)})")
    print("Đặt trước khi source env.sh:\n" + "\n".join(
        f"  export {e.upper()}_DATA={root}/{e}_ws_sim/human_data" for e in envs)
        + f"\n  export D435_USD={root}/d435/d435_1/completed435ros.usd")


if __name__ == "__main__":
    main()
