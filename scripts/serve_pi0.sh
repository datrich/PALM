#!/usr/bin/env bash
# Chạy server Pi-0 DROID (bản openpi đã sửa cho DemoDiffusion) ở cổng 8000.
#   bash scripts/serve_pi0.sh [PORT]
# Checkpoint lấy từ ~/.cache/openpi (đã tải sẵn, 12 GB); không có thì openpi tự tải từ s3://openpi-assets.
# JAX mặc định chiếm 75% VRAM -> giới hạn để Isaac Sim (09) còn chỗ render trên GPU 16 GB.
set -e
PORT="${1:-8000}"
DD="${DEMODIFFUSION_DIR:-$HOME/demodiffusion}"
cd "$DD/demodiffusion/deploy/openpi"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.55}"
CKPT="$HOME/.cache/openpi/openpi-assets/checkpoints/pi0_droid"
[ -d "$CKPT/params" ] || CKPT="s3://openpi-assets/checkpoints/pi0_droid"
exec .venv/bin/python scripts/serve_policy.py --port "$PORT" policy:checkpoint \
    --policy.config=pi0_droid --policy.dir="$CKPT"
