#!/usr/bin/env bash
# Chạy cả lô như dd_palm_ws: arena (3), hocap (37), hot3d (5) task, N = 3 lần mỗi cách, rồi chấm + tổng hợp.
# Mặc định xoá kết quả cũ của từng task (giữ thiết lập camera: ditto/live, ditto_cam). RESUME=1: chạy tiếp, bỏ qua bước / lần
# chạy đã có kết quả.
cd "$(dirname "$0")/.."
for e in arena hocap hot3d; do
  echo "$(date +%F' '%T) ===== $e"
  RESUME=${RESUME:-0} bash scripts/run_batch.sh $e 3
done
echo "$(date +%F' '%T) ===== XONG CẢ LÔ"
