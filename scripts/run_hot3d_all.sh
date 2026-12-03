#!/usr/bin/env bash
# Chạy trọn môi trường hot3d (03/12/2026): render dữ liệu (~/hot3d_ws_sim, GPU riêng) -> HaMeR -> retarget -> PALM
# -> run_batch.sh hot3d 3 (DD và DD + PALM × 3). Mỗi task chạy riêng từng bước (task lỗi không chặn task khác).
# Log: results/hot3d/logs/chain_*.txt. Chạy tách khỏi terminal:
#   setsid nohup bash scripts/run_hot3d_all.sh > results/hot3d/logs/chain.txt 2>&1 &
cd "$(dirname "$0")/.."
source env.sh > /dev/null
L=results/hot3d/logs; mkdir -p $L
echo "=== render $(date)"
bash ~/hot3d_ws_sim/scripts/10_render_all.sh > $L/chain_render.txt 2>&1
TASKS=$(ls -d $HOT3D_DATA/hot3d_* | xargs -n1 basename)
echo "=== HaMeR $(date)"
for t in $TASKS; do
  [ -f work/hot3d/$t/traj_0/processed_3d/obs_righthand_3d_keypoints.npz ] && continue
  [ -f $HOT3D_DATA/$t/traj_0/depth/cam3.npz ] || { echo "$t: thiếu dữ liệu render, bỏ qua"; continue; }
  $HAMER_PYTHON scripts/1_hamer_keypoints.py --env hot3d --tasks $t >> $L/chain_hamer.txt 2>&1 || echo "$t: HaMeR lỗi"
done
grep "^\[1\] hot3d.*frame," $L/chain_hamer.txt
echo "=== retarget + PALM $(date)"
for t in $TASKS; do
  [ -f work/hot3d/$t/traj_0/processed_3d/obs_righthand_3d_keypoints.npz ] || continue
  $ISAAC_PYTHON -I scripts/2_retarget.py --env hot3d --tasks $t >> $L/chain_retarget.txt 2>&1 || echo "$t: retarget lỗi"
  $PALM_PYTHON scripts/3_palm_grasp.py --env hot3d --tasks $t >> $L/chain_palm.txt 2>&1 || echo "$t: PALM lỗi"
done
echo "=== robot $(date)"
bash scripts/run_batch.sh hot3d 3
echo "=== xong $(date)"
