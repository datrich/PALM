#!/usr/bin/env bash
# Chạy DITTO và DITTO + PALM gốc cho một môi trường, N lần mỗi task, rồi tổng hợp.
#   bash scripts/run_batch.sh <env> [N] [task ...]        env = hocap | hot3d (| arena); mặc định N = 3, mọi task có rig4
#   RESUME=1 bash scripts/run_batch.sh ...                 chạy tiếp: không xoá, bỏ qua bước / lần chạy đã có kết quả
# Thứ tự: 2_live_snapshot (Isaac, từng task) -> 2b_render_demo_cam (Isaac, camera demo DITTO lệch 20° với live, từng task;
# work/<env>/<task>/ditto_cam/ KHÔNG bị xoá, chỉ render lại khi thiếu hoặc không khớp camera live) -> 1_ditto_demo (conda ditto,
# 1 tiến trình cho mọi task) -> 3_ditto_warp
# (conda ditto, N seed) -> 4_cgn_grasp (conda cgn, N seed) -> 5_palm (PALM gốc, venv ~/palm_perc; bỏ qua nếu đã có) -> run_robot (Isaac, xen kẽ
# ditto / ditto_palm, lần k) -> eval_grasp.py (chỉ số cầm nắm kiểu PALM) -> check_videos.py (mọi lần chạy và mọi demo đều có video) -> summary.py. Không cần server Pi-0. Kết quả CŨ của task bị XOÁ trước (không giữ lần chạy cũ).
cd "$(dirname "$0")/.."
source env.sh
ENV=$1; N=${2:-3}; shift 2 2>/dev/null
TASKS=${@:-$(python3 -c "import sys;sys.path.insert(0,'src');from dittopalm import envs;print(' '.join(envs.tasks_of('$ENV')))")}
L=results/$ENV/logs; mkdir -p $L
say() { echo "$(date +%F' '%T) $*"; }
if [ "$RESUME" != 1 ]; then
  # xoá kết quả cũ của task; giữ ditto/live (camera live) và ditto_cam/ (camera demo đặt theo camera live) = thiết lập camera
  for t in $TASKS; do rm -rf results/$ENV/$t; find work/$ENV/$t/ditto -mindepth 1 -maxdepth 1 ! -name live -exec rm -rf {} + 2>/dev/null; done
fi
for t in $TASKS; do mkdir -p results/$ENV/$t; done
# video demo: demo_video.mp4 (dữ liệu gốc, rig4) và demo_video_ditto_cam.mp4 (quay từ camera demo của DITTO) — chép lại sau bước 2b
copy_demo_videos() {
  for t in $TASKS; do
    cp $(python3 -c "import sys;sys.path.insert(0,'src');from dittopalm import envs;print(envs.ENVS['$ENV'])")/$t/demo_video.mp4 results/$ENV/$t/ 2>/dev/null
    cp work/$ENV/$t/ditto_cam/demo_cam.mp4 results/$ENV/$t/demo_video_ditto_cam.mp4 2>/dev/null
  done
}
need() { for t in $TASKS; do [ -f work/$ENV/$t/ditto/$1 ] || echo -n "$t "; done; }

for t in $TASKS; do
  [ -f work/$ENV/$t/ditto/live/cam.json ] && continue
  timeout 900 python scripts/2_live_snapshot.py --env $ENV --task $t > $L/2_live_$t.txt 2>&1
  say "2_live $t: mã $? $(grep -oE '\[2\] .*: chọn.*' $L/2_live_$t.txt | tail -1)"
done
for t in $TASKS; do
  python3 -c "import sys;sys.path.insert(0,'src');from dittopalm import envs;envs.demo_cam('$ENV','$t')" 2>/dev/null && continue
  timeout 1800 python scripts/2b_render_demo_cam.py --env $ENV --task $t > $L/2b_demo_cam_$t.txt 2>&1
  say "2b_demo_cam $t: mã $? $(grep -oE 'trục quang lệch live [0-9.]+°|thấy demo [0-9.]+' $L/2b_demo_cam_$t.txt | paste -sd' ')"
done
copy_demo_videos
T1=$(need demo_status.json)
[ -n "$T1" ] && { say "1_ditto_demo: $T1"; env -u PYTHONPATH $DITTO_PYTHON scripts/1_ditto_demo.py --env $ENV --tasks $T1 >> $L/1_ditto_demo.txt 2>&1; say "1_ditto_demo mã $?"; }
T3=$(need warp_status.json)
[ -n "$T3" ] && { say "3_ditto_warp: $T3"; env -u PYTHONPATH $DITTO_PYTHON scripts/3_ditto_warp.py --env $ENV --runs $N --tasks $T3 >> $L/3_ditto_warp.txt 2>&1; say "3_ditto_warp mã $?"; }
T4=$(need grasp_status.json)
[ -n "$T4" ] && { say "4_cgn_grasp: $T4"; env -u PYTHONPATH $CGN_PYTHON scripts/4_cgn_grasp.py --env $ENV --runs $N --tasks $T4 >> $L/4_cgn_grasp.txt 2>&1; say "4_cgn_grasp mã $?"; }
T5=$(for t in $TASKS; do [ "$PALM_RERUN" != 1 ] && [ -f work/$ENV/$t/palm_grasp.json ] || echo -n "$t "; done)
[ -n "$T5" ] && { say "5_palm (PALM gốc): $T5"; env -u PYTHONPATH $PALM_PYTHON scripts/5_palm.py --env $ENV --tasks $T5 >> $L/5_palm.txt 2>&1; say "5_palm mã $?"; }
for k in $(seq 1 $N); do
  for t in $TASKS; do
    for m in ditto ditto_palm; do
      d=results/$ENV/$t/$m/run$k
      if [ "$RESUME" = 1 ] && [ -f $d/metrics.json ]; then continue; fi
      rm -rf $d
      timeout 1200 python scripts/run_robot.py --env $ENV --task $t --mode $m --run $k > $L/${t}_${m}_run$k.txt 2>&1
      echo "$(date +%T) $ENV run$k $t $m: $(grep -oE 'KẾT QUẢ.*|DỪNG.*|Traceback.*' $L/${t}_${m}_run$k.txt | head -1 | cut -c1-200)"
      # mọi lần chạy phải có video: thiếu thì bù ngay (ảnh tĩnh ghi lý do) và báo
      python3 scripts/check_videos.py --env $ENV --tasks $t --modes $m --run $k --fill > /dev/null 2>&1 || echo "  !! $ENV $t $m run$k: THIẾU VIDEO (xem check_videos.py)"
    done
  done
done
python3 scripts/eval_grasp.py --env $ENV --tasks $TASKS >> $L/eval_grasp.txt 2>&1; say "eval_grasp mã $?"
python3 scripts/check_videos.py --env $ENV --tasks $TASKS --runs $N --fill; say "check_videos mã $? (0 = mọi kết quả đều có video)"
python3 scripts/summary.py
