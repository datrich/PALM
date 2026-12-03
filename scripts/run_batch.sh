#!/usr/bin/env bash
# Chạy DD và DD + PALM, N lần mỗi task, xen kẽ (lần k: --seed k cho cả hai cách), rồi tổng hợp.
# Kết quả CŨ của các task được chạy sẽ bị XOÁ trước (người dùng 02/12: không giữ lần chạy cũ).
#   bash scripts/run_batch.sh <env> [N] [task ...]       env = arena | hocap | hot3d; mặc định N = 3, mọi task có dữ liệu
#   RESUME=1 bash scripts/run_batch.sh <env> ...         chạy tiếp sau khi bị ngắt (máy sập): KHÔNG xoá, chỉ chạy các lần
#                                                        chưa có metrics.json + video.mp4
# Tự bật server Pi-0 (cổng 8000) nếu chưa có (kiểm trước mỗi lần chạy) và tắt khi xong; KEEP_SERVER=1: không tắt
# (dùng khi nối nhiều batch liên tiếp).
cd "$(dirname "$0")/.."
source env.sh
ENV=$1; N=${2:-3}; shift 2 2>/dev/null
TASKS=${@:-$(python3 -c "import sys;sys.path.insert(0,'src');from ddpalm import envs;print(' '.join(t for t in envs.tasks_of('$ENV') if (envs.WS/'work'/'$ENV'/t/'traj_0/processed_3d/tcp_pose.npy').exists()))")}
L=results/$ENV/logs; mkdir -p $L
SPID=""
up() { (exec 3<>/dev/tcp/localhost/8000) 2>/dev/null; }
stop_server() {
  [ -n "$SPID" ] && { pkill -P $SPID 2>/dev/null; kill $SPID 2>/dev/null; }
  pkill -f "serve_policy.py --port 8000"
  for i in $(seq 1 60); do up || break; sleep 1; done     # chờ cổng ĐÓNG hẳn (02/12: batch sau tưởng server còn sống)
  SPID=""; echo "đã tắt server Pi-0"
}
# Server Pi-0 phải sống trước MỖI lần chạy; chết thì bật lại (client openpi chờ vô hạn -> lần chạy treo tới timeout).
ensure_server() {
  up && return 0
  echo "server Pi-0 chưa chạy -> bật"
  bash scripts/serve_pi0.sh >> $L/pi0_server.txt 2>&1 &
  SPID=$!
  for i in $(seq 1 120); do up && return 0; sleep 5; done
  echo "DỪNG: server Pi-0 không lên sau 10 phút"; exit 1
}
[ "$KEEP_SERVER" = 1 ] || trap stop_server EXIT
for t in $TASKS; do
  [ "$RESUME" = 1 ] || rm -rf results/$ENV/$t
  mkdir -p results/$ENV/$t
  cp $(python3 -c "import sys;sys.path.insert(0,'src');from ddpalm import envs;print(envs.ENVS['$ENV'])")/$t/demo_video.mp4 results/$ENV/$t/ 2>/dev/null
done
for k in $(seq 1 $N); do
  for t in $TASKS; do
    for m in dd dd_palm; do
      extra=""; [ $m = dd_palm ] && extra="--palm"
      d=results/$ENV/$t/$m/run$k
      if [ "$RESUME" = 1 ] && [ -f $d/metrics.json ] && [ -f $d/video.mp4 ]; then echo "$ENV run$k $t $m: (đã có, bỏ qua)"; continue; fi
      rm -rf $d
      ensure_server
      timeout 900 python scripts/run_robot.py --env $ENV --task $t --run $k $extra > $L/${t}_${m}_run$k.txt 2>&1
      echo "$ENV run$k $t $m: $(grep -oE 'success=[A-Za-z]+( \(PALM[^)]*\))?|DỪNG.*|Traceback.*' $L/${t}_${m}_run$k.txt | head -1)"
    done
  done
done
python3 scripts/summary.py
