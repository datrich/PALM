# source ~/ditto_palm_ws/env.sh — venv Isaac Lab (runner robot) + đường dẫn workspace DITTO (+ PALM) và dữ liệu môi trường
export DITTOPALM_WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PALM_REPRO="${PALM_REPRO:-$HOME/palm_reproduce}"                        # mã PALM (riêng tư, không sửa)
export PALM_PERC="${PALM_PERC:-$HOME/palm_perc}"                               # venv nhận thức PALM + private_mano
export PALM_PYTHON="${PALM_PYTHON:-$PALM_PERC/.venv/bin/python}"
export DITTO_REPO="${DITTO_REPO:-$HOME/DITTO}"                                  # DITTO gốc (robot-learning-freiburg/DITTO)
export DITTO_DEPS="${DITTO_DEPS:-$HOME/ditto_deps}"                             # casino, flowcontrol, RAFT, cnos, hands23_detector, contact_graspnet
export DITTO_PYTHON="${DITTO_PYTHON:-$HOME/miniconda3/envs/ditto/bin/python}"   # conda ditto
export CGN_PYTHON="${CGN_PYTHON:-$HOME/miniconda3/envs/cgn/bin/python}"         # conda cgn (Contact-GraspNet TF)
export HOCAP_DATA="${HOCAP_DATA:-$HOME/hocap_ws_sim/human_data}"
export HOT3D_DATA="${HOT3D_DATA:-$HOME/hot3d_ws_sim/human_data}"
export ARENA_DATA="${ARENA_DATA:-$HOME/arena_ws_sim/human_data}"
export ISAAC_PYTHON="${ISAAC_PYTHON:-$HOME/env_isaacsim6/bin/python}"            # Isaac Sim 6.0 Python (chỉ để dựng robot: scripts/00_build_robot.py)
export OMNI_KIT_ACCEPT_EULA=YES
source "${LAB_VENV:-$HOME/fall26_envtest/.venv}/bin/activate"
export PYTHONPATH="$DITTOPALM_WS/src:${PYTHONPATH}"
