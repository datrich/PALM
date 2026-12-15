# source ~/dd_palm_ws/env.sh — venv Isaac Lab (runner robot) + đường dẫn workspace mô hình và dữ liệu môi trường
export DDPALM_WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ISAAC_PYTHON="${ISAAC_PYTHON:-$HOME/env_isaacsim6/bin/python}"          # numpy/pxr (retarget, 00)
export HAMER_PYTHON="${HAMER_PYTHON:-$HOME/miniconda3/envs/manimo-latest/bin/python}"
export PALM_PERC="${PALM_PERC:-$HOME/palm_perc}"                               # venv + repo nhận thức PALM (WiLoR, FoundationPose, SAM 2)
export PALM_PYTHON="${PALM_PYTHON:-$PALM_PERC/.venv/bin/python}"               # chạy: env -u PYTHONPATH $PALM_PYTHON scripts/3_palm.py
export PALM_REPRO="${PALM_REPRO:-$HOME/palm_reproduce}"
export DEMODIFFUSION_DIR="${DEMODIFFUSION_DIR:-$HOME/demodiffusion}"
export ARENA_DATA="${ARENA_DATA:-$HOME/arena_ws_sim/human_data}"
export HOCAP_DATA="${HOCAP_DATA:-$HOME/hocap_ws_sim/human_data}"
export HOT3D_DATA="${HOT3D_DATA:-$HOME/hot3d_ws_sim/human_data}"
export D435_USD="${D435_USD:-$HOME/d435_import/d435_1/completed435ros.usd}"
export OMNI_KIT_ACCEPT_EULA=YES
source "${LAB_VENV:-$HOME/fall26_envtest/.venv}/bin/activate"
export PYTHONPATH="$DDPALM_WS/src:${PYTHONPATH}"
