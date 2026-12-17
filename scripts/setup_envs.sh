#!/usr/bin/env bash
# Cài 2 môi trường conda cho workspace DITTO (+ PALM):
#   ditto : DITTO gốc (~/DITTO) + casino, flowcontrol/RAFT, Hands23 (detectron2), CNOS (SAM vit_h + DINOv2), LoFTR (kornia)
#   cgn   : Contact-GraspNet gốc (NVlabs, TensorFlow) + pointnet2 tf_ops tự build
# Repo phụ thuộc clone ở ~/ditto_deps. Chạy lại được: bước nào đã xong thì bỏ qua.
#   nice -n 15 bash scripts/setup_envs.sh [ditto|cgn|all] > work/logs/setup_envs.txt 2>&1
# Khác bản gốc (README DITTO dùng torch cu117; CGN dùng TF 2.2 + CUDA 10.1): GPU RTX 4070 Ti SUPER (sm_89) cần
# torch cu121 và TF 2.15 (CUDA 12); code và trọng số giữ nguyên.

WHAT=${1:-all}
source ~/miniconda3/etc/profile.d/conda.sh
DEPS=~/ditto_deps
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=4
step() { echo; echo "=== $(date +%T) $*"; }

if [ "$WHAT" = ditto ] || [ "$WHAT" = all ]; then
  conda env list | grep -q "^ditto " || { step "tạo conda ditto"; conda create -y -n ditto "python=3.10.*=h*" -c defaults --override-channels; }  # ép CPython (conda có thể chọn nhầm graalpy)
  conda activate ditto
  python -c "import torch" 2>/dev/null || { step torch; pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121; }
  step "gói pip của requirements.txt DITTO (trừ detectron2/casino/Zed2Utils/cnos: cài riêng bên dưới)"
  pip install "numpy<2" tyro seaborn open3d ipympl kornia==0.7.1 tqdm scikit-image opencv-python-headless spatialmath-python \
      pyyaml hydra-core omegaconf matplotlib "pillow<10" parso imageio scikit-learn ruamel_yaml
  python -c "import detectron2" 2>/dev/null || { step "detectron2 (build, sm_89)"; pip install "setuptools<70"; pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"; }
  python -c "import casino" 2>/dev/null || { step casino; pip install -e $DEPS/casino; }
  python -c "import segment_anything" 2>/dev/null || { step segment_anything; pip install 'git+https://github.com/facebookresearch/segment-anything.git'; }
  # CNOS (environment.yml của nó): pytorch-lightning 1.8.1 có metadata cũ -> cần pip < 24.1
  python -m pip install "pip<24.1"
  pip install "pytorch-lightning==1.8.1" "torchmetrics==0.10.3" distinctipy pandas hydra-colorlog trimesh "numpy<2"
  python -c "import CNOS" 2>/dev/null || { step "CNOS (nhánh package)"; pip install --no-build-isolation --no-deps $DEPS/cnos; }
  [ -d $DEPS/RAFT ] || git clone --depth 1 -b feature/package https://github.com/kwikwag/RAFT.git $DEPS/RAFT
  python -c "import raft" 2>/dev/null || { step RAFT; pip install -e $DEPS/RAFT --no-deps; }
  [ -f $DEPS/RAFT/models/raft-things.pth ] || { step "trọng số RAFT"; (cd $DEPS/RAFT && bash download_models.sh); }
  python -c "import flow_control" 2>/dev/null || { step flowcontrol; pip install -e $DEPS/flowcontrol --no-deps; }
  python -c "import DITTO" 2>/dev/null || { step DITTO; pip install -e ~/DITTO --no-deps; }
  mkdir -p ~/DITTO/data/sam_checkpoints
  [ -f ~/DITTO/data/sam_checkpoints/sam_vit_h_4b8939.pth ] || { step "SAM vit_h"; wget -q -O ~/DITTO/data/sam_checkpoints/sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth; }
  mkdir -p $DEPS/hands23_detector/model_weights
  [ -f $DEPS/hands23_detector/model_weights/model_hands23.pth ] || { step "trọng số Hands23"; wget -q -O $DEPS/hands23_detector/model_weights/model_hands23.pth https://fouheylab.eecs.umich.edu/~dandans/projects/hands23/model_weights/model_hands23.pth; }
  step "DINOv2 vitl14 (torch.hub, CNOS dùng)"
  python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')" 2>&1 | tail -2
  conda deactivate
fi

if [ "$WHAT" = cgn ] || [ "$WHAT" = all ]; then
  conda env list | grep -q "^cgn " || { step "tạo conda cgn"; conda create -y -n cgn "python=3.10.*=h*" -c defaults --override-channels; }
  conda activate cgn
  python -c "import tensorflow" 2>/dev/null || { step "tensorflow 2.15 (CUDA 12)"; pip install "tensorflow[and-cuda]==2.15.1"; }
  pip install "numpy<2" scipy pyyaml trimesh opencv-python-headless tqdm gdown matplotlib pyrender
  CG=$DEPS/contact_graspnet
  if [ ! -f $CG/pointnet2/tf_ops/sampling/.built_tf215 ]; then
    step "build pointnet2 tf_ops cho TF 2.15 / sm_89 (bản gốc: compile_pointnet_tfops.sh, c++11 -> c++17)"
    TF_CFLAGS=$(python -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_compile_flags()))')
    TF_LFLAGS=$(python -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_link_flags()))')
    CI="-I$CUDA_HOME/include"; CL="-L$CUDA_HOME/lib64"
    # TF >= 2.13: Status::OK() không còn, đổi sang ::tensorflow::OkStatus()
    # Kernel pointnet2 chạy trên stream mặc định, TF 2.x dùng stream riêng -> đua dữ liệu (0 grasp / CUDA_ERROR_ILLEGAL_ADDRESS).
    # Vá: cudaDeviceSynchronize() trước và sau mỗi lần gọi kernel.
    python - $CG/pointnet2/tf_ops/sampling/tf_sampling_g.cu $CG/pointnet2/tf_ops/grouping/tf_grouping_g.cu <<'PYEOF'
import sys
for f in sys.argv[1:]:
    L = open(f).read().split("\n"); out = []
    for l in L:
        if "<<<" in l and not l.strip().startswith("//") and "cudaDeviceSynchronize" not in l:
            ind = l[:len(l) - len(l.lstrip())]
            out += [ind + "cudaDeviceSynchronize();", l, ind + "cudaDeviceSynchronize();"]
        else:
            out.append(l)
    open(f, "w").write("\n".join(out))
PYEOF
    sed -i 's/return Status::OK();/return ::tensorflow::OkStatus();/' $CG/pointnet2/tf_ops/sampling/tf_sampling.cpp $CG/pointnet2/tf_ops/grouping/tf_grouping.cpp $CG/pointnet2/tf_ops/3d_interpolation/tf_interpolate.cpp
    ( cd $CG/pointnet2/tf_ops/sampling && \
      nvcc -std=c++17 -c -o tf_sampling_g.cu.o tf_sampling_g.cu $CI $TF_CFLAGS -D GOOGLE_CUDA=1 -x cu -Xcompiler -fPIC -gencode arch=compute_89,code=sm_89 && \
      g++ -std=c++17 -shared -o tf_sampling_so.so tf_sampling.cpp tf_sampling_g.cu.o $CI $TF_CFLAGS -fPIC -lcudart $TF_LFLAGS $CL ) && \
    ( cd $CG/pointnet2/tf_ops/grouping && \
      nvcc -std=c++17 -c -o tf_grouping_g.cu.o tf_grouping_g.cu $CI $TF_CFLAGS -D GOOGLE_CUDA=1 -x cu -Xcompiler -fPIC -gencode arch=compute_89,code=sm_89 && \
      g++ -std=c++17 -shared -o tf_grouping_so.so tf_grouping.cpp tf_grouping_g.cu.o $CI $TF_CFLAGS -fPIC -lcudart $TF_LFLAGS $CL ) && \
    ( cd $CG/pointnet2/tf_ops/3d_interpolation && \
      g++ -std=c++17 tf_interpolate.cpp -o tf_interpolate_so.so -shared -fPIC $TF_CFLAGS $TF_LFLAGS -O2 ) && \
    touch $CG/pointnet2/tf_ops/sampling/.built_tf215 && echo "tf_ops: OK"
  fi
  if [ ! -d $CG/checkpoints/scene_test_2048_bs3_hor_sigma_001 ]; then
    step "checkpoint CGN (Google Drive của tác giả)"
    (cd $CG && gdown --folder https://drive.google.com/drive/folders/1tBHKf60K8DLM5arm-Chyf7jxkzOr5zGl -O checkpoints)
  fi
  conda deactivate
fi
step XONG
