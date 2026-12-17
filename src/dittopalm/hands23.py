"""Hands23 cho DITTO.

DITTO gọi `from hodetector.utils.demo import Hands, deal_output, get_hands23` (bản Hands23 riêng của tác giả, không công
khai). Repo Hands23 công khai (EvaCheng-cty/hands23_detector) có `Hands`, `deal_output`, `set_cfg` trong demo.py ở gốc repo.
Module này nạp NGUYÊN demo.py đó và dựng predictor y như `set_cfg` của nó; ngưỡng lấy từ `DITTO.config.Hand23Config`
(thresh 0,3; hand 0,8; first_obj 0,3; second_obj 0,3), ngưỡng tương tác giữ mặc định demo.py (hand_rela 0,3, obj_rela 0,7).
Trọng số: model_hands23.pth công khai (DITTO trỏ tới final_on_blur_model_0399999.pth, tên bản phát hành sớm)."""
import os
import sys
from pathlib import Path

H23 = Path(os.environ.get("DITTO_DEPS", Path.home() / "ditto_deps")) / "hands23_detector"
if str(H23) not in sys.path:
    sys.path.insert(0, str(H23))

import demo as _h23_demo  # noqa: E402  (hands23_detector/demo.py: đăng ký ROI heads của Hands23 khi import)
from detectron2.config import get_cfg  # noqa: E402
from detectron2.engine import DefaultPredictor  # noqa: E402

Hands = _h23_demo.Hands
deal_output = _h23_demo.deal_output
WEIGHTS = H23 / "model_weights" / "model_hands23.pth"
CONFIG = H23 / "faster_rcnn_X_101_32x8d_FPN_3x_Hands23.yaml"


def get_hands23(model_weights=str(WEIGHTS), thresh=0.3, hand_thresh=0.8, first_obj_thresh=0.3, second_obj_thresh=0.3,
                hand_rela=0.3, obj_rela=0.7):
    cfg = get_cfg()
    cwd = os.getcwd()
    os.chdir(H23)                       # file cấu hình trỏ _BASE_ tương đối (Base-RCNN-FPN.yaml)
    try:
        cfg.merge_from_file(str(CONFIG))
    finally:
        os.chdir(cwd)
    cfg.MODEL.WEIGHTS = str(model_weights)
    cfg.HAND = hand_thresh
    cfg.FIRSTOBJ = first_obj_thresh
    cfg.SECONDOBJ = second_obj_thresh
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = min(thresh, hand_thresh, first_obj_thresh, second_obj_thresh)
    cfg.HAND_RELA = hand_rela
    cfg.OBJ_RELA = obj_rela
    cfg.freeze()
    return DefaultPredictor(cfg)
