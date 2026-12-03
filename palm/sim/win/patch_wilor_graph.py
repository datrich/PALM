"""Va ban sao WiLoR de bat duoc CUDA graph (chay lai van an toan - co dau PALM_GRAPH_PATCH).

Chi so kieu list `pred_hand_pose[:, [0]]` tao tensor chi so tren CPU roi chep sang GPU moi lan goi -> bi cam khi dang
bat CUDA graph ("operation not permitted when stream is capturing"). Doi thanh lat cat `[:, 0:1]`: cung ket qua
(giu chieu), khong chep CPU->GPU. Khong doi gi khac.
Dung: python patch_wilor_graph.py <thu muc WiLoR>
"""
import sys
from pathlib import Path

TAG = "# PALM_GRAPH_PATCH"
FILES = ["wilor/models/backbones/vit.py", "wilor/models/heads/refinement_net.py"]

if __name__ == "__main__":
    root = Path(sys.argv[1])
    for rel in FILES:
        p = root / rel
        s = p.read_text(encoding="utf-8")
        if TAG in s:
            print(f"{rel}: da va")
            continue
        old = "pred_hand_pose[:, [0]],"
        assert s.count(old) == 1, f"{rel}: tim thay {s.count(old)} cho"
        s = s.replace(old, "pred_hand_pose[:, 0:1],  " + TAG)
        p.write_text(s, encoding="utf-8")
        print(f"{rel}: [:, [0]] -> [:, 0:1]")
