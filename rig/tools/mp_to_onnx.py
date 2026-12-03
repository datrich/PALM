"""Chuyen model MediaPipe (.task -> .tflite) sang ONNX co chieu batch dong, de pi_hands chay tren GPU (ONNX Runtime CUDA).

Chay 1 lan, trong venv RIENG co TensorFlow (khong cai TensorFlow vao moi truong pixi):
    python -m venv C:\\Users\\<ban>\\.cache\\tfconv          # duong dan ngan: goi onnx co file test dai > 260 ky tu
    C:\\Users\\<ban>\\.cache\\tfconv\\Scripts\\python -m pip install tensorflow-cpu tf2onnx onnx onnxruntime
    C:\\Users\\<ban>\\.cache\\tfconv\\Scripts\\python tools\\mp_to_onnx.py      # ghi models/mediapipe/onnx/*.onnx

- pose_detector.tflite luu trong so fp16 dang thua (DENSIFY -> DEQUANTIZE), tf2onnx khong doc duoc: lay trong so da
  giai nen tu interpreter TFLite, dua vao thay hang so thua, DENSIFY -> Identity.
- Batch: dau vao/dau ra dat chieu 0 = "N", hang so Reshape co chieu dau 1 -> 0 (giu batch).
- Dau vao: anh uint8 RGB ten "image", doi sang float trong model (mien [0, 1], pose detector [-1, 1]).
Kiem tra: lo 4 anh ngau nhien cho cung ket qua voi tung anh qua TFLite goc (sai so in ra).
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models" / "mediapipe"
OUT = SRC / "onnx"
MODELS = {  # file .task -> cac .tflite ben trong
    "hand_landmarker.task": ["hand_detector.tflite", "hand_landmarks_detector.tflite"],
    "pose_landmarker_full.task": ["pose_detector.tflite", "pose_landmarks_detector.tflite"],
}
# Mien gia tri anh vao cua model (theo do thi MediaPipe; kiem tra lai bang so khop voi MediaPipe CPU):
# pose detector [-1, 1], con lai [0, 1]. ONNX nhan anh uint8 RGB, doi sang float ngay tren GPU.
INPUT_RANGE = {"pose_detector.tflite": (-1.0, 1.0)}


def dense_constants(path: Path) -> dict[bytes, np.ndarray]:
    """{noi dung buffer thua: mang day du} cho moi tensor thua (dau vao cua DENSIFY) trong model."""
    import tensorflow as tf
    from tf2onnx.tflite.Model import Model

    buf = path.read_bytes()
    m = Model.GetRootAsModel(buf, 0)
    g = m.Subgraphs(0)
    pairs = []  # (tensor thua, tensor day du)
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        if m.OperatorCodes(op.OpcodeIndex()).BuiltinCode() == 124:  # DENSIFY
            pairs.append((op.Inputs(0), op.Outputs(0)))
    if not pairs:
        return {}
    # Khong dung delegate XNNPACK: no tu xu ly trong so thua, tensor sau DENSIFY khi do khong duoc tinh
    it = tf.lite.Interpreter(str(path), experimental_preserve_all_tensors=True,
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    for d in it.get_input_details():
        it.set_tensor(d["index"], np.zeros(d["shape"], d["dtype"]))
    it.invoke()
    out = {}
    for s, d in pairs:
        content = m.Buffers(g.Tensors(s).Buffer()).DataAsNumpy().tobytes()
        out[content] = it.get_tensor(d)
    print(f"  {path.name}: {len(pairs)} tensor thua -> giai nen tu interpreter")
    return out


def convert(path: Path, out: Path) -> None:
    import onnx
    import tf2onnx
    from tensorflow.python.framework import tensor_util
    from tf2onnx import tflite_utils
    from tf2onnx.handler import tfl_op

    dense = dense_constants(path)
    orig = tensor_util.MakeNdarray

    def make_ndarray(t):
        if t.tensor_content in dense:
            return dense[t.tensor_content]
        return orig(t)

    tflite_utils.tensor_util.MakeNdarray = make_ndarray
    if "TflDensify" not in globals():
        @tfl_op(["TFL_DENSIFY"], onnx_op="Identity")
        class TflDensify:  # noqa: F811  (hang so dau vao da la mang day du)
            @classmethod
            def version_1(cls, ctx, node, **kwargs):
                pass

        globals()["TflDensify"] = TflDensify
    model, _ = tf2onnx.convert.from_tflite(str(path), opset=17)
    tflite_utils.tensor_util.MakeNdarray = orig

    g = model.graph
    for v in list(g.input) + list(g.output):
        v.type.tensor_type.shape.dim[0].dim_param = "N"
    consts = {i.name: i for i in g.initializer}
    for n in g.node:  # Reshape(x, [1, ...]) -> [0, ...]: 0 = giu chieu batch cua x (hang so co the da co -1)
        if n.op_type == "Reshape" and n.input[1] in consts:
            arr = onnx.numpy_helper.to_array(consts[n.input[1]]).copy()
            if arr.ndim == 1 and len(arr) > 1 and arr[0] == 1:
                arr[0] = 0
                consts[n.input[1]].CopyFrom(onnx.numpy_helper.from_array(arr.astype(np.int64), n.input[1]))
    for vi in list(g.value_info):  # shape trung gian co batch 1 co dinh -> de ORT tu suy
        g.value_info.remove(vi)
    # Dau vao uint8 (N, H, W, 3) -> Cast -> * k + b = dau vao float cu: CPU khong phai doi kieu, chep len GPU it 4 lan
    lo, hi = INPUT_RANGE.get(path.name, (0.0, 1.0))
    old = g.input[0]
    name = old.name
    dims = [d.dim_param or d.dim_value for d in old.type.tensor_type.shape.dim]
    g.input.remove(old)
    g.input.insert(0, onnx.helper.make_tensor_value_info("image", onnx.TensorProto.UINT8, dims))
    g.initializer.extend([onnx.numpy_helper.from_array(np.array((hi - lo) / 255.0, np.float32), "image_k"),
                          onnx.numpy_helper.from_array(np.array(lo, np.float32), "image_b")])
    pre = [onnx.helper.make_node("Cast", ["image"], ["image_f"], to=onnx.TensorProto.FLOAT),
           onnx.helper.make_node("Mul", ["image_f", "image_k"], ["image_s"]),
           onnx.helper.make_node("Add", ["image_s", "image_b"], [name])]
    for k, n in enumerate(pre):
        g.node.insert(k, n)
    onnx.checker.check_model(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))


def verify(path: Path, out: Path) -> None:
    """Lo 4 anh uint8 ngau nhien qua ONNX (batch) so voi tung anh (da doi mien gia tri) qua TFLite."""
    import onnxruntime as ort
    import tensorflow as tf

    it = tf.lite.Interpreter(str(path))
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    outs = sorted(it.get_output_details(), key=lambda d: d["name"])
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    img = np.random.default_rng(0).integers(0, 256, (4, *inp["shape"][1:]), np.uint8)
    lo, hi = INPUT_RANGE.get(path.name, (0.0, 1.0))
    x = (img.astype(np.float32) * ((hi - lo) / 255.0) + lo).astype(np.float32)
    got = sess.run(None, {sess.get_inputs()[0].name: img})
    names = [o.name for o in sess.get_outputs()]
    err = {}  # dau ra -> lech tuong doi toi da
    for k in range(4):
        it.set_tensor(inp["index"], x[k:k + 1])
        it.invoke()
        for o in outs:
            j = names.index(o["name"]) if o["name"] in names else outs.index(o)
            ref = it.get_tensor(o["index"])
            e = float(np.abs(got[j][k:k + 1] - ref).max() / (np.abs(ref).max() + 1e-6))
            err[names[j]] = max(err.get(names[j], 0.0), e)
    worst = max(err.values())
    print(f"  {out.name}: vao {sess.get_inputs()[0].shape}, ra {[o.shape for o in sess.get_outputs()]}, "
          f"lech tuong doi so voi TFLite: " + ", ".join(f"{n} {e:.1e}" for n, e in err.items()))
    if worst > 1e-2:  # trong so fp16: XNNPACK va ORT cong don khac thu tu, lech ~1e-3 tren anh nhieu ngau nhien
        sys.exit(f"LOI: {out.name} khong khop TFLite")


def main() -> None:
    work = OUT / "tflite"
    work.mkdir(parents=True, exist_ok=True)
    for task, files in MODELS.items():
        with zipfile.ZipFile(SRC / task) as z:
            for f in files:
                (work / f).write_bytes(z.read(f))
                print(f"{task} / {f}")
                out = OUT / f.replace(".tflite", ".onnx")
                convert(work / f, out)
                verify(work / f, out)
    print(f"Xong: {OUT}")


if __name__ == "__main__":
    main()
