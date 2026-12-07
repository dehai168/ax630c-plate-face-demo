#!/usr/bin/env python3
"""生成 scripts/pulsar2_configs/*.json（AX620E, npu1/npu2）
注意:
1. 检测模型 (face_det, plate_det) 配置为 src_format=NV12, tensor_format=RGB，由 NPU 前端硬件 CSC 直接吃 NV12 零拷贝推理。
2. 识别/颜色模型 (plate_rec, plate_cls) 输入经四点透视矫正的小图，保持 src_format=BGR 避免 YUV420 色度损失。"""
import json, os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pulsar2_configs')
os.makedirs(OUT, exist_ok=True)
def cfg(inp, calib, mean, std, tensor_fmt, src_fmt, npu, u16=False):
    q = {"input_configs": [{"tensor_name": inp, "calibration_dataset": calib, "calibration_format": "Image",
                            "calibration_size": -1, "calibration_mean": mean, "calibration_std": std}],
         "calibration_method": "MinMax", "precision_analysis": True, "precision_analysis_method": "EndToEnd"}
    if u16:  # 识别网络含 SVTR(LayerNorm/MatMul/Softmax)，纯 U8 量化输出余弦只有 ~0.88，整网 16bit 激活
        q["layer_configs"] = [{"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"], "data_type": "U16"}]
    ip = {"tensor_name": inp, "tensor_format": tensor_fmt, "src_format": src_fmt, "src_dtype": "U8", "src_layout": "NHWC"}
    if src_fmt == "YUV420SP":
        ip["csc_mode"] = "LimitedRange"
    return {"model_type": "ONNX", "npu_mode": npu, "quant": q,
            "input_processors": [ip],
            "compiler": {"check": 0}}
M = {
  "face_det":  ("images", "CALIB_DIR/face_calib.tar",      [0, 0, 0], [255., 255., 255.], "RGB", "YUV420SP", False),
  "plate_det": ("images", "CALIB_DIR/plate_det_calib.tar", [0, 0, 0], [255., 255., 255.], "RGB", "YUV420SP", True),
  "plate_rec": ("data",   "CALIB_DIR/plate_rec_calib.tar", [127.5] * 3, [127.5] * 3, "BGR", "BGR", True),
  "plate_cls": ("data",   "CALIB_DIR/plate_cls_calib.tar", [0, 0, 0], [255., 255., 255.], "BGR", "BGR", False),
}
for n, (inp, cal, m, s, tfmt, sfmt, u16) in M.items():
    for npu in ("NPU1", "NPU2"):
        with open(os.path.join(OUT, f"{n}_{npu.lower()}.json"), "w") as f:
            json.dump(cfg(inp, cal, m, s, tfmt, sfmt, npu, u16), f, indent=2)
print("configs ->", OUT)
