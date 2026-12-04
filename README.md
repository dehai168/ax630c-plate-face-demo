# AX630C 人脸与国内车牌全流程识别系统 (`ax630c-plate-face-demo`)

[![Version](https://img.shields.io/badge/release-v3.0-blue.svg)](CHANGELOG.md)
[![Target](https://img.shields.io/badge/NPU-AX630C%20%2F%20AX620E-green.svg)](#4-快速上手板端部署)
[![Backend](https://img.shields.io/badge/backend-AXEngine%20%7C%20ONNX%20Runtime-orange.svg)](#6-从源码编译)

面向 **AX630C / AX620E** 边缘计算芯片的 C++14 端到端**人脸检测 + 国内全种类车牌检测、跟踪、矫正、字符识别与五色分类**流水线，支持 **AXEngine（板端 NPU）** 与 **ONNX Runtime（x86 PC 验证）** 双后端同代码运行。

- **人脸分支**：5 点关键点检测 + 五点几何/肤色抗误检过滤 + Buffered-IoU ByteTrack + 质量打分 Best-Shot 抓拍
- **车牌分支**：4 角点检测（单/双层）+ ROI 放大二次检测 + 自学习 OSD 屏蔽 + 透视拉正 / 双层拼接 + **31 省均衡 OCR（U16 + CTC Prefix Beam 语法解码）** + **`ColorV3-ReLU6` 五色分类** + 多帧投票与同牌合并 + JSON/视频/原图批测输出

---

## 1. 版本演进与实板基准（`v3.0`）

在 **全国 31 省 229 张人工标注测试集**（覆盖蓝/黄/绿/黄绿/警/学/挂/港澳/使馆及单/双层）与 **85 张 `2592×1520` 实景广角大侧视难例集（`cn_plate_v30_err`）** 上，**AX630C（`PFD_VNPU=1`，NPU1 全 5 模型）** 实测对比如下：

| 评测基准 / 指标 | `v2.8` | `v2.9` | **`v3.0`（当前最新）** |
| :--- | :---: | :---: | :---: |
| **229 集 · 车牌检出率** | 99.13% (227/229) | 99.13% (227/229) | **99.13% (227/229)** |
| **229 集 · OCR 整牌率（端到端 / 检出内）** | 96.94% / 97.80% | **96.94% / 97.80%** | 96.51% / 97.36% |
| **229 集 · 颜色准确率** | 98.68% (225/228) | 99.12% (226/228) | **99.12% (226/228)** |
| **229 集 · 三项全对（号 + 色 + 层）** | 96.05% (219/228) | **97.37% (222/228)** | 96.93% (221/228) |
| **85 张 4MP 广角侧视难例 · OCR 整牌率** | — | 56.5% (48/85) | **76.5% (65/85) (+20.0%)** |

> 板端运行耗时：229 张原图直通批测总耗时 `59.6 s`；1280×720 视频流算法平均约 `9 ~ 10.8 FPS`。

### 关键里程碑
- **`v3.0`**（当前最新）：对齐第三方 `hvcfp` 接口模式（`video_detect` / `image_detect` / `image_attr` / `image_all`）与 JSON 输出字段；新增 `fmt=0` 自适应外扩重识（`--expand_retry 1`）；`plate_rec` 加入侧视透视畸变、运动模糊与低分辨率下采样增强，4MP 广角侧视难例 OCR 提升 **+20.0%**。
- **`v2.9`**：融入双层黄牌/挂车/大型新能源/警牌增量微调，彻底修复 `青H0830警` 漏 `警` 问题。
- **`v2.8`**：`CBLPRD-330k` 1.8 万均衡子集 + 国标 `GA36` 合成 + 暗光蓝牌 `ColorV3` + 2×2 大图切片兜底。
- **`v2.7`**：CTC Prefix Beam 语法先验 + 双层方牌锁定 + `--image_list` 原图直通批测。
- **`v2.6`**：轻量 `ColorV3-ReLU6` 五色网络（`U16+S8`）默认上线。

完整更新记录见 [CHANGELOG.md](CHANGELOG.md)。

---

## 2. 系统架构与流水线

```text
视频流 / 原图列表 (--image_list)
  ├─ 人脸分支: yolov5n-face (640x384) ─→ 5点几何 + 肤色过滤 ─→ ByteTrack(C-BIoU) ─→ 质量最优抓拍
  └─ 车牌分支: y5fu-plate (640x384, U16) + ROI 放大二次检测
                 └─→ 4角点几何过滤 + OSD自学习屏蔽 ─→ ByteTrack(C-BIoU)
                       ├─→ 透视拉正 (外扩 x2%/y4%)；双层牌按上5/12+下2/3拼接 + dual_hyp 择优
                       ├─→ OCR (48x160, U16) + CTC Prefix Beam 语法解码 (78类)
                       └─→ ColorV3-ReLU6 五色分类 (96x96) + 规则兜底 (黄绿/警/港澳/使/学/挂)
                             └─→ 多帧加权投票 + 同牌合并 ─→ 叠加输出 / Best-Shot / JSON
```

---

## 3. 模型清单（`models/`）

所有板端模型均使用 **Pulsar2 8.0**（`--target_hardware AX620E`）分别编译为 **`npu1`** 与 **`npu2`** 两套版本，输入格式为 `NHWC uint8`（均值方差已内嵌）。

| 用途 | 板端模型 (`models/axmodel/`) | 浮点 ONNX (`models/onnx/`) | 输入规格 | 量化精度 | 许可来源 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| 人脸检测 + 5 点 | `face_det_{npu1,npu2}.axmodel` | `face_det_yolov5n_384x640.onnx` | `384×640` RGB | INT8 (U8) | yolov5-face (GPL-3.0) |
| 车牌检测 + 4 角点 | `plate_det_npu1_u16.axmodel` / `plate_det_{npu1,npu2}.axmodel` | `plate_det_y5fu_384x640.onnx` | `384×640` RGB | U16 (推荐) / INT8 | HyperLPR3 (Apache-2.0) |
| 车牌字符识别 (`v3.0`) | `plate_rec_{npu1,npu2}.axmodel` | `plate_rec_finetune.onnx` | `48×160` BGR | 整网 U16 | HyperLPR3 + v3.0 侧视/均衡微调 |
| 五色分类 (`v2.6`) | `plate_color5_{npu1,npu2}.axmodel` | —（`ColorV3-ReLU6`） | `96×96` BGR | U16+S8 | 本项目自研训练 |
| 三色分类（判层/兼容） | `plate_cls_{npu1,npu2}.axmodel` | `plate_cls_96x96.onnx` | `96×96` BGR | INT8 (U8) | HyperLPR3 (Apache-2.0) |

> 词表文件：[models/onnx/charset.json](models/onnx/charset.json)（78 项，index 0 为 CTC blank，支持 31 省汉字及 `使/领/警/学/挂/港/澳`）。

---

## 4. 快速上手（板端部署）

### 环境要求
- **硬件平台**：AX630C / AX620Q 系列（AX620E SDK，系统含 `libax_engine.so`、`libax_interpreter.so`、`libax_sys.so`，`glibc >= 2.29`）。
- 板端包已静态链接 `libstdc++` / `libgcc`，并随附 LGPL FFmpeg 动态库。

### 运行视频推理
```sh
cd ax630c_plate_face_demo_board
./run.sh input.mp4 output.mp4
```
常用环境变量与参数覆盖：
- `NPU=npu2 ./run.sh in.mp4 out.mp4`：切换 NPU2 模型（默认 `npu1`，开启 `PFD_VNPU=1` 时须用 `npu1`）。
- `COLOR5_MODEL=none ./run.sh in.mp4 out.mp4`：关闭五色网络，回退旧三类颜色逻辑。
- `EXTRA_ARGS="--osd 0 --min_vote 1.5" ./run.sh in.mp4 out.mp4`：通过 `EXTRA_ARGS` 覆盖 `demo.cfg` 中的任意参数。

### 运行原分辨率图片批测与双流模式（`v3.0` 对齐 `hvcfp`）
```sh
# 1. 全流程模式 (image_all，默认)
PFD_VNPU=1 LD_LIBRARY_PATH=$PWD/lib:/soc/lib:/opt/lib ./plate_face_demo \
  --config demo.cfg --mode image_all \
  --face models/face_det_npu1.axmodel \
  --plate models/plate_det_npu1_u16.axmodel \
  --rec models/plate_rec_npu1.axmodel \
  --color models/plate_cls_npu1.axmodel \
  --color5 models/plate_color5_npu1.axmodel \
  --image_list list.txt --out_dir out_imgs --result_json results.json

# 2. 仅检测模式 (image_detect / video_detect)：720p 子码流只跑检测+跟踪+质量分
./plate_face_demo --config demo.cfg --mode image_detect \
  --plate models/plate_det_npu1_u16.axmodel --image_list det_720p.txt --result_json det.json

# 3. 仅识别模式 (image_attr)：直接对 2592x1520 主码流映射裁剪的车牌小图做识别与分类
./plate_face_demo --config demo.cfg --mode image_attr \
  --rec models/plate_rec_npu1.axmodel --color models/plate_cls_npu1.axmodel \
  --color5 models/plate_color5_npu1.axmodel --image_list crops_4mp.txt --result_json attr.json
```

#### `--result_json` 标准输出格式（兼容第三方 `hvcfp` 字段）
```json
{
  "plate": "鲁A88570",
  "code_result": "鲁A88570",
  "color": "蓝",
  "color_en": "blue",
  "layer": "single",
  "style": "one_row",
  "carplate_category": "small_carplate",
  "conf": 0.930,
  "plate_confidence": 0.930,
  "score": 0.828,
  "quality_score": 0.893,
  "box": [1261.6, 647.5, 1391.8, 696.9],
  "rect_4p": [[1264.5, 647.7], [1391.6, 653.4], [1389.7, 696.1], [1262.3, 690.8]],
  "fmt": 1
}
```

---

## 5. 嵌入式双流 C++ API 集成示例（720p 检测 → 2592×1520 裁剪识别）

上层业务可直接链接 `src/` 下核心模块（[src/detector.h](file:///d:/CodeProjectHub/ax630c-plate-face-demo/src/detector.h)、[src/plate_rec.h](file:///d:/CodeProjectHub/ax630c-plate-face-demo/src/plate_rec.h)、[src/bytetrack.h](file:///d:/CodeProjectHub/ax630c-plate-face-demo/src/bytetrack.h)、[src/filters.h](file:///d:/CodeProjectHub/ax630c-plate-face-demo/src/filters.h)），在 IPC 双码流场景下按如下方式集成：

```cpp
#include "detector.h"
#include "plate_rec.h"
#include "filters.h"

// 1. 初始化模型（进程启动一次；NPU1 建议设 PFD_VNPU=1）
static const std::vector<float> kAnchors = {
    4,5, 8,10, 13,16,  23,29, 43,55, 73,105,  146,217, 231,300, 335,433
};
pfd::YoloKpDetector plate_det(4, 2, kAnchors);   // 4 角点, 2 类(单/双层)
plate_det.pad_value = 0;
pfd::NormConfig det_norm; det_norm.to_rgb = true; // RGB / 255.0
plate_det.load("models/plate_det_npu1_u16.axmodel", det_norm);

pfd::PlateRecognizer plate_rec;
plate_rec.cfg.expand_retry = true;               // fmt=0 时自动外扩 0.065 重识
plate_rec.load("models/plate_rec_npu1.axmodel",
               "models/plate_cls_npu1.axmodel",
               "models/plate_color5_npu1.axmodel");

// 2. 小流 (1280x720) 仅跑检测 + 几何过滤
cv::Mat sub_720p;   // BGR 1280x720
cv::Mat main_4mp;   // BGR 2592x1520
auto dets = plate_det.detect(sub_720p, /*conf=*/0.35f, /*nms=*/0.45f);

pfd::PlateGeomConfig pgeo;
float sx = (float)main_4mp.cols / std::max(1, sub_720p.cols);
float sy = (float)main_4mp.rows / std::max(1, sub_720p.rows);

for (const auto& d : dets) {
    if (!pfd::plate_geometry_ok(d, pgeo)) continue;

    // 3. 将 720p 四角点映射回 2592x1520 主流，直接透视矫正并识别
    std::vector<cv::Point2f> kps_4mp;
    kps_4mp.reserve(4);
    for (const auto& pt : d.kps) kps_4mp.emplace_back(pt.x * sx, pt.y * sy);

    auto rec = plate_rec.recognize(main_4mp, kps_4mp, d.cls);
    const char* color_en = pfd::plate_color_en(rec.color);
    const char* style    = rec.layer ? "two_rows" : "one_row";
    const char* category = pfd::carplate_category(rec.text, rec.color, rec.layer);
    // 上报结果: rec.text, color_en, style, category, rec.conf, d.score ...
}
```

> 若上层业务已自行从 `2592×1520` 主流裁剪出车牌 ROI 小图 `crop_bgr`，可直接传入四角点 `{(0,0),(w-1,0),(w-1,h-1),(0,h-1)}` 调用 `plate_rec.recognize(crop_bgr, crop_kps, is_double)`。

---

## 6. 从源码编译

### AX630C 板端交叉编译（Linux / WSL2）
需要 `gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu` 与 `ax620e_bsp_sdk`：
```sh
# 1. 首次编译依赖（FFmpeg 6.1.2 + OpenCV 4.10.0 aarch64）
TOOLCHAIN_DIR=/path/to/gcc-arm-9.2 FFMPEG_SRC=/path/to/ffmpeg-6.1.2 OPENCV_SRC=/path/to/opencv-4.10.0 \
  ./scripts/build_3rdparty_aarch64.sh

# 2. 编译板端可执行文件（输出 build/aarch64/plate_face_demo.stripped）
TOOLCHAIN_DIR=/path/to/gcc-arm-9.2 BSP_MSP_DIR=/path/to/ax620e_bsp_sdk/msp/out/arm64_glibc \
  ./build_aarch64.sh

# 3. 打包板端发布包
./scripts/package.sh
```

### x86 PC 端编译验证（ONNX Runtime）
```sh
ORT_DIR=/path/to/onnxruntime-linux-x64 ./build_x86.sh
```

---

## 7. 核心配置说明（`board/demo.cfg`）

| 类别 | 关键参数 | 默认值 | 说明 |
| :--- | :--- | :---: | :--- |
| **检测与跟踪** | `plate_thr` / `plate_new_thr` / `plate_buffer` | `0.35 / 0.45 / 0.4` | ByteTrack 高分/建轨阈值与 C-BIoU 外扩比例 |
| **格式与投票** | `strict_format` / `rec_min_conf` / `min_vote` | `1 / 0.7 / 1.0` | 严格车牌语法校验、单帧置信度下限与累计投票门槛 |
| **解码与双层** | `rec_prefix_beam` / `dual_hyp` / `double_layer_colors` | `1 / 1 / yellow` | CTC Prefix Beam 语法解码与单/双层双假设择优 |
| **五色与黄绿** | `yellowgreen_rule` / `yellowgreen_letters` | `1 / ABCDEFGHJK` | 8 位大型新能源黄绿判定规则（结合 `ColorV3-ReLU6`） |
| **ROI 二次检测** | `roi_max` / `roi_seed_thr` / `roi_zoom` | `1 / 0.12 / 2` | 低分远处小车牌区域 2× 放大复检 |
| **OSD 屏蔽** | `osd` / `osd_min_hits` / `osd_min_changes` | `1 / 25 / 2` | 自动学习固定字幕区域并屏蔽（`osd_mask` 支持手动配置） |
| **人脸过滤** | `face_geom` / `face_skin` / `face_display_hits` | `1 / 0.08 / 3` | 五点几何与 YCrCb 肤色过滤，防止轮胎/纹理误检 |

---

## 8. 目录结构

```text
ax630c-plate-face-demo/
├── CMakeLists.txt                   # 双后端构建配置 (BACKEND=AX | ORT)
├── CHANGELOG.md                     # 版本发布与板端实测记录
├── build_aarch64.sh / build_x86.sh  # 交叉编译与 PC 验证编译脚本
├── board/                           # 板端运行脚本 (run.sh)、默认配置 (demo.cfg) 与说明
├── src/                             # 核心 C++14 源码（检测/跟踪/矫正/Prefix Beam/过滤/绘制）
├── models/
│   ├── onnx/                        # ONNX 浮点模型与 charset.json
│   └── axmodel/                     # AX620E npu1 / npu2 量化模型
├── scripts/                         # 依赖编译、ONNX 准备、Pulsar2 配置与板端打包脚本
├── tools/                           # v2.6/v2.7 训练、合成数据生成与 Colab 量化流水线
├── docs/                            # 历史版本验收与量化技术报告
└── third_party_licenses/            # 第三方开源组件与模型许可声明 (NOTICE.md)
```

---

## 9. 许可与致谢

- 人脸检测模型基于 [deepcam-cn/yolov5-face](https://github.com/deepcam-cn/yolov5-face)（代码 GPL-3.0；WIDER FACE 权重限非商业研究，商用请自备数据重训）。
- 车牌检测、基础识别与三色模型基于 [HyperLPR3](https://github.com/szad670401/HyperLPR)（Apache-2.0）。
- 详细第三方声明请参阅 [third_party_licenses/NOTICE.md](third_party_licenses/NOTICE.md)。
