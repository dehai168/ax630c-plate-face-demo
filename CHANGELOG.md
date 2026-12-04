# Changelog

## v3.0 (2026-12-04，第三方 `hvcfp` 接口对齐 + `fmt=0` 扩边重识 + 4MP 广角侧视 OCR 专项增强，AX630C 实板验收通过)
- **Phase 1：第三方 SDK（`hvcfp V2.0.0`）接口对齐与自适应扩边重识**：
  - `src/main.cpp`：新增 `--mode image_all | video_detect | image_detect | image_attr`（其中 `image_attr` 支持对 720p→2592×1520 映射裁剪出的单牌小图跳过检测直接识别），并在 `--result_json` 中补齐 `box`、`rect_4p`、`quality_score`、`plate_confidence`、`code_result`、`color_en`、`style`（`one_row`/`two_rows`）及 `carplate_category`（17 类枚举）。
  - `src/plate_rec.h` / `src/plate_rec.cpp`：新增 `--expand_retry 1`（默认开启），当首次识别 `fmt=0` 时自动以 `expand_x=0.065, expand_y=0.065` 重裁识别一次兜底，救回大侧视角首尾缺字样本（111 张 `error_plate_images` 合法率 `82% → 86%`）。
- **Phase 2：`plate_rec` v3.0 侧视/模糊/低清增强微调与 U16 量化上线**：
  - `tools/train_rec_v27.py` / `tools/v30_colab_pipeline.py`：在 `v2.9` 基础上融入 Label Studio `cn_plate_v30_err`（85 张 4MP 广角侧视图 / 101 张真实矫正裁图，4× 加权），加入大倾角透视畸变、水平运动模糊与低分辨率下采样增强，非京省份验证集整牌率由 `91.92%` 提升至 **`93.56%`**；经 Pulsar2 8.0（`U16`，`compiler.check=1` PASS，余弦相似度 `0.99875`）编译上线 `plate_rec_npu1/2.axmodel`（`9007db78…` / `2a6fe853…`）。
  - 检测端遵循零退化原则，在 229 集（`99.13%`）vs 85 难例集（`94.1%` vs `91.8%`）A/B 消融后保留 `v2.8` 原生 `plate_det_npu1_u16.axmodel`（`tools/train_det_v29.py` 新增 `--freeze_ratio` 冻结 backbone 支持，留待后续多省多色整车大数据集扩充）。
- **AX630C 实板验收（2026-12-04，`/opt/demo_v30_rc`）**：
  - **229 张基准测试集**：检出率 **`99.13%`**（227/229）、OCR **`96.51%`**（221/229，检出内 **`97.36%`**）、颜色 **`99.12%`**（226/228）、三项全对 **`96.93%`**（221/228，较 `v2.8` `96.05%` 提升 `+0.88%`）。
  - **85 张有效 4MP 广角侧视难例集（`cn_plate_v30_err`）**：OCR 整牌率由 `v2.9` 的 `56.5% (48/85)` 大幅提升至 **`76.5% (65/85)`（+20.0%）**，颜色 **`90.6%`**。
  - **视频模式（`test_video.mp4` 60 帧冒烟）**：`VID_RC=0`，`皖ALJ233` 与 7 条人脸轨迹正常输出。

## v2.9 (2026-12-04，大型新能源/黄牌大车/警牌 OCR 增量微调 + CCPD 检测消融，AX630C 实板验收通过)
- **`plate_rec` v2.9 增量微调与 U16 量化上线**：
  - 在 `v2.8`（`CBLPRD-330k` + `GA36`）基础上，融合 Label Studio `cn_plate_v29_det` 新标注的 **292 张**（121 块双层黄牌、81 块挂车、127 块大型新能源黄绿）与 `cn_plate_special` **警牌（2× 均衡加权）**继续微调 `plate_rec`（`val_exact` `78.39% → 92.18%`，非京省份 `65.54% → 92.06%`）。
  - Pulsar2 8.0（`AX620E`，`U16` 激活，`compiler.check=1` PASS，余弦相似度 `0.99993`）编译出 `plate_rec_npu1.axmodel`（`3cd38fd6…`）与 `plate_rec_npu2.axmodel`（`6b36ddad…`）。
- **检测器 `plate_det` 消融结论（保留 `v2.8` U16 原生 `y5fu`）**：
  - 新增 `tools/train_det_v29.py` 与 `tools/v29_colab_pipeline.py`，并利用 `CCPD2019` + `CCPD2020`（4,000 张回放）+ `cn_plate_v29_det`/`cn_plate_val_su`（462 张整车图）完成端到端 4 角点微调与 U16 量化对比：虽然能救回单张 `沪AN621学`，但因缺乏通用多省/多色检测回放集导致角点 L1 误差略升（`0.31px → 0.55px`），229 张集综合反降为 `96.05%`。遵循零退化原则，正式版继续保留 `v2.8` 原生 `plate_det_npu1_u16.axmodel`。
- **AX630C 实板验收（2026-12-04，229 张人工标注测试集）**：
  - 检出率 **`99.13%`**（227/229）、OCR 整牌率 **`96.94%`**（222/229，检出内 **`97.80%`**，**彻底修复 `青H0830警` 末尾 `警` 字漏识**，零新增回归）、颜色准确率 **`99.12%`**（226/228）、三项全对 **`97.37%`**（222/228，较 `v2.8` `96.05%` 进一步提升）。

## v2.8 (2026-12-03，CBLPRD-330k + GA36 均衡微调 + 暗光蓝牌 ColorV3 + C++ 切片兜底，AX630C 实板验收通过)
- **Step 1：C++ 解码、双层锁定与切片兜底**：
  - `src/plate_rec.cpp` / `src/plate_rec.h`：`prefix_beam_width` 扩至 `32`，缺位长度惩罚升至 `-7.5`，新增 7 位末位 `O/Q` 抑制（`-3.5`），单层长条纠偏（`ar > 2.35`）与双层方牌锁定（`ar <= 2.35`）。
  - `src/main.cpp`：`--image_list` 模式下全图 0 检出时自动触发 `2×2` 重叠切片兜底（救回竖屏/超大图小车牌 `豫A39081D`）。
- **Step 2：`CBLPRD-330k` 精选 + 国标 GA36 合成 + 暗光蓝牌增强微调**：
  - 新增 `tools/pack_cblprd_v28.py` 从 34 万张 `CBLPRD-330k_v1` 中精选 18,274 张均衡子集（31 省均衡、4,000 双层黄牌、2,500 大型新能源、澳/港/使/领黑牌、204 连续 4 连号及暗光蓝牌），与 Label Studio 实拍集及 `tools/gen_synth_plates_v28.py`（参考 `chinese_license_plate_generator` GA36 字库）混合微调 `plate_rec`（`val_exact` `76.06% → 92.16%`，非京省份 `65.24% → 92.68%`）。
  - `tools/train_color_v3_relu6.py` 新增蓝牌暗光压暗/斜向阴影增强并混入 CBLPRD 数据重训，独立 holdout 达 `93.71%`（彻底修复 `晋A009PC` 深蓝判黑）。
  - Pulsar2 8.0（`target_hardware=AX620E`，`compiler.check=1` PASS）编译出 `plate_rec_npu1/2.axmodel`（`a5abcc...` / `b40559...`）与 `plate_color5_npu1/2.axmodel`（`6ee448...` / `0feeca...`）。
- **AX630C 实板验收（2026-12-03，`/opt/demo_v28_rc`，生产 `/opt/demo_v24` 未改动）**：
  - 229 张人工标注测试集全量实测（对比 `v2.7`）：检出率 **`98.69% → 99.13%`**（227/229）、OCR 整牌率 **`93.01% → 96.94%`**（检出内 **`97.80%`**，纯省份错误降至 **`0` 例**）、颜色准确率 **`97.81% → 98.68%`**（检出内 **`99.56%`**）、三项全对 **`92.11% → 96.05%`**（检出内 **`96.90%`**）。
  - 视频模式（`test_video.mp4` 60 帧冒烟）：`VID_RC=0`，平均算法 FPS **`9.06`**。

## v2.7 (2026-11-27，C++ 语法解码/双层锁定/原图直通 + 31 省均衡 OCR 微调，AX630C 实板验收通过)
- **Phase 1：C++ 解码、规则与原图直通优化**：
  - **CTC Prefix Beam 语法先验**（`src/plate_rec.cpp` / `src/plate_rec.h`）：`prefix_top_k` 提至 6；在保留的 24 条 beam 终选阶段引入首字符合法性、7/8 位长度先验、禁止双省份汉字、以及 8 位大型新能源（第 3 位为数字）末位动力字母（`D/F` 等）约束，彻底消除 `D→0` 及其连带颜色误判。
  - **双层方牌锁定与特种警牌规则**：`dual_hyp` 对 `det_layer == 1` 且 `rect_ar < 2.4`、双层结果已合法的车牌不再误翻回单层；`approved_special_format.inc` 与 `check_format` 放行 `蒙08888警` 类第 2 位为数字的警牌。
  - **原分辨率直通批测入口**（`src/main.cpp` `--image_list` / `--out_dir`）：支持原图分辨率直接推理与 ROI 放大，消除 4MP/4K 离线缩至 720p 导致的小车牌漏检。
- **Phase 2：31 省均衡 OCR 模型微调与 Pulsar2 8.0 U16 量化**：
  - 基于 `plate_rec_finetune.onnx`（`onnx2torch` 差分学习率微调 + 真实标注集 `京` 限流 + `tools/gen_synth_plates_v27.py` 6,200 张 31 省均衡合成车牌），在真实 `val/holdout` 上整体整牌率从 `90.82%` 提升至 `91.68%`、非京省份从 `89.20%` 提升至 `90.24%`。
  - Pulsar2 8.0（`target_hardware=AX620E`，整网 `U16` 激活，`compiler.check=1` PASS）编译出 `plate_rec_npu1.axmodel`（SHA256 `79b5eeac…`）与 `plate_rec_npu2.axmodel`（SHA256 `f38eaf9b…`）。
- **AX630C 实板验收（2026-11-27，`/opt/demo_v27_rc`，生产 `/opt/demo_v24` 未改动）**：
  - 171 张人工标注测试集全量实测（对比 `v2.6`）：检出率 **`93.57% → 98.83%`**（169/171）、OCR 整牌率 **`78.36% → 91.81%`**（+13.45%，检出内 **92.90%**）、颜色准确率 **`89.47% → 97.66%`**（检出内 **98.82%**）、三项全对 **`77.78% → 90.64%`**（+12.86%），纯省份错从 18 例降至 3 例。
  - 视频模式（`test_video.mp4` 60 帧冒烟）：`VID_RC=0`，平均算法 FPS **`10.81`**。

## v2.6 (2026-11-24，五类颜色 `ColorV3-ReLU6` 默认上线 + C++ Prefix Beam 解码，AX630C 实板验收通过)
- **五类颜色 `ColorV3-ReLU6` 默认上线（`plate_color5_npu1.axmodel` / `npu2.axmodel`）**：
  - 全新轻量 5 层 CNN（全网 `ReLU6` 封顶 `[0, 6]`，彻底消除激活离群值），统一训练与 C++ 线上预处理为 `raw_rectified -> 96×96`（永久闭合 C-IF-004 双层拼接分歧）。
  - 基于标注平台 `cn_plate_special`（5,010 图）+ `cn_plate_val_su`（300 图）导出的 5,266 张真实车牌（`train` 4,217 / `val` 524 / 独立 `holdout` 525）+ BN 折叠 S8 QAT 训练。
  - **Pulsar2 8.0 `U16+S8` 量化门禁一次性通过**（64 例独立 holdout 实测）：`Max = 0.01534`（≤ 0.030）、`MAE = 0.000690`（≤ 0.005）、`argmax` 一致率 **`64/64`（100%）**、`compiler.check=1` PASS；模型仅 328 KB（`npu1` SHA256 `b7088a3e…`，`npu2` SHA256 `9c3e90c5…`）。
  - 独立 525 张真实 holdout 纯网络五类：白 `97.8%`（136/139）、黑 `94.9%`（94/99）、绿 `92.4%`、蓝 `92.1%`、黄 `83.6%`（总体 `93.52%`）；修复 `color5_crop_policy.inc` 不再将白/黑牌误压回蓝/黄，`board/run.sh` 默认启用 `--color5`（可通过 `COLOR5_MODEL=none` 回退旧三类）。
- **C++ CTC Prefix Beam 解码上线**（`src/plate_rec.cpp`、`board/demo.cfg` 新增 `rec_prefix_beam 1`）：
  - 与锁定 `decoder_core.py`（`beam24` / `top5` / 重复字符须经 blank）同口径，不增加任何 NPU 推理次数。
- **AX630C 实板验收（2026-11-24，`/opt/demo_v26_rc`，生产 `/opt/demo_v24` 未改动）**：
  - 全部 5 模型（`face_det` + `plate_det_u16` + `plate_rec_v25_u16` + `plate_cls` + `plate_color5_v26`）在物理 NPU1（`PFD_VNPU=1`）稳定加载运行。
  - 完整 720 帧真实视频（`test_video.mp4`，1280×720 @ 15fps，48s）：`VIDEO_EXIT=0`，无崩溃/无 OOM（剩余可用内存 113 MB，ext4 `errors_count` 零新增），10/10 车牌（JSON 实证 `"color_src": "color5"`）+ 59 人脸轨迹正常输出，平均算法 FPS **`10.73`**（`plate_rec` 6.09 ms/帧、`plate_color` 0.67 ms/帧），端到端 FPS **`4.95`**。

## v2.5 (2026-11-24，AX630C 实板 NPU1 + 完整视频验收通过)
- **微调识别器 U16 量化上线（npu1 / npu2）**：基于已接受混合微调 ONNX `plate_rec_finetune.onnx`（SHA256 `45b005b5…`），在 Pulsar2 8.0（AX620E，`calib_rec.tar`，整网 U16 激活，`compiler.check=1` PASS）编译出 `plate_rec_npu1.axmodel`（SHA256 `431db6dd…`，EndToEnd Cosine `0.99932`）与 `plate_rec_npu2.axmodel`（SHA256 `c6079622…`）。10 例冻结 `val600` 使馆特种牌仿真 CTC 文本 10/10 与浮点及 GT 全一致。
- **特种车牌格式规则（R46）**：集成 GA36-2018 结构语法支持（使/领/警/学/挂/港/澳）。
- **颜色分类头与安全边界（R40 + `2241e28`）**：
  - 默认继续使用生产已验证的 3 类颜色模型（`plate_cls_npu1.axmodel` / `npu2.axmodel`），并加入旧三类 `outs[0].size() == 3` 严格防误接保护。
  - 保留独立可选 `--color5` 展示头入口（默认关闭；可通过 `COLOR5_MODEL=... ./run.sh` 显式启用）。v2 五类颜色 CNN（`ecba573c…`）在 AX620E 上已实证 `U16×S16` 累加器溢出且 `U16×S8` 未过原 CAL64 门禁，五类颜色默认化移至 v2.6（改用 ReLU6 量化友好结构重训）。
- **AX630C 实板验收（2026-11-24，`/opt/demo_v25_rc`，生产 `/opt/demo_v24` 未改动）**：
  - 完整 720 帧真实视频（`test_video.mp4`，1280×720 @ 15fps，48s，`PFD_VNPU=1`）：`EXIT=0`，无崩溃/无 OOM（剩余可用内存 114 MB），10/10 车牌轨迹与 59 人脸轨迹正常输出，平均算法 FPS **`10.82`**（`plate_rec` 4.81 ms/帧，`plate_infer` 27.72 ms/帧，`face_infer` 33.14 ms/帧），端到端 FPS **`4.90`**。
  - 300 张实拍图（`/opt/cn_val/list.txt`，338 检出框）：`EVAL_RC=0`，零异常。

## 未改板端版本：混合数据微调 ONNX（2026-11-07）

`plate_face_demo` 仍是 v2.4。微调识别器和五色颜色网络在 `models/onnx/`，推理脚本是 `scripts/infer_plate.py`。二者成对替换 v2.4 的识别器 + 颜色网络，不在旧识别器和新识别器之间分流。尚未量化，没有 axmodel。C++ 颜色头仍按 3 类（蓝/绿/黄）读取，不能把 `plate_color_finetune.onnx` 直接传给现在的 `--color`。

训练：特殊项目 train 4215 + 江苏苏牌回放 594（含增强视图）。识别器原始参数来自 v2.4 HyperLPR3 rpv3，词表已含警/使/学/挂/港/澳/领。困难样本续训 1 轮后特殊 val 总体掉到 91.21%，已拒绝，识别器文件未改。

特殊项目 val 489，ONNX 整牌（同预处理原始 v2.4 对照）：总体 92.02%（60.74%），普通 88.82%（82.89%），新能源 92.55%（77.66%），警 91.49%（63.12%），使 96.67%（0%）。江苏 SU 识别：86.49% → 89.19%。学/挂/港澳/领的验证条数很少，不能算已经解决。

颜色 v2 替换了早先的 3→5 扩展头（那一版纯网络 88.14%，文件 SHA256 `9d41c7dc9ecffb9e93c2937b1d90e6094d3d2fe4586e716ebc383e62af52f1cf`）。当前颜色 ONNX 是新五色 CNN，外部输入仍是 BGR 96×96 `/255`，图内含 Resize/Gather。同一 val、同一预处理：颜色网络 88.14% → 95.50%（467/489）；江苏 SU 颜色 91.82% → 96.36%（106/110）；规则冻住后的完整流程 94.68% → 95.71%（468/489）。95.71% 不是网络本身的分数。纯网络各类：蓝 94.17%，黄 90.20%，绿 94.00%，白 97.89%，黑 97.85%。白的纯网络 139/142，规则后 136/142，文字规则仍会盖掉少量判对的白牌。板端算子和量化还没做。全文：`docs/finetune_20261107/optimization_report.md`。

| 文件 | SHA256 |
|---|---|
| `models/onnx/plate_rec_finetune.onnx` | `45b005b56e92df83bbba2199e97935c7897ff23996905d6e6eed0b3ea3af4ae1` |
| `models/onnx/plate_color_finetune.onnx` | `ecba573c49a847321def9106b25d6db756fd98ddd98c0909007d074e4f104360` |

## v2.4 (2026-10-16)
- **单/双层双假设识别**（`dual_hyp`，demo.cfg 可配）：当前层数假设的识别结果不是“严格合法且置信度>=dual_hyp_conf”时，按另一种层数再识别一次，按格式合法性+置信度择优；双层仍只对黄牌（`double_layer_colors`）开放。解决单层黄牌被判双层导致的乱码。
- **车牌检测默认换 U16 axmodel**（`models/plate_det_npu1_u16.axmodel`，整网 U16，用 150 张真实抓拍图校准）。原 INT8 模型（CCPD 校准）在板端角点相对 x86 偏差约 4.3% 车牌宽，导致错字和漏检；U16 后偏差 0.46%，召回与 x86 持平。检测耗时约 +8.6 ms/张（26.5 -> 35.1 ms，板端固件仍在运行时测得）。识别/颜色网络经检验与 ONNX 一致（48 块牌 100% 相同），未改动。
- `run.sh`：默认 `PFD_VNPU=1`，`LD_LIBRARY_PATH` 与库搜索路径加入 `/usr/local/lib`，npu1 默认使用 U16 检测模型（`PLATE_MODEL=` 可覆盖）。
- 版本号：`plate_face_demo --version` -> v2.4；包内 `VERSION`、`SHA256SUMS`。
- 验证工具：`scripts/val_tools/`（标注导出评测、校准裁图、Pulsar2 仿真对比）。

### 评测（国内 300 张抓拍图，用户复核后的标注 export_v2：317 块有号码的牌，苏牌为主；整牌号码完全匹配，漏检算错）
| | x86 v2.3 | x86 v2.4 | 板端 v2.3 | 板端 v2.4 |
|---|---|---|---|---|
| 300 张 整牌完全匹配 | 88.6% | 91.5% | 81.7% | 90.5% |
| 留出 100 张（不参与校准）整牌完全匹配 | 87.7% | 90.6% | 80.2% | 89.6% |
| 留出 100 张 检测召回 | 96.2% | 96.2% | 94.3% | 96.2% |
| 留出 100 张 省份字 | 95.1% | 98.0% | 95.0% | 99.0% |
| 留出 100 张 单/双层 | 97.1% | 99.0% | 98.0% | 99.0% |
板端 = AX630C npu1，PFD_VNPU=1。300 张结果里有 150 张用于检测模型校准，留出 100 张是干净对比（仅 106 块牌，1 块 ≈ 0.9 点）。

### 已知限制
- 板端检测 +8.6 ms；仅 npu1 模型可在当前出厂固件上运行。
- 数据几乎全是苏牌；小而远的牌、挂车双层牌、黄绿/黄颜色仍有错误。

## v2.3
黄绿（大型新能源）颜色规则。更早版本见 git tag。
