# AX620Q (`AX620QP_CHIP`) `v3.0` 实板性能与帧率测试报告

- **测试日期**：2026-12-05
- **仓库版本**：`v3.0`（`main`）
- **测试输入**：`test_data/test_video.mp4`（`1280×720 @ 15.00 fps`）
- **NPU 运行模式**：`PFD_VNPU=1`（`npu1` 系列 `.axmodel`）

---

## 1. 硬件与系统环境

| 项目 | 实测信息 |
| :--- | :--- |
| **芯片型号** | `AX620QP_CHIP` |
| **CPU 架构** | `armv7l`（ARMv7 `vfpv4` / `neon`） |
| **C 运行库** | `uClibc-1.0.31`（`/lib/ld-uClibc.so.1`） |
| **OS 内存** | 总计 `184 MB`（空闲 ~`94 MB` / 可用 ~`110 MB`） |
| **CMM 内存** | 总计 `320 MB`（已用 `177 MB` / 剩余 ~`143 MB`） |
| **AX Engine / SDK** | `engine version: 2.10.1s`（`ax_cmm V3.0.0_20250609173500`，`/usr/local/lib/libax_engine.so`） |
| **交叉编译工具链** | `arm-AX620E-linux-uclibcgnueabihf` + `ax620e_bsp_sdk/msp/out/arm_uclibc` |

> [!NOTE]
> AX620Q 为 **32 位 `armv7l uClibc`** 平台，不可直接运行 AX630C 的 `aarch64 glibc` 二进制，须使用 `arm-AX620E-linux-uclibcgnueabihf` 工具链重新编译（产物 `plate_face_demo.stripped` 约 `4.5 MB`）。

---

## 2. 720p 视频帧率汇总

| 测试场景 | 模型配置 | 帧数 | **纯算法平均 FPS (`algo_total`)** | 端到端平均 FPS（含解码/叠加/编码） | 备注 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **全流程（人脸 + 车牌，`-o none`）** | 全 5 模型 (`NPU1`) | 120 | **`11.12 FPS`**（`89.91 ms`） | `8.61 FPS`（`116.17 ms`） | 含 `decode 22.80 ms` |
| **纯车牌分支（不含人脸，`-o none`）** | 4 模型 (`NPU1`) | 120 | **`19.51 FPS`**（`51.26 ms`） | `12.88 FPS`（`77.62 ms`） | 含 `decode 23.72 ms` |
| **全流程 + 软编码 MP4（`-o mp4`）** | 全 5 模型 (`NPU1`) | 60 | **`9.76 FPS`**（`102.44 ms`） | `4.41 FPS`（`226.82 ms`） | 软编码 `mp4v` 耗时 `97.08 ms/帧` |

---

## 3. 分模块平均耗时明细（全 5 模型，120 帧 `-o none`）

| 模块 | 单帧/单牌平均耗时 | 统计次数 | 说明 |
| :--- | :---: | :---: | :--- |
| **`decode`** | `22.80 ms` | `n=120` | OpenCV/FFmpeg 软解 720p |
| **`face_pre / face_infer / face_post`** | `9.27 / 26.05 / 0.78 ms` | `n=120` | `face_det` 合计 `36.10 ms` |
| **`plate_pre / plate_infer / plate_post`** | `8.80 / 24.59 / 0.54 ms` | `n=120` | `plate_det` (U16) 合计 `33.93 ms` |
| **`plate_roi`** | `7.09 ms` | `n=120` | 120 帧共触发 30 次低分 ROI 复检 |
| **`rec_per_plate` (`plate_rec` U16)** | `44.44 ms / 牌` | `n=20` | 均摊到每帧 `7.41 ms` |
| **`color_per_plate` (`ColorV3` + `cls`)** | `4.14 ms / 牌` | `n=20` | 均摊到每帧 `0.69 ms` |
| **`track / bestshot / draw`** | `0.17 / 3.54 / 3.44 ms` | `n=120` | `ByteTrack(C-BIoU)` + 抓拍与叠加 |
| **合并输出车牌** | — | 2 条 | `皖ALJ233 蓝 单` (`votes=4.22`)、`皖AZ661H 蓝 单` (`votes=9.61`) |

---

## 4. 工程落地建议

1. **双流部署算力评估**：纯车牌分支在 AX620Q 上纯算法可达 **`19.51 FPS`**，全流程（人脸+车牌）可达 **`11.12 FPS`**，可充分满足 IPC `720p` 子码流检测 + `2592×1520` 主码流映射裁剪识别的实时性要求。
2. **避免板端 CPU 软编码**：AX620Q 系统内存仅 `184 MB`（可用约 `108 MB`），且 OpenCV `mp4v` 软编码单帧耗时高达 `97 ms`（直接把端到端帧率拉低至 `4.41 FPS`）。生产环境应直接使用硬件 `VDEC/VENC` 与内存帧对接。
3. **存储与部署目录**：部分固件 `/usr/local/app/extend` 为只读挂载；临时自测可流式解压至 `/tmp`（`tmpfs` 约 `92 MB`，需控制模型包体积，仅放 `npu1` 模型即可）。
