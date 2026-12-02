# 基于视觉的多监测点位移跟踪系统（ESP32-CAM 无线图传 + Qt 上位机）

本工程面向**多监测点高精度视觉位移跟踪与空间轨迹还原**场景：下位机基于 **ESP32-CAM（OV3660）** `adaptive-udp-v26` 无线 UDP 图传协议（`VID1`，端口 `5006`）持续推流，上位机基于 **Qt 6.10.1 + OpenCV 4.12** 实现单/双摄像头双模监测、YOLOv8-Seg 语义自动识物、亚像素多点跟踪、静态参考点防抖、物理毫米标定、实时位移波形、2D 平滑运动轨迹画布、分段路程方向统计以及 CSV 导出与串口报警联动。

## 核心能力

1. **三路 ESP32-CAM 无线自动接入与图传控制**
   - 局域网 UDP 广播自动发现并按 `DEVICE_ID`（1~3）固定绑定通道，支持一键重连与手动 IP 接入。
   - 支持在线实时切换 `320×240 / 640×480 / 800×600` 分辨率档位及硬件 JPEG 质量（锁定 `q=30/24/20/16` 或自适应 `18~42`）。

2. **单摄像头 / 双摄像头独立解耦架构**
   - **单摄像头模式（`host/singlecameramode.h/.cpp`）**：专注单路画面 2D 位移、路程、方向与平面轨迹监测，自动适配所选在线设备。
   - **双摄像头正交融合模式（`host/dualcameramode.h/.cpp`）**：任意指定“正视（提供 `ΔX/ΔY`）+ 侧视（提供 `ΔZ/ΔY`）”两路配对，支持 `±Z` 极性反转、**刚体中值融合**与**逐点序号配对**两种策略。
   - **双摄帧对同步门控 + 时间戳线性插值对齐**：仅在正视与侧视均更新新帧后推进 3D 融合，并按公共时间戳 $\min(t_1, t_2)$ 对较新一路线性插值对齐，消除两路帧交替到达导致的直角阶梯锯齿与圆周相位畸变。
   - **跨摄像头外观指纹联动锁目标**：在任意一路框选或自动识物后，自动提取类别与 HSV/色相直方图指纹并在对侧相机中精准锁定同一目标。

3. **多算法亚像素跟踪与防漂移/防串台机制（`host/multipointtracker.cpp`）**
   - **LK 光流 + 局部模板重锚**：4 层 `25×25` 双向金字塔光流、基准模板自匹配零偏校正与速度自适应平滑滤波，兼顾静止抗抖与快速移动响应。
   - **深色圆点 / 亮斑 LED 亚像素质心**：Otsu 分割 + 边缘灰度加权质心计算，抗 JPEG 压缩噪声。
   - **YOLOv8-Seg 语义选点与低频非阻塞重锁（`host/yolosegmenter.cpp`）**：自动识别前景目标（未知类别自动回退轻量 GrabCut 抠图），优先提取高对比关键特征点并避开透明反光区；内置 ZNCC + 局部色相防粘背景校验与严格颜色门控，目标离开画面立即判丢跟，杜绝粘背景或串台至异色干扰物。

4. **静态参考点（REF）防抖与物理尺度标定（`px → mm`）**
   - `Shift + 左键` 点击背景固定点（或右键已有测点设为 `REF`），自动扣除相机支架晃动与温漂。
   - 支持**两点比例尺标定（`mm/px`）**与**四点平面单应性标定（消除斜拍透视畸变）**。

5. **多维可视化看板、数据导出与可选硬件联动**
   - **实时位移波形（`host/displacementplot.cpp`）**：支持 `|ΔP| / ΔX / ΔY / ΔZ(双摄) / 累计路程 S` 切换与 `10s / 20s / 60s` 时间窗，表格/图例/画面双向联动高亮，支持隐藏或虚线查看丢失曲线。
   - **2D 运动轨迹画布（`host/trajectorycanvas.cpp`）**：1:1 等比例网格、自动适配 / 滚轮缩放 / 左键拖拽平移 / 双击复位，内置**防过冲三次平滑曲线**（可在界面一键切换平滑曲线/原始折线）、净位移矢量提示以及**丢跟/遮挡断档保护**（重锁跨空跳变以细虚线提示且不计入实测路程）。
   - **运动路程与方向（`host/motiontracker.h`）**：支持“平面（前后左右）”与“立面（上下左右）”视角切换，自动按拐点与停顿切分八方位分段历程。
   - **CSV 导出与串口声光报警（`host/serialalert.cpp`）**：支持一键导出含时间戳、各分量位移、路程、速率与方向角的 CSV；位移超限报警默认关闭、按需勾选启用，开启后可通过 `115200` 串口输出 `ALARM,<来源>,<数值>,<单位>` / `OK`。

## 目录结构

```text
.
├── esp32cam/                     # ESP32-CAM (OV3660) 无线 UDP 图传固件与烧录脚本
│   ├── displacement_cam/         # 主固件源码（secrets.h 需按 secrets.example.h 本地创建）
│   ├── build.ps1                 # Arduino-ESP32 编译与串口烧录脚本
│   └── README.md                 # 固件协议、硬件接线与烧录说明
├── host/                         # Qt 6 + OpenCV 4 上位机源码、构建脚本与单元测试
│   ├── MultiPointTracker.pro     # 上位机主工程
│   ├── core.pri                  # 主程序与测试共用的无界面核心模块
│   ├── singlecameramode.h/.cpp   # 单摄像头独立 2D 业务逻辑
│   ├── dualcameramode.h/.cpp     # 双摄像头正交 3D 融合与时间同步逻辑
│   ├── multipointtracker.h/.cpp  # 多点亚像素跟踪、模板重锚与防串台校验
│   ├── yolosegmenter.h/.cpp      # OpenCV DNN YOLOv8-Seg 实例分割封装
│   ├── trajectorycanvas.h/.cpp   # 2D 平面运动轨迹画布（平滑曲线 + 断档保护）
│   ├── displacementplot.h/.cpp   # 实时位移波形控件
│   ├── motiontracker.h           # 分段运动路程与八方位方向记录器
│   ├── mainwindow.h/.cpp         # 主窗口界面与模式调度
│   ├── models/                   # 放置 yolov8n-seg.onnx（.gitignore 已忽略）
│   ├── tests/                    # QtTest 单元测试（14 项核心与回归用例）
│   ├── build.cmd / deploy.ps1    # 命令行编译与运行库部署脚本
│   └── run.cmd                   # 一键编译、部署并启动上位机
└── tools/
    └── fake_esp32cam.py          # 无硬件模拟 1~3 台 ESP32-CAM 推流联调脚本
```

## 环境依赖与模型准备

- **编译环境（Windows）**：Qt `6.10.1`（MSVC 2022 64-bit）、Visual Studio 2022（`vcvars64.bat`）、OpenCV `4.12`（默认路径见 [host/build.cmd](host/build.cmd) 与 [host/opencv.pri](host/opencv.pri)，可通过环境变量覆盖）。
- **YOLOv8-Seg 模型文件**：仓库通过 `.gitignore` 排除了大体积 `*.onnx` 文件。首次克隆到新机器时，将 `yolov8n-seg.onnx`（输入尺寸 `640×640`）放入 `host/models/yolov8n-seg.onnx` 即可；`deploy.ps1` 会自动将其复制到 `host/build/run/models/`。若尚未准备模型，上位机仍可正常运行手工布点、GrabCut 前景抠图和圆点/LED 质心跟踪。
  ```powershell
  # 如需自行导出标准 YOLOv8n-Seg ONNX 模型（需 Python ultralytics 环境）
  yolo export model=yolov8n-seg.pt format=onnx imgsz=640 opset=12
  ```

## 构建、测试与运行

### 1. 编译上位机与单元测试

```powershell
cd host

# 编译主程序与单元测试
.\build.cmd release MultiPointTracker.pro
.\build.cmd release tests\displacement_test.pro

# 部署 Qt / OpenCV 运行库与模型至 host/build/run/
.\deploy.ps1 -Executables MultiPointTracker,displacement_test

# 运行 14 项单元测试（输出详细报告至控制台/文件）
.\build\run\displacement_test.exe -o build\test_report.txt,txt
Get-Content build\test_report.txt

# 启动上位机（或直接运行 host\run.cmd）
.\build\run\MultiPointTracker.exe
```

### 2. 无硬件仿真联调

没有 ESP32-CAM 硬件时，可先启动内置模拟推流器再打开上位机：

```powershell
python tools\fake_esp32cam.py --count 2 --fps 20
```

### 3. ESP32-CAM 固件编译与烧录

详见 [esp32cam/README.md](esp32cam/README.md)：复制 `esp32cam/displacement_cam/secrets.example.h` 为 `secrets.h` 填写 2.4 GHz Wi-Fi 信息后，使用 `.\esp32cam\build.ps1` 分别为 `DEVICE_ID` 1~3 编译并烧录。

## 常用操作与测量提示

- **布点交互**：视频画面左键单击添加单点，`Shift + 左键` 添加静态参考点 `REF`，左键拖拽框选自动提取前景关键点，右键点位可切换 `REF`/删除，点“自动识物”可触发全图 YOLOv8-Seg 锁定。
- **绕圈 / 平面轨迹测试**：
  - 桌面水平绕圈建议使用**双摄像头模式**（正视 + 侧视正交 90° 摆放，视角选 **“平面 (前后左右)”**），让目标尽量**平动**（避免将高纹理/商标面旋转至背面导致丢跟），并对两路完成毫米标定以保证 `X/Z` 比例一致。
  - 单摄像头模式下，若要还原 2D 平面圆周轨迹，需采用**俯拍 + 四点平面标定**或在**垂直立面**内运动。
