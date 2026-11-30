# 基于视觉的多监测点位移跟踪系统（ESP32-CAM 无线图传 + Qt 上位机）

本工程针对**多监测点高精度视觉位移跟踪**设计，底层直接复用经过验证的 ESP32-CAM `adaptive-udp-v26` 无线 UDP 图传协议（`VID1` 端口 `5006`），上位机采用 **Qt 6.10.1 + OpenCV 4.12** 实现多点独立跟踪、亚像素定位、静态参考点防抖、物理毫米标定、实时波形绘制及串口报警联动。

## 核心能力

1. **三路 ESP32-CAM 无线自动接入**：
   - 支持局域网 UDP 广播自动发现与 `DEVICE_ID`（1~3）绑定，兼容动态分辨率切换（`320×240 / 640×480 / 800×600`）及硬件 JPEG 质量控制。
2. **多模式亚像素多点跟踪（`MultiPointTracker`）**：
   - **LK 光流 + 局部模板重锚**：左键点击任意自然纹理点即可跟踪，内置前向-后向一致性校验与局部 ZNCC 模板防漂移恢复。
   - **深色圆点 / 亮斑 LED 亚像素质心**：基于 Otsu 阈值与边缘灰度加权质心计算，抗 ESP32-CAM JPEG 压缩噪声，实现亚像素级稳定定位。
   - **拖拽框选批量布点**：在画面上左键拖拽矩形框，可自动识别框内多个靶标点。
3. **静态参考点（REF）防抖补偿**：
   - 按住 `Shift + 左键` 点击背景固定点（或右键已有测点设为 `REF`），自动扣除相机支架晃动/温漂带来的全图位移。
4. **物理尺度标定（px → mm）与 3D 正交合成**：
   - 支持**两点比例尺标定（mm/px）**与**四点平面单应性标定（消除斜拍透视畸变）**。
   - 当通道 1（正视）与通道 2（侧视）同时存在有效测点时，自动合成三维空间位移 $(\Delta X, \Delta Y, \Delta Z)$。
5. **实时波形图、CSV 导出与串口硬件联动**：
   - 内置纯 `QPainter` 实时多点位移曲线（支持 `|ΔP| / ΔX / ΔY` 切换及 `10s / 20s / 60s` 时间窗）。
   - 支持一键导出带时间戳的 CSV 数据，以及通过 `QSerialPort`（115200 波特率）在位移超限时向单片机/声光报警模块发送 `ALARM,...` 指令。

## 构建与运行

```powershell
# 在 host/ 目录下编译主程序与单元测试并部署运行库
cd host
.\build.cmd release MultiPointTracker.pro
.\build.cmd release tests\displacement_test.pro
.\deploy.ps1 -Executables @('MultiPointTracker', 'displacement_test')

# 运行单元测试
.\build\run\displacement_test.exe

# 启动上位机
.\build\run\MultiPointTracker.exe
```
