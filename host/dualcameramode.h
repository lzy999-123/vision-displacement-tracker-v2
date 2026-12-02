#pragma once

#include <QMetaType>
#include <QPointF>
#include <QString>
#include <QVector>

#include <deque>
#include <utility>

#include "channel.h"
#include "fusion3d.h"
#include "motiontracker.h"

// ============================================================================
// 双摄像头模式独立逻辑模块（DualCameraMode）
// 所有“双视角时间对齐、刚体中值 / 逐点 3D 合成、统一世界坐标方向与路程、
// 3D 速率与报警”逻辑均集中在此处，与单摄像头逻辑完全解耦。
// 后续如要扩展透视深度比例尺补偿、双目棋盘格三角测量、卡尔曼滤波等，
// 只需修改 dualcameramode.h/.cpp，不会影响单摄像头模式。
// ============================================================================

enum class DualFusionStrategy {
    RigidMedian = 0, // 刚体中值融合：两路各自取有效测点中值位移再合成（推荐，适合自动识物多点）
    IndexedPair = 1  // 逐点序号配对：P1 配 P1、P2 配 P2（适合双画面手工一一对应布点）
};
Q_DECLARE_METATYPE(DualFusionStrategy)

struct DualCameraConfig {
    int primaryChannel = 0;       // 正视/主视通道索引（提供左右 ΔX 及垂直参考 ΔY）
    int secondaryChannel = 1;     // 侧视/副视通道索引（90° 侧视，水平位移映射为前后深度 ΔZ）
    bool invertDepthAxis = false; // 侧视方向反转：控制侧视摆放在正视左/右侧时的 ±Z 符号
    qint64 maxSyncSkewMs = 300;   // 双路帧时间戳同步容差 (ms)
    DualFusionStrategy strategy = DualFusionStrategy::RigidMedian;
    DirectionPlaneMode planeMode = DirectionPlaneMode::HorizontalPlane;
    bool alarmEnabled = true;     // 是否启用 3D 超限报警
    double alarmThreshold = 200.0; // 双摄 3D 合成净位移报警门限（mm 或 px）
    double stationaryDeadzonePx = 0.45; // 双摄融合静止死区（px），消除静止时的亚像素微抖
};

struct DualCameraResult {
    bool valid = false;            // 双路是否同步、同单位且均存在有效非参考测点
    bool framePairUpdated = false; // 本次是否完成了正视+侧视双路新帧配对推进（防 2D 轨迹/波形阶梯锯齿）
    bool timeAligned = false;      // 是否已通过时间戳对齐/线性插值消除两路相位差
    bool unitIsMm = false;         // 两路是否均完成物理毫米标定
    bool alarmed = false;          // 3D 净位移是否超过门限
    int primaryChannel = 0;
    int secondaryChannel = 1;
    int primaryPointCount = 0;     // 正视有效非参考测点数
    int secondaryPointCount = 0;   // 侧视有效非参考测点数
    qint64 skewMs = 0;             // 两路最新帧时间差 (ms)
    qint64 timestampMs = -1;
    qint64 alignedTimestampMs = -1; // 对齐后的双摄公共时间戳 (ms)

    // 统一世界坐标系下的 3D 合成位移：
    // deltaX: 正视水平（右为正）
    // deltaY: 双视角垂直均值（下为正）
    // deltaZ: 侧视水平映射为正视深度（默认向右为正；勾选 invertDepthAxis 取反）
    double deltaX = 0.0;
    double deltaY = 0.0;
    double deltaZ = 0.0;
    double magnitude3D = 0.0;      // 3D 空间净位移 sqrt(dx^2 + dy^2 + dz^2)
    double planeMagnitudeXZ = 0.0; // 水平地面净位移 hypot(dx, dz)
    double maxMagnitude3D = 0.0;   // 历史峰值 3D 位移
    double pathLength3D = 0.0;     // 累计 3D 空间路程
    double speed3D = 0.0;          // 瞬时 3D 速率（mm/s 或 px/s）
    double motionAngleDeg = 0.0;   // 投影平面运动方向角 [0, 360)
    bool hasMotionDirection = false;

    // 逐点配对 3D 结果（可用于核对多点逐一配对情况）
    QVector<Fusion3DPoint> pairedPoints;

    // 中文状态说明（用于顶部双摄融合状态横幅）
    QString statusText;
};

class DualCameraMode
{
public:
    static constexpr int kMaxChannels = 3;

    DualCameraMode();

    void setConfig(const DualCameraConfig &cfg);
    DualCameraConfig config() const { return m_config; }

    void setChannels(int primaryCh, int secondaryCh);
    void setInvertDepthAxis(bool invert);
    void setMaxSyncSkewMs(qint64 maxSkewMs);
    void setStrategy(DualFusionStrategy strategy);
    void setPlaneMode(DirectionPlaneMode mode);
    void setAlarmEnabled(bool enabled);
    void setAlarmThreshold(double threshold);
    void setStationaryDeadzonePx(double deadzonePx);

    // 双摄像头核心帧融合入口：输入正视与侧视最新帧结果，计算 3D 合成位移与融合运动历程
    // 返回值：双摄融合分段运动记录是否发生变化（用于通知 UI 刷新）
    bool update(const ChannelResult &primaryRes, qint64 primaryTsMs,
                const ChannelResult &secondaryRes, qint64 secondaryTsMs,
                qint64 nowMs, const QString &wallClockText = QString());

    // 重置双摄融合历史（归零、清点、切换配对通道或切换平面视角时调用）
    void resetMotion();

    const DualCameraResult &lastResult() const { return m_lastResult; }
    const TargetMotionRecorder &motionRecorder() const { return m_motionRecorder; }

private:
    struct Vec3 {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
    };

    struct AxisSample {
        qint64 tsMs = -1;
        quint64 seq = 0;
        double mainOut = 0.0;
        double vertOut = 0.0;
        double mainPx = 0.0;
        double vertPx = 0.0;
    };

    static double medianOf(std::vector<double> &values);
    static void pushAxisHistory(std::deque<AxisSample> &hist, const AxisSample &sample);
    static bool interpolateAxisAt(const std::deque<AxisSample> &hist, qint64 targetTsMs,
                                  qint64 maxGapMs, AxisSample *outSample);

    DualCameraConfig m_config;
    DualCameraResult m_lastResult;
    TargetMotionRecorder m_motionRecorder;

    bool m_hasUnitState = false;
    bool m_lastUnitIsMm = false;
    double m_peakDisp3D = 0.0;
    double m_pathLength3D = 0.0;

    bool m_hasPathAnchor = false;
    Vec3 m_pathAnchorPx;
    Vec3 m_pathAnchorOut;

    bool m_hasFusedSeq = false;
    quint64 m_lastFusedPrimarySeq = 0;
    quint64 m_lastFusedSecondarySeq = 0;

    std::deque<AxisSample> m_primaryHistory;
    std::deque<AxisSample> m_secondaryHistory;

    std::deque<std::pair<qint64, Vec3>> m_speedHistory;
    std::deque<std::pair<qint64, QPointF>> m_dirHistoryPx;
    double m_dirCos = 1.0;
    double m_dirSin = 0.0;
    bool m_hasDirection = false;
    double m_lastAngleDeg = 0.0;
};
