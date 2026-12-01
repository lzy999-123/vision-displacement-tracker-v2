#pragma once

#include <QString>
#include <QVector>

#include <array>

#include "channel.h"
#include "motiontracker.h"

// ============================================================================
// 单摄像头模式独立逻辑模块（SingleCameraMode）
// 所有“单摄像头 2D 位移监测、方向路程统计、报警判定”逻辑均集中在此处，
// 与双摄像头融合逻辑完全隔离，方便单独迭代与调参。
// ============================================================================

struct SingleCameraConfig {
    int activeChannel = 0; // 当前选中的单摄像头通道索引（0=CAM1, 1=CAM2, 2=CAM3）
    DirectionPlaneMode planeMode = DirectionPlaneMode::HorizontalPlane;
    bool alarmEnabled = true;    // 是否启用超限报警
    double alarmThreshold = 200.0; // 位移超限门限（标定后为 mm，否则为 px）
};

struct SingleCameraSummary {
    int activeChannel = 0;
    int totalPoints = 0;
    int validPoints = 0;
    int lostPoints = 0;
    bool hasAlarm = false;
    QString alarmSource;
    double alarmMaxVal = 0.0;
    bool alarmUnitMm = false;
    bool unitIsMm = false;

    // 刚体中值位置（供单摄 2D 轨迹画布实时显示，抗单点微抖）
    bool hasRigidPosition = false;
    double rigidDeltaX = 0.0;
    double rigidDeltaY = 0.0;
};

class SingleCameraMode
{
public:
    static constexpr int kMaxChannels = 3;

    SingleCameraMode();

    void setConfig(const SingleCameraConfig &cfg);
    SingleCameraConfig config() const { return m_config; }

    void setActiveChannel(int channelIndex);
    int activeChannel() const { return m_config.activeChannel; }

    void setPlaneMode(DirectionPlaneMode mode);
    void setAlarmEnabled(bool enabled);
    void setAlarmThreshold(double threshold);

    // 单摄像头核心帧处理入口：更新对应通道的单目 2D 分段运动记录器
    // 返回值：运动记录是否发生变化（用于通知 UI 刷新）
    bool processChannelResult(int channelIndex, const ChannelResult &res, qint64 timestampMs,
                              const QString &wallClockText = QString());

    // 汇总当前活动单摄像头的点位状态与报警结果
    SingleCameraSummary summarize(const ChannelResult &activeResult) const;

    // 重置单摄像头运动记录（channelIndex < 0 表示重置全部通道）
    void resetMotion(int channelIndex = -1);

    const TargetMotionRecorder &motionRecorder(int channelIndex) const;
    const TargetMotionRecorder &activeMotionRecorder() const;

private:
    SingleCameraConfig m_config;
    std::array<TargetMotionRecorder, kMaxChannels> m_recorders;
};
