#pragma once

#include <QMetaType>
#include <QString>

// 上位机视觉跟踪工作模式：
// - SingleCamera：单摄像头独立 2D 监测逻辑（详见 singlecameramode.h/.cpp）
// - DualCamera：  双摄像头正交/立体融合逻辑（详见 dualcameramode.h/.cpp）
// 两种模式的业务逻辑完全解耦，后续可分别在对应文件中独立修改和调优。
enum class CameraWorkMode {
    SingleCamera = 0,
    DualCamera = 1
};
Q_DECLARE_METATYPE(CameraWorkMode)

inline QString cameraWorkModeKey(CameraWorkMode mode)
{
    return (mode == CameraWorkMode::DualCamera)
        ? QStringLiteral("dual")
        : QStringLiteral("single");
}

inline CameraWorkMode cameraWorkModeFromKey(const QString &key)
{
    return (key.compare(QStringLiteral("dual"), Qt::CaseInsensitive) == 0)
        ? CameraWorkMode::DualCamera
        : CameraWorkMode::SingleCamera;
}
