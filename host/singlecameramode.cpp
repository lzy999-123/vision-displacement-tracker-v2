#include "singlecameramode.h"

#include <algorithm>
#include <vector>

namespace {
double medianOf(std::vector<double> &v)
{
    const size_t n = v.size();
    const size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    if (n % 2 == 1)
        return v[mid];
    const double upper = v[mid];
    const double lower = *std::max_element(v.begin(), v.begin() + mid);
    return 0.5 * (lower + upper);
}
} // namespace

SingleCameraMode::SingleCameraMode()
{
    for (int i = 0; i < kMaxChannels; ++i)
        m_recorders[i].setChannelIndex(i);
}

void SingleCameraMode::setConfig(const SingleCameraConfig &cfg)
{
    m_config = cfg;
    m_config.activeChannel = std::clamp(m_config.activeChannel, 0, kMaxChannels - 1);
    m_config.alarmThreshold = std::max(0.01, m_config.alarmThreshold);
}

void SingleCameraMode::setActiveChannel(int channelIndex)
{
    m_config.activeChannel = std::clamp(channelIndex, 0, kMaxChannels - 1);
}

void SingleCameraMode::setPlaneMode(DirectionPlaneMode mode)
{
    m_config.planeMode = mode;
}

void SingleCameraMode::setAlarmEnabled(bool enabled)
{
    m_config.alarmEnabled = enabled;
}

void SingleCameraMode::setAlarmThreshold(double threshold)
{
    m_config.alarmThreshold = std::max(0.01, threshold);
}

bool SingleCameraMode::processChannelResult(int channelIndex, const ChannelResult &res,
                                            qint64 timestampMs, const QString &wallClockText)
{
    if (channelIndex < 0 || channelIndex >= kMaxChannels)
        return false;
    // 单摄像头模式直接基于该单路测点做 2D 刚体中值运动记录
    return m_recorders[channelIndex].update(res.points, res.unitIsMm, timestampMs, wallClockText);
}

SingleCameraSummary SingleCameraMode::summarize(const ChannelResult &activeResult) const
{
    SingleCameraSummary out;
    out.activeChannel = m_config.activeChannel;
    out.unitIsMm = activeResult.unitIsMm;
    out.totalPoints = activeResult.points.size();

    std::vector<double> dxList, dyList;
    for (const auto &pt : activeResult.points) {
        if (!pt.valid) {
            ++out.lostPoints;
            continue;
        }
        ++out.validPoints;
        if (!pt.isReference) {
            dxList.push_back(pt.deltaX);
            dyList.push_back(pt.deltaY);
            if (m_config.alarmEnabled && (pt.alarmed || pt.displacement >= m_config.alarmThreshold)) {
                out.hasAlarm = true;
                if (pt.displacement >= out.alarmMaxVal) {
                    out.alarmMaxVal = pt.displacement;
                    out.alarmSource = QStringLiteral("CH%1-%2").arg(m_config.activeChannel + 1).arg(pt.label);
                    out.alarmUnitMm = pt.unitIsMm;
                }
            }
        }
    }
    if (!dxList.empty()) {
        out.hasRigidPosition = true;
        out.rigidDeltaX = medianOf(dxList);
        out.rigidDeltaY = medianOf(dyList);
    }
    return out;
}

void SingleCameraMode::resetMotion(int channelIndex)
{
    if (channelIndex >= 0 && channelIndex < kMaxChannels) {
        m_recorders[channelIndex].reset();
        return;
    }
    for (auto &rec : m_recorders)
        rec.reset();
}

const TargetMotionRecorder &SingleCameraMode::motionRecorder(int channelIndex) const
{
    const int idx = std::clamp(channelIndex, 0, kMaxChannels - 1);
    return m_recorders[idx];
}

const TargetMotionRecorder &SingleCameraMode::activeMotionRecorder() const
{
    return m_recorders[m_config.activeChannel];
}
