#include "dualcameramode.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr double kPathDeadbandPx = 1.2;
constexpr double kDirMinStepPx = 1.8;
constexpr qint64 kSpeedWindowMs = 350;
constexpr qint64 kDirWindowMs = 500;
} // namespace

DualCameraMode::DualCameraMode()
    : m_motionRecorder(-1) // -1 代表双摄融合通道
{
}

void DualCameraMode::setConfig(const DualCameraConfig &cfg)
{
    const bool channelsChanged = (cfg.primaryChannel != m_config.primaryChannel ||
                                  cfg.secondaryChannel != m_config.secondaryChannel);
    const bool axisOrPlaneChanged = (cfg.invertDepthAxis != m_config.invertDepthAxis ||
                                     cfg.planeMode != m_config.planeMode ||
                                     cfg.strategy != m_config.strategy);
    m_config = cfg;
    m_config.primaryChannel = std::clamp(m_config.primaryChannel, 0, kMaxChannels - 1);
    m_config.secondaryChannel = std::clamp(m_config.secondaryChannel, 0, kMaxChannels - 1);
    if (m_config.primaryChannel == m_config.secondaryChannel)
        m_config.secondaryChannel = (m_config.primaryChannel + 1) % kMaxChannels;
    m_config.maxSyncSkewMs = std::clamp<qint64>(m_config.maxSyncSkewMs, 50, 3000);
    m_config.alarmThreshold = std::max(0.01, m_config.alarmThreshold);

    if (channelsChanged || axisOrPlaneChanged)
        resetMotion();
}

void DualCameraMode::setChannels(int primaryCh, int secondaryCh)
{
    DualCameraConfig cfg = m_config;
    cfg.primaryChannel = primaryCh;
    cfg.secondaryChannel = secondaryCh;
    setConfig(cfg);
}

void DualCameraMode::setInvertDepthAxis(bool invert)
{
    if (m_config.invertDepthAxis == invert)
        return;
    m_config.invertDepthAxis = invert;
    resetMotion();
}

void DualCameraMode::setMaxSyncSkewMs(qint64 maxSkewMs)
{
    m_config.maxSyncSkewMs = std::clamp<qint64>(maxSkewMs, 50, 3000);
}

void DualCameraMode::setStrategy(DualFusionStrategy strategy)
{
    if (m_config.strategy == strategy)
        return;
    m_config.strategy = strategy;
    resetMotion();
}

void DualCameraMode::setPlaneMode(DirectionPlaneMode mode)
{
    if (m_config.planeMode == mode)
        return;
    m_config.planeMode = mode;
    resetMotion();
}

void DualCameraMode::setAlarmEnabled(bool enabled)
{
    m_config.alarmEnabled = enabled;
}

void DualCameraMode::setAlarmThreshold(double threshold)
{
    m_config.alarmThreshold = std::max(0.01, threshold);
}

void DualCameraMode::setStationaryDeadzonePx(double deadzonePx)
{
    m_config.stationaryDeadzonePx = std::max(0.0, deadzonePx);
}

void DualCameraMode::resetMotion()
{
    m_motionRecorder.reset();
    m_hasUnitState = false;
    m_lastUnitIsMm = false;
    m_peakDisp3D = 0.0;
    m_pathLength3D = 0.0;
    m_hasPathAnchor = false;
    m_pathAnchorPx = Vec3{};
    m_pathAnchorOut = Vec3{};
    m_hasFusedSeq = false;
    m_lastFusedPrimarySeq = 0;
    m_lastFusedSecondarySeq = 0;
    m_speedHistory.clear();
    m_dirHistoryPx.clear();
    m_hasDirection = false;
    m_lastAngleDeg = 0.0;

    m_lastResult.maxMagnitude3D = 0.0;
    m_lastResult.pathLength3D = 0.0;
    m_lastResult.speed3D = 0.0;
    m_lastResult.hasMotionDirection = false;
}

double DualCameraMode::medianOf(std::vector<double> &values)
{
    const size_t n = values.size();
    const size_t mid = n / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    if (n % 2 == 1)
        return values[mid];
    const double upper = values[mid];
    const double lower = *std::max_element(values.begin(), values.begin() + mid);
    return 0.5 * (lower + upper);
}

bool DualCameraMode::update(const ChannelResult &primaryRes, qint64 primaryTsMs,
                            const ChannelResult &secondaryRes, qint64 secondaryTsMs,
                            qint64 nowMs, const QString &wallClockText)
{
    DualCameraResult out;
    out.primaryChannel = m_config.primaryChannel;
    out.secondaryChannel = m_config.secondaryChannel;
    out.timestampMs = nowMs;

    QVector<PointMeasurement> p1, p2;
    for (const auto &pt : primaryRes.points) {
        if (!pt.isReference && pt.valid)
            p1.append(pt);
    }
    for (const auto &pt : secondaryRes.points) {
        if (!pt.isReference && pt.valid)
            p2.append(pt);
    }
    out.primaryPointCount = p1.size();
    out.secondaryPointCount = p2.size();

    const int pIdx1 = m_config.primaryChannel + 1;
    const int sIdx1 = m_config.secondaryChannel + 1;

    if (p1.isEmpty() || p2.isEmpty()) {
        if (p1.isEmpty() && p2.isEmpty()) {
            out.statusText = QStringLiteral("双摄融合：需在正视(CAM%1)与侧视(CAM%2)均添加有效测点")
                                 .arg(pIdx1)
                                 .arg(sIdx1);
        } else if (p1.isEmpty()) {
            out.statusText = QStringLiteral("双摄融合：等待正视(CAM%1)添加有效测点（侧视 CAM%2 已有 %3 点）")
                                 .arg(pIdx1)
                                 .arg(sIdx1)
                                 .arg(p2.size());
        } else {
            out.statusText = QStringLiteral("双摄融合：等待侧视(CAM%1)添加有效测点（正视 CAM%2 已有 %3 点）")
                                 .arg(sIdx1)
                                 .arg(pIdx1)
                                 .arg(p1.size());
        }
        out.maxMagnitude3D = m_peakDisp3D;
        out.pathLength3D = m_pathLength3D;
        m_lastResult = out;
        return m_motionRecorder.updateFusedSample(QPointF(), QPointF(), false,
                                                  m_lastUnitIsMm, nowMs, wallClockText);
    }

    const bool unit1Mm = p1.first().unitIsMm;
    const bool unit2Mm = p2.first().unitIsMm;
    if (unit1Mm != unit2Mm) {
        out.statusText = QStringLiteral("双摄融合：单位不一致（正视 CAM%1=%2，侧视 CAM%3=%4，请两路均完成 mm 标定）")
                             .arg(pIdx1)
                             .arg(unit1Mm ? QStringLiteral("mm") : QStringLiteral("px"))
                             .arg(sIdx1)
                             .arg(unit2Mm ? QStringLiteral("mm") : QStringLiteral("px"));
        out.maxMagnitude3D = m_peakDisp3D;
        out.pathLength3D = m_pathLength3D;
        m_lastResult = out;
        return m_motionRecorder.updateFusedSample(QPointF(), QPointF(), false,
                                                  m_lastUnitIsMm, nowMs, wallClockText);
    }

    const qint64 skewMs = (primaryTsMs >= 0 && secondaryTsMs >= 0)
        ? std::abs(primaryTsMs - secondaryTsMs)
        : 0;
    out.skewMs = skewMs;
    if (primaryTsMs >= 0 && secondaryTsMs >= 0 && skewMs > m_config.maxSyncSkewMs) {
        out.statusText = QStringLiteral("双摄融合：帧未同步（CAM%1 与 CAM%2 时间差 %3 ms > 容差 %4 ms）")
                             .arg(pIdx1)
                             .arg(sIdx1)
                             .arg(skewMs)
                             .arg(m_config.maxSyncSkewMs);
        out.maxMagnitude3D = m_peakDisp3D;
        out.pathLength3D = m_pathLength3D;
        m_lastResult = out;
        return m_motionRecorder.updateFusedSample(QPointF(), QPointF(), false,
                                                  unit1Mm, nowMs, wallClockText);
    }

    const bool unitIsMm = unit1Mm && unit2Mm;
    if (m_hasUnitState && m_lastUnitIsMm != unitIsMm)
        resetMotion();
    m_hasUnitState = true;
    m_lastUnitIsMm = unitIsMm;

    const double sideSign = m_config.invertDepthAxis ? -1.0 : 1.0;

    // 保留逐点正交配对结果（便于对比或按序号配对模式使用）
    out.pairedPoints = Fusion3D::computeOrthogonal(primaryRes.points, primaryTsMs,
                                                   secondaryRes.points, secondaryTsMs,
                                                   m_config.maxSyncSkewMs, sideSign);

    Vec3 fusedOut;
    Vec3 fusedPx;

    if (m_config.strategy == DualFusionStrategy::IndexedPair && !out.pairedPoints.isEmpty()) {
        // 逐点序号配对策略：取全部有效配对点的均值作为整体刚体代表
        int validPairs = 0;
        double sumDx = 0.0, sumDy = 0.0, sumDz = 0.0;
        double sumPxX = 0.0, sumPxY = 0.0, sumPxZ = 0.0;
        const int pairCount = std::min({int(p1.size()), int(p2.size()), int(out.pairedPoints.size())});
        for (int i = 0; i < pairCount; ++i) {
            if (!out.pairedPoints[i].valid)
                continue;
            sumDx += out.pairedPoints[i].deltaX;
            sumDy += out.pairedPoints[i].deltaY;
            sumDz += out.pairedPoints[i].deltaZ;
            const QPointF d1Px = p1[i].compensatedPosPx - p1[i].baselinePosPx;
            const QPointF d2Px = p2[i].compensatedPosPx - p2[i].baselinePosPx;
            sumPxX += d1Px.x();
            sumPxY += 0.5 * (d1Px.y() + d2Px.y());
            sumPxZ += sideSign * d2Px.x();
            ++validPairs;
        }
        if (validPairs > 0) {
            fusedOut.x = sumDx / validPairs;
            fusedOut.y = sumDy / validPairs;
            fusedOut.z = sumDz / validPairs;
            fusedPx.x = sumPxX / validPairs;
            fusedPx.y = sumPxY / validPairs;
            fusedPx.z = sumPxZ / validPairs;
        }
    } else {
        // 刚体中值融合策略（推荐）：
        // 正视相机所有有效测点取中值得到 (ΔX, ΔY_front)，
        // 侧视相机所有有效测点取中值得到 (ΔZ, ΔY_side)，
        // 即使两路自动识物的点位数不同或位置不重合，也能稳定求得同一物体的空间平移。
        std::vector<double> dx1, dy1, dx1Px, dy1Px;
        std::vector<double> dx2, dy2, dx2Px, dy2Px;
        dx1.reserve(size_t(p1.size()));
        dy1.reserve(size_t(p1.size()));
        dx1Px.reserve(size_t(p1.size()));
        dy1Px.reserve(size_t(p1.size()));
        for (const auto &pt : p1) {
            dx1.push_back(pt.deltaX);
            dy1.push_back(pt.deltaY);
            const QPointF dPx = pt.compensatedPosPx - pt.baselinePosPx;
            dx1Px.push_back(dPx.x());
            dy1Px.push_back(dPx.y());
        }
        dx2.reserve(size_t(p2.size()));
        dy2.reserve(size_t(p2.size()));
        dx2Px.reserve(size_t(p2.size()));
        dy2Px.reserve(size_t(p2.size()));
        for (const auto &pt : p2) {
            dx2.push_back(pt.deltaX);
            dy2.push_back(pt.deltaY);
            const QPointF dPx = pt.compensatedPosPx - pt.baselinePosPx;
            dx2Px.push_back(dPx.x());
            dy2Px.push_back(dPx.y());
        }

        const double medX1 = medianOf(dx1);
        const double medY1 = medianOf(dy1);
        const double medX2 = medianOf(dx2);
        const double medY2 = medianOf(dy2);

        const double medX1Px = medianOf(dx1Px);
        const double medY1Px = medianOf(dy1Px);
        const double medX2Px = medianOf(dx2Px);
        const double medY2Px = medianOf(dy2Px);

        fusedOut.x = medX1;
        fusedOut.y = 0.5 * (medY1 + medY2);
        fusedOut.z = sideSign * medX2;

        fusedPx.x = medX1Px;
        fusedPx.y = 0.5 * (medY1Px + medY2Px);
        fusedPx.z = sideSign * medX2Px;
    }

    // 静止死区钳位：两路静止时消除亚像素级微抖，避免 3D 波形/2D 轨迹产生毛刺
    const double fusedMagPx = std::sqrt(fusedPx.x * fusedPx.x + fusedPx.y * fusedPx.y + fusedPx.z * fusedPx.z);
    if (m_config.stationaryDeadzonePx > 0.0 && fusedMagPx < m_config.stationaryDeadzonePx) {
        fusedOut = Vec3{};
        fusedPx = Vec3{};
    }

    out.valid = true;
    out.unitIsMm = unitIsMm;
    out.deltaX = fusedOut.x;
    out.deltaY = fusedOut.y;
    out.deltaZ = fusedOut.z;
    out.magnitude3D = std::sqrt(fusedOut.x * fusedOut.x + fusedOut.y * fusedOut.y + fusedOut.z * fusedOut.z);
    out.planeMagnitudeXZ = std::hypot(fusedOut.x, fusedOut.z);
    out.alarmed = m_config.alarmEnabled && (out.magnitude3D >= m_config.alarmThreshold);

    // 帧对同步栅栏：当两路真实视频流都有 seq 编号时，仅在两路都更新了新帧后推进路程/分段积分，
    // 避免斜向运动时因两路帧交替到达导致 (ΔX,0) -> (0,ΔZ) 锯齿误切方向；
    // 当 seq==0（离线/单元测试场景）时直接推进。
    bool advanceIntegration = true;
    if (primaryRes.seq > 0 && secondaryRes.seq > 0) {
        if (!m_hasFusedSeq) {
            m_hasFusedSeq = true;
            m_lastFusedPrimarySeq = primaryRes.seq;
            m_lastFusedSecondarySeq = secondaryRes.seq;
        } else if (primaryRes.seq != m_lastFusedPrimarySeq &&
                   secondaryRes.seq != m_lastFusedSecondarySeq) {
            m_lastFusedPrimarySeq = primaryRes.seq;
            m_lastFusedSecondarySeq = secondaryRes.seq;
        } else {
            advanceIntegration = false;
        }
    }

    // 投影到当前选择的运动平面，用于方向角与分段运动历程：
    // - 水平平面模式：使用 (正视 ΔX, 侧视 ΔZ) 精准表征地面左右+前后移动
    // - 垂直立面模式：使用 (正视 ΔX, 均值 ΔY) 表征立面左右+上下移动
    const QPointF planePx = (m_config.planeMode == DirectionPlaneMode::HorizontalPlane)
        ? QPointF(fusedPx.x, fusedPx.z)
        : QPointF(fusedPx.x, fusedPx.y);
    const QPointF planeOut = (m_config.planeMode == DirectionPlaneMode::HorizontalPlane)
        ? QPointF(fusedOut.x, fusedOut.z)
        : QPointF(fusedOut.x, fusedOut.y);

    bool motionChanged = false;
    if (advanceIntegration) {
        m_peakDisp3D = std::max(m_peakDisp3D, out.magnitude3D);

        if (!m_hasPathAnchor) {
            m_hasPathAnchor = true;
            m_pathAnchorPx = fusedPx;
            m_pathAnchorOut = fusedOut;
        } else {
            const double stepPx3D = std::sqrt(
                std::pow(fusedPx.x - m_pathAnchorPx.x, 2) +
                std::pow(fusedPx.y - m_pathAnchorPx.y, 2) +
                std::pow(fusedPx.z - m_pathAnchorPx.z, 2));
            if (stepPx3D >= kPathDeadbandPx) {
                const double stepOut3D = std::sqrt(
                    std::pow(fusedOut.x - m_pathAnchorOut.x, 2) +
                    std::pow(fusedOut.y - m_pathAnchorOut.y, 2) +
                    std::pow(fusedOut.z - m_pathAnchorOut.z, 2));
                m_pathLength3D += stepOut3D;
                m_pathAnchorPx = fusedPx;
                m_pathAnchorOut = fusedOut;
            }
        }

        // 瞬时 3D 速率滑窗
        m_speedHistory.emplace_back(nowMs, fusedOut);
        while (m_speedHistory.size() > 2 && (nowMs - m_speedHistory.front().first) > kSpeedWindowMs)
            m_speedHistory.pop_front();
        if (m_speedHistory.size() >= 2) {
            const qint64 dtMs = nowMs - m_speedHistory.front().first;
            if (dtMs >= 20) {
                const Vec3 &old = m_speedHistory.front().second;
                const double dist = std::sqrt(
                    std::pow(fusedOut.x - old.x, 2) +
                    std::pow(fusedOut.y - old.y, 2) +
                    std::pow(fusedOut.z - old.z, 2));
                out.speed3D = dist * 1000.0 / double(dtMs);
            }
        }

        // 投影平面瞬时运动方向滑窗
        m_dirHistoryPx.emplace_back(nowMs, planePx);
        while (m_dirHistoryPx.size() > 2 && (nowMs - m_dirHistoryPx.front().first) > kDirWindowMs)
            m_dirHistoryPx.pop_front();
        if (m_dirHistoryPx.size() >= 2) {
            const QPointF deltaP = planePx - m_dirHistoryPx.front().second;
            const double step = std::hypot(deltaP.x(), deltaP.y());
            if (step >= kDirMinStepPx) {
                const double deg = TargetMotionRecorder::angleDegFromDelta(deltaP.x(), deltaP.y());
                constexpr double kRad = 3.14159265358979323846 / 180.0;
                const double c = std::cos(deg * kRad);
                const double s = std::sin(deg * kRad);
                if (!m_hasDirection) {
                    m_dirCos = c;
                    m_dirSin = s;
                } else {
                    m_dirCos = 0.55 * c + 0.45 * m_dirCos;
                    m_dirSin = 0.55 * s + 0.45 * m_dirSin;
                }
                double smoothDeg = std::atan2(m_dirSin, m_dirCos) * (180.0 / 3.14159265358979323846);
                if (smoothDeg < 0.0) smoothDeg += 360.0;
                m_lastAngleDeg = smoothDeg;
                m_hasDirection = true;
            }
        }

        motionChanged = m_motionRecorder.updateFusedSample(planePx, planeOut, true,
                                                           unitIsMm, nowMs, wallClockText);
    } else {
        out.speed3D = m_lastResult.speed3D;
    }

    out.maxMagnitude3D = m_peakDisp3D;
    out.pathLength3D = m_pathLength3D;
    out.hasMotionDirection = m_hasDirection;
    out.motionAngleDeg = m_lastAngleDeg;

    const QString unit = unitIsMm ? QStringLiteral("mm") : QStringLiteral("px");
    const int prec = unitIsMm ? 2 : 1;
    out.statusText = QStringLiteral("3D(C%1+C%2): X=%3 Y=%4 Z=%5 |Δ|=%6%7 · 同步 %8ms%9")
                         .arg(pIdx1)
                         .arg(sIdx1)
                         .arg(out.deltaX, 0, 'f', prec)
                         .arg(out.deltaY, 0, 'f', prec)
                         .arg(out.deltaZ, 0, 'f', prec)
                         .arg(out.magnitude3D, 0, 'f', prec)
                         .arg(unit)
                         .arg(out.skewMs, 3, 10, QChar(' '))
                         .arg(unitIsMm ? QString() : QStringLiteral(" (未标定)"));

    m_lastResult = out;
    return motionChanged;
}
