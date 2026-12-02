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
    m_primaryHistory.clear();
    m_secondaryHistory.clear();
    m_speedHistory.clear();
    m_dirHistoryPx.clear();
    m_hasDirection = false;
    m_lastAngleDeg = 0.0;

    m_lastResult.valid = false;
    m_lastResult.framePairUpdated = false;
    m_lastResult.timeAligned = false;
    m_lastResult.alignedTimestampMs = -1;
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

void DualCameraMode::pushAxisHistory(std::deque<AxisSample> &hist, const AxisSample &sample)
{
    if (sample.tsMs < 0)
        return;
    if (!hist.empty()) {
        if (sample.seq > 0 && hist.back().seq == sample.seq) {
            hist.back() = sample;
            return;
        }
        if (sample.tsMs < hist.back().tsMs) {
            hist.clear();
        } else if (sample.tsMs == hist.back().tsMs) {
            hist.back() = sample;
            return;
        }
    }
    hist.push_back(sample);
    while (hist.size() > 16 || (hist.size() > 2 && (sample.tsMs - hist.front().tsMs) > 2000))
        hist.pop_front();
}

bool DualCameraMode::interpolateAxisAt(const std::deque<AxisSample> &hist, qint64 targetTsMs,
                                       qint64 maxGapMs, AxisSample *outSample)
{
    if (hist.size() < 2 || !outSample)
        return false;
    for (size_t i = hist.size() - 1; i > 0; --i) {
        const AxisSample &b = hist[i];
        const AxisSample &a = hist[i - 1];
        if (targetTsMs >= a.tsMs && targetTsMs <= b.tsMs) {
            const qint64 span = b.tsMs - a.tsMs;
            if (span > maxGapMs)
                return false;
            if (span <= 0) {
                *outSample = b;
                return true;
            }
            const double alpha = std::clamp(double(targetTsMs - a.tsMs) / double(span), 0.0, 1.0);
            AxisSample interp;
            interp.tsMs = targetTsMs;
            interp.seq = b.seq;
            interp.mainOut = a.mainOut + alpha * (b.mainOut - a.mainOut);
            interp.vertOut = a.vertOut + alpha * (b.vertOut - a.vertOut);
            interp.mainPx = a.mainPx + alpha * (b.mainPx - a.mainPx);
            interp.vertPx = a.vertPx + alpha * (b.vertPx - a.vertPx);
            *outSample = interp;
            return true;
        }
    }
    return false;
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

    if (p1.isEmpty())
        m_primaryHistory.clear();
    if (p2.isEmpty())
        m_secondaryHistory.clear();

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

    AxisSample rawPrimary;
    rawPrimary.tsMs = primaryTsMs;
    rawPrimary.seq = primaryRes.seq;
    AxisSample rawSecondary;
    rawSecondary.tsMs = secondaryTsMs;
    rawSecondary.seq = secondaryRes.seq;

    if (m_config.strategy == DualFusionStrategy::IndexedPair && !out.pairedPoints.isEmpty()) {
        // 逐点序号配对策略：取全部有效配对点的均值作为整体刚体代表
        int validPairs = 0;
        double sumOutX1 = 0.0, sumOutY1 = 0.0, sumOutZ2 = 0.0, sumOutY2 = 0.0;
        double sumPxX1 = 0.0, sumPxY1 = 0.0, sumPxZ2 = 0.0, sumPxY2 = 0.0;
        const int pairCount = std::min({int(p1.size()), int(p2.size()), int(out.pairedPoints.size())});
        for (int i = 0; i < pairCount; ++i) {
            if (!out.pairedPoints[i].valid)
                continue;
            sumOutX1 += p1[i].deltaX;
            sumOutY1 += p1[i].deltaY;
            sumOutZ2 += sideSign * p2[i].deltaX;
            sumOutY2 += p2[i].deltaY;
            const QPointF d1Px = p1[i].compensatedPosPx - p1[i].baselinePosPx;
            const QPointF d2Px = p2[i].compensatedPosPx - p2[i].baselinePosPx;
            sumPxX1 += d1Px.x();
            sumPxY1 += d1Px.y();
            sumPxZ2 += sideSign * d2Px.x();
            sumPxY2 += d2Px.y();
            ++validPairs;
        }
        if (validPairs > 0) {
            rawPrimary.mainOut = sumOutX1 / validPairs;
            rawPrimary.vertOut = sumOutY1 / validPairs;
            rawPrimary.mainPx = sumPxX1 / validPairs;
            rawPrimary.vertPx = sumPxY1 / validPairs;

            rawSecondary.mainOut = sumOutZ2 / validPairs;
            rawSecondary.vertOut = sumOutY2 / validPairs;
            rawSecondary.mainPx = sumPxZ2 / validPairs;
            rawSecondary.vertPx = sumPxY2 / validPairs;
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

        rawPrimary.mainOut = medianOf(dx1);
        rawPrimary.vertOut = medianOf(dy1);
        rawPrimary.mainPx = medianOf(dx1Px);
        rawPrimary.vertPx = medianOf(dy1Px);

        rawSecondary.mainOut = sideSign * medianOf(dx2);
        rawSecondary.vertOut = medianOf(dy2);
        rawSecondary.mainPx = sideSign * medianOf(dx2Px);
        rawSecondary.vertPx = medianOf(dy2Px);
    }

    pushAxisHistory(m_primaryHistory, rawPrimary);
    pushAxisHistory(m_secondaryHistory, rawSecondary);

    // 帧对同步栅栏：当两路真实视频流都有 seq 编号时，仅在两路都更新了新帧后推进路程、分段与 2D 轨迹，
    // 彻底避免斜向/圆周运动时因两路帧交替到达导致 (ΔX,0) -> (0,ΔZ) 横竖直角阶梯锯齿；
    // 当 seq==0（离线/单元测试场景）时直接推进。
    bool advanceIntegration = true;
    bool halfPairUpdate = false;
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
            halfPairUpdate = (primaryRes.seq != m_lastFusedPrimarySeq) ||
                             (secondaryRes.seq != m_lastFusedSecondarySeq);
        }
    }

    auto combineAligned = [&](const AxisSample &ps, const AxisSample &ss, Vec3 *outVec, Vec3 *pxVec) {
        outVec->x = ps.mainOut;
        outVec->y = 0.5 * (ps.vertOut + ss.vertOut);
        outVec->z = ss.mainOut;

        pxVec->x = ps.mainPx;
        pxVec->y = 0.5 * (ps.vertPx + ss.vertPx);
        pxVec->z = ss.mainPx;

        // 静止死区钳位：两路静止时消除亚像素级微抖，避免 3D 波形/2D 轨迹产生毛刺
        const double fusedMagPx = std::sqrt(pxVec->x * pxVec->x + pxVec->y * pxVec->y + pxVec->z * pxVec->z);
        if (m_config.stationaryDeadzonePx > 0.0 && fusedMagPx < m_config.stationaryDeadzonePx) {
            *outVec = Vec3{};
            *pxVec = Vec3{};
        }
    };

    Vec3 fusedOut;
    Vec3 fusedPx;
    qint64 alignedTs = nowMs;
    bool timeAligned = false;

    if (advanceIntegration) {
        AxisSample alignedP = rawPrimary;
        AxisSample alignedS = rawSecondary;
        if (primaryTsMs >= 0 && secondaryTsMs >= 0) {
            const qint64 maxGapMs = std::max<qint64>(m_config.maxSyncSkewMs * 2, 600);
            if (primaryTsMs > secondaryTsMs) {
                if (interpolateAxisAt(m_primaryHistory, secondaryTsMs, maxGapMs, &alignedP)) {
                    alignedTs = secondaryTsMs;
                    timeAligned = true;
                } else {
                    alignedTs = secondaryTsMs;
                }
            } else if (secondaryTsMs > primaryTsMs) {
                if (interpolateAxisAt(m_secondaryHistory, primaryTsMs, maxGapMs, &alignedS)) {
                    alignedTs = primaryTsMs;
                    timeAligned = true;
                } else {
                    alignedTs = primaryTsMs;
                }
            } else {
                alignedTs = primaryTsMs;
                timeAligned = true;
            }
        }
        combineAligned(alignedP, alignedS, &fusedOut, &fusedPx);
    } else if (halfPairUpdate && m_lastResult.valid && m_lastResult.unitIsMm == unitIsMm) {
        // 单路半帧到达：保持上一组已对齐的 3D 坐标，不产生撕裂半帧，待对侧新帧到齐后统一推进
        fusedOut.x = m_lastResult.deltaX;
        fusedOut.y = m_lastResult.deltaY;
        fusedOut.z = m_lastResult.deltaZ;
        alignedTs = m_lastResult.alignedTimestampMs;
        timeAligned = m_lastResult.timeAligned;
    } else {
        combineAligned(rawPrimary, rawSecondary, &fusedOut, &fusedPx);
        alignedTs = (primaryTsMs >= 0 && secondaryTsMs >= 0) ? std::min(primaryTsMs, secondaryTsMs) : nowMs;
    }

    out.valid = true;
    out.framePairUpdated = advanceIntegration;
    out.timeAligned = timeAligned;
    out.alignedTimestampMs = alignedTs;
    out.unitIsMm = unitIsMm;
    out.deltaX = fusedOut.x;
    out.deltaY = fusedOut.y;
    out.deltaZ = fusedOut.z;
    out.magnitude3D = std::sqrt(fusedOut.x * fusedOut.x + fusedOut.y * fusedOut.y + fusedOut.z * fusedOut.z);
    out.planeMagnitudeXZ = std::hypot(fusedOut.x, fusedOut.z);
    out.alarmed = m_config.alarmEnabled && (out.magnitude3D >= m_config.alarmThreshold);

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
        const qint64 sampleTs = (alignedTs >= 0) ? alignedTs : nowMs;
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
        m_speedHistory.emplace_back(sampleTs, fusedOut);
        while (m_speedHistory.size() > 2 && (sampleTs - m_speedHistory.front().first) > kSpeedWindowMs)
            m_speedHistory.pop_front();
        if (m_speedHistory.size() >= 2) {
            const qint64 dtMs = sampleTs - m_speedHistory.front().first;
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
        m_dirHistoryPx.emplace_back(sampleTs, planePx);
        while (m_dirHistoryPx.size() > 2 && (sampleTs - m_dirHistoryPx.front().first) > kDirWindowMs)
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
                                                           unitIsMm, sampleTs, wallClockText);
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
