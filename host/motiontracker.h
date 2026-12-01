#pragma once

#include <QDateTime>
#include <QHash>
#include <QPointF>
#include <QString>
#include <QVector>

#include <algorithm>
#include <cmath>
#include <vector>

#include "multipointtracker.h"

struct MotionSegment {
    int channelIndex = 0;       // 0-based channel index
    QString timeText;           // 开始时间 HH:mm:ss
    qint64 startMs = 0;
    qint64 lastMoveMs = 0;
    QPointF deltaPx;            // 本段净像素位移
    QPointF deltaOut;           // 本段净输出位移（mm 或 px）
    double distancePx = 0.0;    // 本段像素路程
    double distanceOut = 0.0;   // 本段路程（mm 或 px）
    double cumulativeOut = 0.0; // 本段结束时的累计路程（mm 或 px）
    double angleDeg = 0.0;      // [0, 360)：0°右、90°上、180°左、270°下
    int sector = 0;             // 0..7 八方位
    bool unitIsMm = false;
    bool active = false;        // true = 正在进行中，false = 已完成
};

// 单通道目标分段运动记录器：对同通道有效测点做中值刚体步进积分，
// 自动按方向拐点/停顿切分为清晰的分段运动（如“向左 20.0 cm ➜ 向右 10.0 cm”）
class TargetMotionRecorder
{
public:
    explicit TargetMotionRecorder(int channelIndex = 0)
        : m_channelIndex(channelIndex)
    {
    }

    void setChannelIndex(int idx) { m_channelIndex = idx; }

    void reset()
    {
        m_prevPosPx.clear();
        m_prevDeltaOut.clear();
        m_prevSeenMs.clear();
        m_hasFusedPrev = false;
        m_prevFusedPx = QPointF(0.0, 0.0);
        m_prevFusedOut = QPointF(0.0, 0.0);
        m_prevFusedTsMs = -1;
        m_cumNetOut = QPointF(0.0, 0.0);
        m_finalizedPathOut = 0.0;
        m_pendingPx = QPointF(0.0, 0.0);
        m_pendingOut = QPointF(0.0, 0.0);
        m_turnBufPx = QPointF(0.0, 0.0);
        m_turnBufOut = QPointF(0.0, 0.0);
        m_turnBufDistPx = 0.0;
        m_turnBufDistOut = 0.0;
        m_hasActiveLeg = false;
        m_activeLeg = MotionSegment();
        m_completedLegs.clear();
    }

    // 直接输入外部融合后的单目标采样（供双摄像头模式驱动统一世界坐标下的分段路程与方向）
    bool updateFusedSample(const QPointF &posPx, const QPointF &deltaOut, bool valid,
                           bool unitIsMm, qint64 timestampMs,
                           const QString &wallClockText = QString())
    {
        bool changed = false;

        if (m_hasInitializedUnit && m_unitIsMm != unitIsMm) {
            reset();
            changed = true;
        }
        m_unitIsMm = unitIsMm;
        m_hasInitializedUnit = true;

        if (!valid) {
            if (m_hasFusedPrev && (timestampMs - m_prevFusedTsMs) > 5000)
                m_hasFusedPrev = false;
            return feedDeltaStep(QPointF(), QPointF(), false, timestampMs, wallClockText) || changed;
        }

        bool hasStep = false;
        QPointF stepPx(0.0, 0.0);
        QPointF stepOut(0.0, 0.0);
        if (m_hasFusedPrev && (timestampMs - m_prevFusedTsMs) <= 5000) {
            stepPx = posPx - m_prevFusedPx;
            stepOut = deltaOut - m_prevFusedOut;
            hasStep = true;
        }
        m_prevFusedPx = posPx;
        m_prevFusedOut = deltaOut;
        m_prevFusedTsMs = timestampMs;
        m_hasFusedPrev = true;

        return feedDeltaStep(stepPx, stepOut, hasStep, timestampMs, wallClockText) || changed;
    }

    // 输入当前帧测点状态，返回是否有记录变化（用于刷新 UI）
    bool update(const QVector<PointMeasurement> &points, bool unitIsMm, qint64 timestampMs,
                const QString &wallClockText = QString())
    {
        bool changed = false;

        if (m_hasInitializedUnit && m_unitIsMm != unitIsMm) {
            reset();
            changed = true;
        }
        m_unitIsMm = unitIsMm;
        m_hasInitializedUnit = true;

        std::vector<double> dxPxList, dyPxList, dxOutList, dyOutList;
        QHash<int, bool> presentIds;

        for (const auto &pt : points) {
            if (pt.isReference)
                continue;
            presentIds.insert(pt.id, true);
            if (!pt.valid)
                continue;

            const QPointF pPx = pt.compensatedPosPx;
            const QPointF pOut(pt.deltaX, pt.deltaY);

            auto itPx = m_prevPosPx.constFind(pt.id);
            auto itOut = m_prevDeltaOut.constFind(pt.id);
            auto itTs = m_prevSeenMs.constFind(pt.id);
            if (itPx != m_prevPosPx.constEnd() && itOut != m_prevDeltaOut.constEnd() &&
                itTs != m_prevSeenMs.constEnd() && (timestampMs - *itTs) <= 5000) {
                dxPxList.push_back(pPx.x() - itPx->x());
                dyPxList.push_back(pPx.y() - itPx->y());
                dxOutList.push_back(pOut.x() - itOut->x());
                dyOutList.push_back(pOut.y() - itOut->y());
            }
            m_prevPosPx.insert(pt.id, pPx);
            m_prevDeltaOut.insert(pt.id, pOut);
            m_prevSeenMs.insert(pt.id, timestampMs);
        }

        // 仅清理已删除点或丢跟超过 5 秒的过期历史，短暂手遮挡后 YOLO 重锁可无缝续接路程
        for (auto it = m_prevSeenMs.begin(); it != m_prevSeenMs.end();) {
            if (!presentIds.contains(it.key()) || (timestampMs - it.value()) > 5000) {
                const int id = it.key();
                it = m_prevSeenMs.erase(it);
                m_prevPosPx.remove(id);
                m_prevDeltaOut.remove(id);
            } else {
                ++it;
            }
        }

        if (dxPxList.empty())
            return feedDeltaStep(QPointF(), QPointF(), false, timestampMs, wallClockText) || changed;

        const QPointF medPx(medianOf(dxPxList), medianOf(dyPxList));
        const QPointF medOut(medianOf(dxOutList), medianOf(dyOutList));
        return feedDeltaStep(medPx, medOut, true, timestampMs, wallClockText) || changed;
    }

    // 主动结束当前进行中的分段（例如测试结束或手动封段）
    void flushActive()
    {
        if (m_hasActiveLeg)
            finalizeActiveLeg();
    }

    bool unitIsMm() const { return m_unitIsMm; }
    double totalDistanceOut() const
    {
        return m_finalizedPathOut
            + (m_hasActiveLeg ? m_activeLeg.distanceOut : 0.0)
            + m_turnBufDistOut;
    }
    QPointF netDeltaOut() const { return m_cumNetOut; }
    double netDisplacementOut() const { return std::hypot(m_cumNetOut.x(), m_cumNetOut.y()); }

    bool hasActiveMotion() const { return m_hasActiveLeg && m_activeLeg.distancePx >= kMinDisplayLegPx; }
    const MotionSegment &activeSegment() const { return m_activeLeg; }
    const QVector<MotionSegment> &completedSegments() const { return m_completedLegs; }

    // 返回全部可展示分段（已完成 + 达到显示阈值的进行中段）
    QVector<MotionSegment> allDisplaySegments() const
    {
        QVector<MotionSegment> out = m_completedLegs;
        if (hasActiveMotion()) {
            MotionSegment live = m_activeLeg;
            live.cumulativeOut = m_finalizedPathOut + live.distanceOut;
            live.active = true;
            out.append(live);
        }
        return out;
    }

    static QString directionVerb(int sector, DirectionPlaneMode planeMode = DirectionPlaneMode::HorizontalPlane)
    {
        static const QString kHorizontalVerbs[8] = {
            QStringLiteral("→ 向右"),
            QStringLiteral("↗ 向右后"),
            QStringLiteral("↑ 向后"),
            QStringLiteral("↖ 向左后"),
            QStringLiteral("← 向左"),
            QStringLiteral("↙ 向左前"),
            QStringLiteral("↓ 向前"),
            QStringLiteral("↘ 向右前")
        };
        static const QString kVerticalVerbs[8] = {
            QStringLiteral("→ 向右"),
            QStringLiteral("↗ 向右上"),
            QStringLiteral("↑ 向上"),
            QStringLiteral("↖ 向左上"),
            QStringLiteral("← 向左"),
            QStringLiteral("↙ 向左下"),
            QStringLiteral("↓ 向下"),
            QStringLiteral("↘ 向右下")
        };
        const int idx = ((sector % 8) + 8) % 8;
        return (planeMode == DirectionPlaneMode::HorizontalPlane) ? kHorizontalVerbs[idx] : kVerticalVerbs[idx];
    }

    static QString formatDistance(double val, bool unitIsMm)
    {
        if (unitIsMm) {
            if (val >= 10.0)
                return QStringLiteral("%1 cm").arg(val / 10.0, 0, 'f', 1);
            return QStringLiteral("%1 mm").arg(val, 0, 'f', 1);
        }
        return QStringLiteral("%1 px").arg(val, 0, 'f', 1);
    }

    static double angleDegFromDelta(double dx, double dy)
    {
        constexpr double kPi = 3.14159265358979323846;
        double deg = std::atan2(-dy, dx) * 180.0 / kPi;
        if (deg < 0.0) deg += 360.0;
        return deg;
    }

    static int sectorForAngle(double deg)
    {
        double a = std::fmod(deg, 360.0);
        if (a < 0.0) a += 360.0;
        return int(std::floor((a + 22.5) / 45.0)) % 8;
    }

private:
    static constexpr double kStepDeadbandPx = 1.6;
    static constexpr double kMinDisplayLegPx = 3.5;
    static constexpr double kMinKeepLegPx = 5.5;
    static constexpr double kTurnConfirmPx = 7.0;
    static constexpr double kTurnThresholdDeg = 45.0;
    static constexpr qint64 kPauseFinalizeMs = 800;
    static constexpr int kMaxStoredSegments = 120;

    static double medianOf(std::vector<double> &v)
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

    static double angularDiffDeg(double a, double b)
    {
        double d = std::fmod(std::abs(a - b), 360.0);
        return (d > 180.0) ? (360.0 - d) : d;
    }

    void clearTurnBuffer()
    {
        m_turnBufPx = QPointF(0.0, 0.0);
        m_turnBufOut = QPointF(0.0, 0.0);
        m_turnBufDistPx = 0.0;
        m_turnBufDistOut = 0.0;
    }

    void startLeg(const QPointF &dPx, const QPointF &dOut, double distPx, double distOut,
                  double angleDeg, int sector, qint64 tsMs, const QString &timeStr)
    {
        m_activeLeg = MotionSegment{};
        m_activeLeg.channelIndex = m_channelIndex;
        m_activeLeg.timeText = timeStr;
        m_activeLeg.startMs = tsMs;
        m_activeLeg.lastMoveMs = tsMs;
        m_activeLeg.deltaPx = dPx;
        m_activeLeg.deltaOut = dOut;
        m_activeLeg.distancePx = distPx;
        m_activeLeg.distanceOut = distOut;
        m_activeLeg.cumulativeOut = m_finalizedPathOut + distOut;
        m_activeLeg.angleDeg = angleDeg;
        m_activeLeg.sector = sector;
        m_activeLeg.unitIsMm = m_unitIsMm;
        m_activeLeg.active = true;
        m_hasActiveLeg = true;
    }

    void appendToActiveLeg(const QPointF &dPx, const QPointF &dOut, double distPx, double distOut, qint64 tsMs)
    {
        m_activeLeg.deltaPx += dPx;
        m_activeLeg.deltaOut += dOut;
        m_activeLeg.distancePx += distPx;
        m_activeLeg.distanceOut += distOut;
        m_activeLeg.cumulativeOut = m_finalizedPathOut + m_activeLeg.distanceOut;
        m_activeLeg.lastMoveMs = tsMs;
        if (std::hypot(m_activeLeg.deltaPx.x(), m_activeLeg.deltaPx.y()) >= 1.0) {
            const QPointF legDir = m_unitIsMm ? m_activeLeg.deltaOut : m_activeLeg.deltaPx;
            m_activeLeg.angleDeg = angleDegFromDelta(legDir.x(), legDir.y());
            m_activeLeg.sector = sectorForAngle(m_activeLeg.angleDeg);
        }
    }

    void finalizeActiveLeg()
    {
        if (!m_hasActiveLeg)
            return;
        if (m_activeLeg.distancePx >= kMinKeepLegPx) {
            m_finalizedPathOut += m_activeLeg.distanceOut;
            m_activeLeg.cumulativeOut = m_finalizedPathOut;
            m_activeLeg.active = false;
            m_completedLegs.append(m_activeLeg);
            if (m_completedLegs.size() > kMaxStoredSegments)
                m_completedLegs.removeFirst();
        }
        m_hasActiveLeg = false;
        m_activeLeg = MotionSegment();
        clearTurnBuffer();
    }

    bool feedDeltaStep(const QPointF &medPx, const QPointF &medOut, bool hasStep,
                       qint64 timestampMs, const QString &wallClockText)
    {
        bool changed = false;
        auto tryFinalizeByPause = [&]() {
            if (m_hasActiveLeg && timestampMs - m_activeLeg.lastMoveMs >= kPauseFinalizeMs) {
                finalizeActiveLeg();
                changed = true;
            }
        };

        if (!hasStep) {
            tryFinalizeByPause();
            return changed;
        }

        m_pendingPx += medPx;
        m_pendingOut += medOut;

        const double stepMagPx = std::hypot(m_pendingPx.x(), m_pendingPx.y());
        if (stepMagPx < kStepDeadbandPx) {
            tryFinalizeByPause();
            return changed;
        }

        const QPointF stepPx = m_pendingPx;
        const QPointF stepOut = m_pendingOut;
        m_pendingPx = QPointF(0.0, 0.0);
        m_pendingOut = QPointF(0.0, 0.0);

        const double stepDistOut = std::hypot(stepOut.x(), stepOut.y());
        const QPointF dirVec = m_unitIsMm ? stepOut : stepPx;
        const double stepAngle = angleDegFromDelta(dirVec.x(), dirVec.y());
        const int stepSector = sectorForAngle(stepAngle);
        const QString nowStr = wallClockText.isEmpty()
            ? QDateTime::currentDateTime().toString(QStringLiteral("HH:mm:ss"))
            : wallClockText;

        m_cumNetOut += stepOut;

        if (!m_hasActiveLeg) {
            startLeg(stepPx, stepOut, stepMagPx, stepDistOut, stepAngle, stepSector, timestampMs, nowStr);
            return true;
        }

        // 先检查是否长时间停顿后再重新起动
        if (timestampMs - m_activeLeg.lastMoveMs >= kPauseFinalizeMs) {
            finalizeActiveLeg();
            startLeg(stepPx, stepOut, stepMagPx, stepDistOut, stepAngle, stepSector, timestampMs, nowStr);
            return true;
        }

        const double diffDeg = angularDiffDeg(stepAngle, m_activeLeg.angleDeg);
        if (diffDeg <= kTurnThresholdDeg) {
            // 与当前段方向一致：若有微小未确认转向缓存也一并归入当前段
            if (m_turnBufDistPx > 0.0) {
                appendToActiveLeg(m_turnBufPx, m_turnBufOut, m_turnBufDistPx, m_turnBufDistOut, timestampMs);
                clearTurnBuffer();
            }
            appendToActiveLeg(stepPx, stepOut, stepMagPx, stepDistOut, timestampMs);
            return true;
        }

        // 方向出现偏转：先在转向缓冲累积，确认真实拐弯/折返（>= 7 px）再切新段，防止单帧噪点误切
        m_turnBufPx += stepPx;
        m_turnBufOut += stepOut;
        m_turnBufDistPx += stepMagPx;
        m_turnBufDistOut += stepDistOut;

        const double turnNetPx = std::hypot(m_turnBufPx.x(), m_turnBufPx.y());
        if (turnNetPx >= kTurnConfirmPx) {
            const QPointF savedTurnPx = m_turnBufPx;
            const QPointF savedTurnOut = m_turnBufOut;
            const double savedTurnDistPx = m_turnBufDistPx;
            const double savedTurnDistOut = m_turnBufDistOut;
            const QPointF turnDir = m_unitIsMm ? savedTurnOut : savedTurnPx;
            const double turnAngle = angleDegFromDelta(turnDir.x(), turnDir.y());
            const double turnDiff = angularDiffDeg(turnAngle, m_activeLeg.angleDeg);
            if (turnDiff > kTurnThresholdDeg) {
                finalizeActiveLeg();
                startLeg(savedTurnPx, savedTurnOut, savedTurnDistPx, savedTurnDistOut,
                         turnAngle, sectorForAngle(turnAngle), timestampMs, nowStr);
            } else {
                appendToActiveLeg(savedTurnPx, savedTurnOut, savedTurnDistPx, savedTurnDistOut, timestampMs);
            }
            clearTurnBuffer();
            changed = true;
        }

        return changed;
    }

    int m_channelIndex = 0;
    bool m_hasInitializedUnit = false;
    bool m_unitIsMm = false;
    QHash<int, QPointF> m_prevPosPx;
    QHash<int, QPointF> m_prevDeltaOut;
    QHash<int, qint64> m_prevSeenMs;

    bool m_hasFusedPrev = false;
    QPointF m_prevFusedPx;
    QPointF m_prevFusedOut;
    qint64 m_prevFusedTsMs = -1;

    QPointF m_cumNetOut;
    double m_finalizedPathOut = 0.0;
    QPointF m_pendingPx;
    QPointF m_pendingOut;
    QPointF m_turnBufPx;
    QPointF m_turnBufOut;
    double m_turnBufDistPx = 0.0;
    double m_turnBufDistOut = 0.0;

    bool m_hasActiveLeg = false;
    MotionSegment m_activeLeg;
    QVector<MotionSegment> m_completedLegs;
};
