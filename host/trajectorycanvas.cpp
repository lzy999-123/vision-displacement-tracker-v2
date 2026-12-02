#include "trajectorycanvas.h"

#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>

namespace {
constexpr int kMaxTrailPoints = 5000;
constexpr qint64 kGapBreakMs = 1200;
} // namespace

TrajectoryCanvasWidget::TrajectoryCanvasWidget(QWidget *parent)
    : QWidget(parent)
{
    setMinimumHeight(135);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setMouseTracking(true);
}

void TrajectoryCanvasWidget::setContextInfo(const QString &subtitle, bool unitIsMm,
                                            DirectionPlaneMode planeMode, bool isDualCameraMode)
{
    const bool unitChanged = (m_hasLatest && m_unitIsMm != unitIsMm);
    const bool modeOrPlaneChanged = (m_isDualMode != isDualCameraMode || m_planeMode != planeMode);
    m_subtitle = subtitle;
    m_unitIsMm = unitIsMm;
    m_planeMode = planeMode;
    m_isDualMode = isDualCameraMode;
    if (unitChanged || modeOrPlaneChanged)
        clearTrajectory();
    else
        update();
}

void TrajectoryCanvasWidget::appendPosition(qint64 timestampMs, double x, double y, bool unitIsMm,
                                            bool alarmed, bool hasZAlt, double zAlt)
{
    if (m_hasLatest && m_unitIsMm != unitIsMm)
        clearTrajectory();
    m_unitIsMm = unitIsMm;
    m_alarmed = alarmed;

    TrailPoint pt{timestampMs, x, y, zAlt, hasZAlt, false};
    const bool firstPoint = !m_hasLatest;
    const double minAppendStep = unitIsMm ? 0.35 : 0.45;
    const double gapJumpThresh = 20.0;

    if (firstPoint) {
        // 确保起点原点 (0,0) 在轨迹起点处可见
        if (std::hypot(x, y) > minAppendStep)
            m_points.append(TrailPoint{timestampMs, 0.0, 0.0, 0.0, hasZAlt, false});
        m_points.append(pt);
        m_latest = pt;
        m_hasLatest = true;
        m_pendingGap = false;
        update();
        return;
    }

    const qint64 dtFromLatest = (timestampMs >= 0 && m_latest.tsMs >= 0)
        ? (timestampMs - m_latest.tsMs)
        : 0;
    const double stepFromLast = std::hypot(x - m_points.last().x, y - m_points.last().y);
    const double stepFromLatest = std::hypot(x - m_latest.x, y - m_latest.y);
    const bool isTrackingGap = (dtFromLatest > kGapBreakMs) ||
        (m_pendingGap && (dtFromLatest > 400 || stepFromLast >= gapJumpThresh));
    m_pendingGap = false;

    pt.breakBefore = isTrackingGap;
    m_latest = pt;

    if (isTrackingGap) {
        // 丢跟/遮挡重锁后另起新段：避免在画布上拉出误导性实线，也不把未观测跳变计入累计路程
        if (stepFromLast >= minAppendStep)
            m_points.append(pt);
        else
            m_points.last().tsMs = timestampMs;
        update();
        return;
    }

    if (stepFromLast >= minAppendStep) {
        m_totalPath += stepFromLast;
        m_points.append(pt);
        if (m_points.size() > kMaxTrailPoints) {
            // 保留前半段按 2:1 抽稀，避免长时轨迹丢失早期路径轮廓，同时保留断档标记
            QVector<TrailPoint> compacted;
            compacted.reserve(kMaxTrailPoints);
            const int half = m_points.size() / 2;
            for (int i = 0; i < half; i += 2) {
                TrailPoint kept = m_points[i];
                if (i > 0 && m_points[i - 1].breakBefore)
                    kept.breakBefore = true;
                compacted.append(kept);
            }
            for (int i = half; i < m_points.size(); ++i)
                compacted.append(m_points[i]);
            m_points = std::move(compacted);
        }
        update();
    } else if (stepFromLatest >= 0.05 || alarmed) {
        update();
    }
}

void TrajectoryCanvasWidget::markGap()
{
    if (m_hasLatest)
        m_pendingGap = true;
}

void TrajectoryCanvasWidget::clearTrajectory()
{
    m_points.clear();
    m_hasLatest = false;
    m_pendingGap = false;
    m_latest = TrailPoint{};
    m_alarmed = false;
    m_totalPath = 0.0;
    update();
}

void TrajectoryCanvasWidget::setAutoFit(bool enable)
{
    if (m_autoFit == enable)
        return;
    m_autoFit = enable;
    emit autoFitChanged(m_autoFit);
    update();
}

void TrajectoryCanvasWidget::resetView()
{
    m_manualCenter = QPointF(0.0, 0.0);
    m_manualScale = m_unitIsMm ? 2.5 : 2.0;
    if (!m_autoFit) {
        m_autoFit = true;
        emit autoFitChanged(true);
    }
    update();
}

void TrajectoryCanvasWidget::setShowGrid(bool show)
{
    if (m_showGrid == show) return;
    m_showGrid = show;
    update();
}

void TrajectoryCanvasWidget::setShowNetVector(bool show)
{
    if (m_showNetVector == show) return;
    m_showNetVector = show;
    update();
}

void TrajectoryCanvasWidget::setSmoothCurve(bool enable)
{
    if (m_smoothCurve == enable) return;
    m_smoothCurve = enable;
    update();
}

double TrajectoryCanvasWidget::niceGridStep(double rawStep)
{
    if (rawStep <= 1e-6)
        return 1.0;
    const double exp10 = std::pow(10.0, std::floor(std::log10(rawStep)));
    const double frac = rawStep / exp10;
    double nice = 1.0;
    if (frac <= 1.2) nice = 1.0;
    else if (frac <= 2.5) nice = 2.0;
    else if (frac <= 5.5) nice = 5.0;
    else nice = 10.0;
    return nice * exp10;
}

QString TrajectoryCanvasWidget::formatCoord(double val) const
{
    if (m_unitIsMm)
        return QStringLiteral("%1%2").arg(val >= 0.0 ? QStringLiteral("+") : QString()).arg(val, 0, 'f', 1);
    return QStringLiteral("%1%2").arg(val >= 0.0 ? QStringLiteral("+") : QString()).arg(val, 0, 'f', 1);
}

QString TrajectoryCanvasWidget::formatDistance(double val) const
{
    if (m_unitIsMm) {
        if (val >= 10.0)
            return QStringLiteral("%1 cm").arg(val / 10.0, 0, 'f', 1);
        return QStringLiteral("%1 mm").arg(val, 0, 'f', 1);
    }
    return QStringLiteral("%1 px").arg(val, 0, 'f', 1);
}

void TrajectoryCanvasWidget::computeViewTransform(const QRectF &canvasRect, double *scaleOut,
                                                  QPointF *worldCenterOut) const
{
    if (!m_autoFit) {
        *scaleOut = std::clamp(m_manualScale, 0.05, 80.0);
        *worldCenterOut = m_manualCenter;
        return;
    }

    double minX = 0.0, maxX = 0.0, minY = 0.0, maxY = 0.0;
    for (const auto &pt : m_points) {
        minX = std::min(minX, pt.x);
        maxX = std::max(maxX, pt.x);
        minY = std::min(minY, pt.y);
        maxY = std::max(maxY, pt.y);
    }
    if (m_hasLatest) {
        minX = std::min(minX, m_latest.x);
        maxX = std::max(maxX, m_latest.x);
        minY = std::min(minY, m_latest.y);
        maxY = std::max(maxY, m_latest.y);
    }

    const double minHalfSpan = m_unitIsMm ? 25.0 : 35.0;
    const double cx = 0.5 * (minX + maxX);
    const double cy = 0.5 * (minY + maxY);
    const double spanX = std::max(2.0 * minHalfSpan, (maxX - minX) * 1.38);
    const double spanY = std::max(2.0 * minHalfSpan, (maxY - minY) * 1.38);

    const double sx = canvasRect.width() / std::max(1.0, spanX);
    const double sy = canvasRect.height() / std::max(1.0, spanY);
    *scaleOut = std::clamp(std::min(sx, sy), 0.08, 40.0);
    *worldCenterOut = QPointF(cx, cy);
}

void TrajectoryCanvasWidget::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.fillRect(rect(), QColor(QStringLiteral("#0f172a")));

    const QRectF canvasRect = rect().adjusted(44, 28, -16, -24);
    if (canvasRect.width() < 40 || canvasRect.height() < 40)
        return;

    double scale = 1.0;
    QPointF worldCenter(0.0, 0.0);
    computeViewTransform(canvasRect, &scale, &worldCenter);

    auto worldToScreen = [&](double wx, double wy) -> QPointF {
        return QPointF(canvasRect.center().x() + (wx - worldCenter.x()) * scale,
                       canvasRect.center().y() + (wy - worldCenter.y()) * scale);
    };

    const QString unit = m_unitIsMm ? QStringLiteral("mm") : QStringLiteral("px");

    // 1. 顶部标题与坐标读数条
    QFont titleFont = p.font();
    titleFont.setPointSize(8);
    titleFont.setBold(true);
    p.setFont(titleFont);
    p.setPen(QColor(QStringLiteral("#e2e8f0")));
    const QString headerLeft = QStringLiteral("%1 (%2)").arg(m_subtitle, unit);
    p.drawText(QRectF(10, 4, canvasRect.width() * 0.65, 20), Qt::AlignVCenter | Qt::AlignLeft, headerLeft);

    if (m_hasLatest) {
        const QString vAxisTag = (m_isDualMode && m_planeMode == DirectionPlaneMode::HorizontalPlane)
            ? QStringLiteral("Z")
            : QStringLiteral("Y");
        QString liveTxt = QStringLiteral("X:%1  %2:%3 %4")
                              .arg(formatCoord(m_latest.x), vAxisTag, formatCoord(m_latest.y), unit);
        if (m_latest.hasZAlt && m_planeMode == DirectionPlaneMode::HorizontalPlane)
            liveTxt += QStringLiteral("  | 高度Y:%1").arg(formatCoord(m_latest.zAlt));
        p.setPen(m_alarmed ? QColor(QStringLiteral("#f87171")) : QColor(QStringLiteral("#38bdf8")));
        p.drawText(QRectF(canvasRect.left(), 4, canvasRect.width(), 20),
                   Qt::AlignVCenter | Qt::AlignRight, liveTxt);
    }

    // 2. 画布底框与裁剪区
    p.save();
    p.setClipRect(canvasRect);
    p.fillRect(canvasRect, QColor(QStringLiteral("#0b1220")));

    // 3. 等比例网格线与主坐标轴
    const double gridStep = niceGridStep(56.0 / std::max(1e-6, scale));
    const double leftWorld = worldCenter.x() - (canvasRect.width() * 0.5) / scale;
    const double rightWorld = worldCenter.x() + (canvasRect.width() * 0.5) / scale;
    const double topWorld = worldCenter.y() - (canvasRect.height() * 0.5) / scale;
    const double bottomWorld = worldCenter.y() + (canvasRect.height() * 0.5) / scale;

    QFont axisFont = p.font();
    axisFont.setPointSize(7);
    axisFont.setBold(false);
    p.setFont(axisFont);

    if (m_showGrid) {
        const double xStart = std::floor(leftWorld / gridStep) * gridStep;
        for (double wx = xStart; wx <= rightWorld + gridStep * 0.5; wx += gridStep) {
            const QPointF s = worldToScreen(wx, 0.0);
            const bool isZero = std::abs(wx) < gridStep * 1e-4;
            p.setPen(QPen(isZero ? QColor(QStringLiteral("#475569")) : QColor(QStringLiteral("#1e293b")),
                          isZero ? 1.3 : 1.0));
            p.drawLine(QPointF(s.x(), canvasRect.top()), QPointF(s.x(), canvasRect.bottom()));
        }

        const double yStart = std::floor(topWorld / gridStep) * gridStep;
        for (double wy = yStart; wy <= bottomWorld + gridStep * 0.5; wy += gridStep) {
            const QPointF s = worldToScreen(0.0, wy);
            const bool isZero = std::abs(wy) < gridStep * 1e-4;
            p.setPen(QPen(isZero ? QColor(QStringLiteral("#475569")) : QColor(QStringLiteral("#1e293b")),
                          isZero ? 1.3 : 1.0));
            p.drawLine(QPointF(canvasRect.left(), s.y()), QPointF(canvasRect.right(), s.y()));
        }
    }

    // 4. 起点原点标记 (0, 0)
    const QPointF originS = worldToScreen(0.0, 0.0);
    p.setPen(QPen(QColor(QStringLiteral("#94a3b8")), 1.4));
    p.setBrush(Qt::NoBrush);
    p.drawEllipse(originS, 5.5, 5.5);
    p.drawLine(QPointF(originS.x() - 8.0, originS.y()), QPointF(originS.x() + 8.0, originS.y()));
    p.drawLine(QPointF(originS.x(), originS.y() - 8.0), QPointF(originS.x(), originS.y() + 8.0));
    p.setPen(QColor(QStringLiteral("#94a3b8")));
    p.drawText(QPointF(originS.x() + 8.0, originS.y() - 6.0), QStringLiteral("起点(0,0)"));

    // 5. 轨迹渐变平滑曲线（带拐角防过冲与丢跟断档细虚线提示）
    if (m_points.size() >= 2) {
        const int n = m_points.size();
        QVector<QPointF> screenPts;
        screenPts.reserve(n);
        for (int i = 0; i < n; ++i)
            screenPts.append(worldToScreen(m_points[i].x, m_points[i].y));

        const QPointF latestScreen = m_hasLatest ? worldToScreen(m_latest.x, m_latest.y) : QPointF();
        const bool hasTailHint = m_hasLatest && !m_pendingGap &&
            std::hypot(latestScreen.x() - screenPts.last().x(), latestScreen.y() - screenPts.last().y()) >= 1.5;

        p.setBrush(Qt::NoBrush);
        for (int i = 1; i < n; ++i) {
            const QPointF &p1 = screenPts[i - 1];
            const QPointF &p2 = screenPts[i];
            if (m_points[i].breakBefore) {
                p.setPen(QPen(QColor(148, 163, 184, 95), 1.1, Qt::DotLine, Qt::RoundCap));
                p.drawLine(p1, p2);
                continue;
            }

            const double t = double(i) / double(std::max(1, n - 1));
            const int r = int(std::round(13.0 + t * (56.0 - 13.0)));
            const int g = int(std::round(148.0 + t * (189.0 - 148.0)));
            const int b = int(std::round(136.0 + t * (248.0 - 136.0)));
            const int alpha = int(std::round(95.0 + t * 160.0));
            const double w = 1.6 + 1.4 * t;
            p.setPen(QPen(QColor(r, g, b, alpha), w, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));

            const double d12 = std::hypot(p2.x() - p1.x(), p2.y() - p1.y());
            if (!m_smoothCurve || d12 < 2.0) {
                p.drawLine(p1, p2);
                continue;
            }

            const QPointF v12((p2.x() - p1.x()) / d12, (p2.y() - p1.y()) / d12);
            QPointF c1 = p1 + v12 * (d12 / 3.0);
            QPointF c2 = p2 - v12 * (d12 / 3.0);

            if (i >= 2 && !m_points[i - 1].breakBefore) {
                const QPointF &p0 = screenPts[i - 2];
                const double d01 = std::hypot(p1.x() - p0.x(), p1.y() - p0.y());
                if (d01 >= 1e-3) {
                    const QPointF v01((p1.x() - p0.x()) / d01, (p1.y() - p0.y()) / d01);
                    const double cosTheta = v01.x() * v12.x() + v01.y() * v12.y();
                    const double cornerWeight = std::clamp((cosTheta - 0.15) / 0.55, 0.0, 1.0);
                    const QPointF tan1 = v01 + v12;
                    const double tan1Len = std::hypot(tan1.x(), tan1.y());
                    if (tan1Len > 1e-3 && cornerWeight > 0.0)
                        c1 = p1 + (tan1 / tan1Len) * ((d12 / 3.0) * cornerWeight);
                    else
                        c1 = p1;
                }
            }

            const bool hasNextPt = (i + 1 < n) && !m_points[i + 1].breakBefore;
            if (hasNextPt || (i == n - 1 && hasTailHint)) {
                const QPointF p3 = hasNextPt ? screenPts[i + 1] : latestScreen;
                const double d23 = std::hypot(p3.x() - p2.x(), p3.y() - p2.y());
                if (d23 >= 1e-3) {
                    const QPointF v23((p3.x() - p2.x()) / d23, (p3.y() - p2.y()) / d23);
                    const double cosTheta = v12.x() * v23.x() + v12.y() * v23.y();
                    const double cornerWeight = std::clamp((cosTheta - 0.15) / 0.55, 0.0, 1.0);
                    const QPointF tan2 = v12 + v23;
                    const double tan2Len = std::hypot(tan2.x(), tan2.y());
                    if (tan2Len > 1e-3 && cornerWeight > 0.0)
                        c2 = p2 - (tan2 / tan2Len) * ((d12 / 3.0) * cornerWeight);
                    else
                        c2 = p2;
                }
            }

            QPainterPath seg;
            seg.moveTo(p1);
            seg.cubicTo(c1, c2, p2);
            p.drawPath(seg);
        }
        // 把最后一个轨迹采样点连到实时位置，保证光标紧贴轨迹末端
        if (m_hasLatest && !m_pendingGap) {
            p.setPen(QPen(QColor(QStringLiteral("#38bdf8")), 2.6, Qt::SolidLine, Qt::RoundCap));
            p.drawLine(screenPts.last(), latestScreen);
        }
    } else if (m_points.size() == 1 && m_hasLatest && !m_pendingGap) {
        p.setPen(QPen(QColor(QStringLiteral("#38bdf8")), 2.6, Qt::SolidLine, Qt::RoundCap));
        p.drawLine(worldToScreen(m_points.last().x, m_points.last().y),
                   worldToScreen(m_latest.x, m_latest.y));
    }

    // 6. 净位移虚线矢量（起点 -> 当前点）与当前位置光点
    if (m_hasLatest) {
        const QPointF currS = worldToScreen(m_latest.x, m_latest.y);
        const double netDist = std::hypot(m_latest.x, m_latest.y);

        if (m_showNetVector && std::hypot(currS.x() - originS.x(), currS.y() - originS.y()) >= 12.0) {
            p.setPen(QPen(QColor(245, 158, 11, 185), 1.4, Qt::DashLine));
            p.drawLine(originS, currS);
            const QPointF mid((originS.x() + currS.x()) * 0.5, (originS.y() + currS.y()) * 0.5);
            p.setPen(QColor(QStringLiteral("#fbbf24")));
            p.drawText(QPointF(mid.x() + 6.0, mid.y() - 4.0),
                       QStringLiteral("净 %1").arg(formatDistance(netDist)));
        }

        // 外光晕 + 中心实心点
        const QColor coreC = m_alarmed ? QColor(QStringLiteral("#ef4444")) : QColor(QStringLiteral("#38bdf8"));
        QColor haloC = coreC;
        haloC.setAlpha(75);
        p.setPen(Qt::NoPen);
        p.setBrush(haloC);
        p.drawEllipse(currS, 11.0, 11.0);
        p.setBrush(coreC);
        p.setPen(QPen(QColor(QStringLiteral("#f8fafc")), 1.8));
        p.drawEllipse(currS, 5.0, 5.0);
    } else {
        // 空态提示
        QFont emptyFont = p.font();
        emptyFont.setPointSize(9);
        p.setFont(emptyFont);
        p.setPen(QColor(QStringLiteral("#64748b")));
        p.drawText(canvasRect, Qt::AlignCenter,
                   m_isDualMode
                       ? QStringLiteral("等待双摄锁定目标后绘制 2D 俯视轨迹\n（左键拖拽平移 · 滚轮缩放 · 双击居中）")
                       : QStringLiteral("等待添加监测点后绘制 2D 位置轨迹\n（左键拖拽平移 · 滚轮缩放 · 双击居中）"));
    }

    // 7. 四边方位罗盘标识（与运动路程方向完全一致）
    QFont dirFont = p.font();
    dirFont.setPointSize(8);
    dirFont.setBold(true);
    p.setFont(dirFont);
    p.setPen(QColor(148, 163, 184, 210));
    const QString topDir = (m_planeMode == DirectionPlaneMode::HorizontalPlane)
        ? QStringLiteral("↑ 向后")
        : QStringLiteral("↑ 向上");
    const QString botDir = (m_planeMode == DirectionPlaneMode::HorizontalPlane)
        ? QStringLiteral("↓ 向前")
        : QStringLiteral("↓ 向下");
    p.drawText(QRectF(canvasRect.left(), canvasRect.top() + 4, canvasRect.width(), 16), Qt::AlignHCenter | Qt::AlignTop, topDir);
    p.drawText(QRectF(canvasRect.left(), canvasRect.bottom() - 20, canvasRect.width(), 16), Qt::AlignHCenter | Qt::AlignBottom, botDir);
    p.drawText(QRectF(canvasRect.left() + 6, canvasRect.top(), 60, canvasRect.height()), Qt::AlignVCenter | Qt::AlignLeft, QStringLiteral("← 向左"));
    p.drawText(QRectF(canvasRect.right() - 66, canvasRect.top(), 60, canvasRect.height()), Qt::AlignVCenter | Qt::AlignRight, QStringLiteral("向右 →"));

    // 8. 左下角比例尺
    const double scaleBarPx = gridStep * scale;
    if (scaleBarPx >= 24.0 && scaleBarPx <= canvasRect.width() * 0.45) {
        const double bx = canvasRect.left() + 12.0;
        const double by = canvasRect.bottom() - 12.0;
        p.setPen(QPen(QColor(QStringLiteral("#cbd5e1")), 1.8));
        p.drawLine(QPointF(bx, by), QPointF(bx + scaleBarPx, by));
        p.drawLine(QPointF(bx, by - 4.0), QPointF(bx, by + 2.0));
        p.drawLine(QPointF(bx + scaleBarPx, by - 4.0), QPointF(bx + scaleBarPx, by + 2.0));
        p.setFont(axisFont);
        p.drawText(QRectF(bx, by - 17.0, std::max(60.0, scaleBarPx), 14.0),
                   Qt::AlignLeft | Qt::AlignVCenter, formatDistance(gridStep));
    }

    p.restore();

    // 9. 外框与刻度数字（位于裁剪区外侧）
    p.setPen(QPen(QColor(QStringLiteral("#334155")), 1.0));
    p.drawRect(canvasRect);

    p.setFont(axisFont);
    p.setPen(QColor(QStringLiteral("#94a3b8")));
    if (m_showGrid) {
        const double xStart = std::floor(leftWorld / gridStep) * gridStep;
        for (double wx = xStart; wx <= rightWorld + gridStep * 0.5; wx += gridStep) {
            const QPointF s = worldToScreen(wx, 0.0);
            if (s.x() < canvasRect.left() + 12.0 || s.x() > canvasRect.right() - 12.0)
                continue;
            const double disp = (std::abs(wx) < 1e-6) ? 0.0 : wx;
            p.drawText(QRectF(s.x() - 24.0, canvasRect.bottom() + 3.0, 48.0, 16.0),
                       Qt::AlignCenter, QString::number(disp, 'f', gridStep < 1.0 ? 1 : 0));
        }

        const double yStart = std::floor(topWorld / gridStep) * gridStep;
        for (double wy = yStart; wy <= bottomWorld + gridStep * 0.5; wy += gridStep) {
            const QPointF s = worldToScreen(0.0, wy);
            if (s.y() < canvasRect.top() + 8.0 || s.y() > canvasRect.bottom() - 8.0)
                continue;
            const double disp = (std::abs(wy) < 1e-6) ? 0.0 : wy;
            p.drawText(QRectF(2.0, s.y() - 8.0, 38.0, 16.0),
                       Qt::AlignRight | Qt::AlignVCenter, QString::number(disp, 'f', gridStep < 1.0 ? 1 : 0));
        }
    }
}

void TrajectoryCanvasWidget::wheelEvent(QWheelEvent *event)
{
    const QRectF canvasRect = rect().adjusted(44, 28, -16, -24);
    double curScale = 1.0;
    QPointF curCenter(0.0, 0.0);
    computeViewTransform(canvasRect, &curScale, &curCenter);

    if (m_autoFit) {
        m_manualScale = curScale;
        m_manualCenter = curCenter;
        m_autoFit = false;
        emit autoFitChanged(false);
    }

    const double factor = (event->angleDelta().y() > 0) ? 1.18 : (1.0 / 1.18);
    const QPointF mousePos = event->position();
    const QPointF worldBefore(
        m_manualCenter.x() + (mousePos.x() - canvasRect.center().x()) / m_manualScale,
        m_manualCenter.y() + (mousePos.y() - canvasRect.center().y()) / m_manualScale);

    m_manualScale = std::clamp(m_manualScale * factor, 0.05, 80.0);
    m_manualCenter = QPointF(
        worldBefore.x() - (mousePos.x() - canvasRect.center().x()) / m_manualScale,
        worldBefore.y() - (mousePos.y() - canvasRect.center().y()) / m_manualScale);

    update();
    event->accept();
}

void TrajectoryCanvasWidget::mousePressEvent(QMouseEvent *event)
{
    if (event->button() == Qt::LeftButton) {
        const QRectF canvasRect = rect().adjusted(44, 28, -16, -24);
        if (m_autoFit) {
            computeViewTransform(canvasRect, &m_manualScale, &m_manualCenter);
            m_autoFit = false;
            emit autoFitChanged(false);
        }
        m_dragging = true;
        m_lastDragPos = event->position();
        setCursor(Qt::ClosedHandCursor);
        event->accept();
        return;
    }
    QWidget::mousePressEvent(event);
}

void TrajectoryCanvasWidget::mouseMoveEvent(QMouseEvent *event)
{
    if (m_dragging) {
        const QPointF delta = event->position() - m_lastDragPos;
        m_lastDragPos = event->position();
        m_manualCenter -= QPointF(delta.x() / std::max(1e-6, m_manualScale),
                                  delta.y() / std::max(1e-6, m_manualScale));
        update();
        event->accept();
        return;
    }
    QWidget::mouseMoveEvent(event);
}

void TrajectoryCanvasWidget::mouseReleaseEvent(QMouseEvent *event)
{
    if (event->button() == Qt::LeftButton && m_dragging) {
        m_dragging = false;
        unsetCursor();
        event->accept();
        return;
    }
    QWidget::mouseReleaseEvent(event);
}

void TrajectoryCanvasWidget::mouseDoubleClickEvent(QMouseEvent *event)
{
    if (event->button() == Qt::LeftButton) {
        resetView();
        event->accept();
        return;
    }
    QWidget::mouseDoubleClickEvent(event);
}
