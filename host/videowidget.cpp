#include "videowidget.h"

#include <QMenu>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QtMath>

#include <algorithm>
#include <cmath>

VideoWidget::VideoWidget(const QString &title, QWidget *parent)
    : QWidget(parent), m_title(title)
{
    setMinimumSize(360, 270);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setMouseTracking(true);
    setCursor(Qt::CrossCursor);
}

void VideoWidget::setResult(const ChannelResult &result)
{
    m_result = result;
    m_monitoringAvailable = false;
    m_unavailableReason.clear();
    update();
}

void VideoWidget::setStatus(const QString &status)
{
    m_status = status;
    update();
}

void VideoWidget::setHighlightedPointId(int pointId)
{
    if (m_highlightedPointId == pointId)
        return;
    m_highlightedPointId = pointId;
    update();
}

void VideoWidget::setInteractionMode(InteractionMode mode)
{
    m_mode = mode;
    m_calibPicks.clear();
    m_dragging = false;
    update();
}

void VideoWidget::clear()
{
    m_result = ChannelResult();
    m_calibPicks.clear();
    m_dragging = false;
    m_hoveredPointId = -1;
    update();
}

void VideoWidget::setMonitoringUnavailable(const QString &reason)
{
    m_monitoringAvailable = true;
    m_unavailableReason = reason;
    m_result = ChannelResult();
    update();
}

QRectF VideoWidget::imageRect() const
{
    if (m_result.image.isNull())
        return QRectF();
    const QSizeF imgSize = m_result.image.size();
    const QSizeF box = size();
    const double scale = std::min(box.width() / imgSize.width(), box.height() / imgSize.height());
    const double w = imgSize.width() * scale;
    const double h = imgSize.height() * scale;
    return QRectF((box.width() - w) * 0.5, (box.height() - h) * 0.5, w, h);
}

QPointF VideoWidget::widgetToImagePoint(const QPointF &pos, const QRectF &target) const
{
    if (target.isEmpty() || m_result.image.isNull())
        return QPointF();
    const double u = std::clamp((pos.x() - target.left()) / target.width(), 0.0, 1.0) * m_result.image.width();
    const double v = std::clamp((pos.y() - target.top()) / target.height(), 0.0, 1.0) * m_result.image.height();
    return QPointF(u, v);
}

QPointF VideoWidget::imageToWidgetPoint(const QPointF &imgPt, const QRectF &target) const
{
    if (target.isEmpty() || m_result.image.isNull())
        return QPointF();
    return QPointF(target.left() + imgPt.x() * target.width() / double(m_result.image.width()),
                   target.top() + imgPt.y() * target.height() / double(m_result.image.height()));
}

int VideoWidget::hitTestPoint(const QPointF &widgetPos, const QRectF &target) const
{
    int bestId = -1;
    double bestDist = 16.0;
    for (const auto &pt : m_result.points) {
        const QPointF wp = imageToWidgetPoint(pt.rawPosPx, target);
        const double d = std::hypot(wp.x() - widgetPos.x(), wp.y() - widgetPos.y());
        if (d < bestDist) {
            bestDist = d;
            bestId = pt.id;
        }
    }
    return bestId;
}

void VideoWidget::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.fillRect(rect(), QColor(QStringLiteral("#0f172a")));

    const QRectF target = imageRect();
    if (!m_result.image.isNull() && !target.isEmpty()) {
        p.setRenderHint(QPainter::SmoothPixmapTransform, true);
        p.drawImage(target, m_result.image);

        if (m_result.seq != m_lastPaintedSeq) {
            m_lastPaintedSeq = m_result.seq;
            emit framePresented(m_result.seq);
        }

        // 绘制已标定的矩形框（若为四点单应性标定）
        if (m_result.calibration.mode == CalibrationMode::PlanarHomography &&
            m_result.calibration.imagePoints.size() == 4) {
            QPolygonF poly;
            for (const auto &pt : m_result.calibration.imagePoints)
                poly << imageToWidgetPoint(pt, target);
            p.setPen(QPen(QColor(56, 189, 248, 120), 1.5, Qt::DashLine));
            p.setBrush(Qt::NoBrush);
            p.drawPolygon(poly);
        }

        // 短暂高亮显示最近一次 YOLO-Seg / 前景抠图分割出的物体轮廓（约 2.8 秒后平滑淡出）
        if (m_result.segContourPx.size() >= 3) {
            double fade = 1.0;
            if (m_result.segHighlightUntilMs >= 0 && m_result.observedAtMs >= 0) {
                const qint64 remMs = m_result.segHighlightUntilMs - m_result.observedAtMs;
                if (remMs <= 0)
                    fade = 0.0;
                else if (remMs < 900)
                    fade = double(remMs) / 900.0;
            }
            if (fade > 0.02) {
                QPolygonF segPoly;
                segPoly.reserve(m_result.segContourPx.size());
                for (const auto &pt : m_result.segContourPx)
                    segPoly << imageToWidgetPoint(pt, target);
                p.setPen(QPen(QColor(56, 189, 248, int(std::round(220.0 * fade))), 2.0));
                p.setBrush(QColor(56, 189, 248, int(std::round(36.0 * fade))));
                p.drawPolygon(segPoly);

                if (!m_result.segLabel.isEmpty()) {
                    const QRectF bounds = segPoly.boundingRect();
                    QFont sf = p.font();
                    sf.setPointSize(8);
                    sf.setBold(true);
                    p.setFont(sf);
                    const QFontMetrics sfm(sf);
                    const double lw = sfm.horizontalAdvance(m_result.segLabel) + 12.0;
                    const double lh = 18.0;
                    const double lx = std::clamp(bounds.left(), target.left() + 4.0, std::max(target.left() + 4.0, target.right() - lw - 4.0));
                    const double ly = std::clamp(bounds.top() - lh - 4.0, target.top() + 6.0, std::max(target.top() + 6.0, target.bottom() - lh - 4.0));
                    const QRectF lblRect(lx, ly, lw, lh);
                    p.setPen(QPen(QColor(56, 189, 248, int(std::round(220.0 * fade))), 1.0));
                    p.setBrush(QColor(15, 23, 42, int(std::round(215.0 * fade))));
                    p.drawRoundedRect(lblRect, 3.0, 3.0);
                    p.setPen(QColor(125, 211, 252, int(std::round(255.0 * fade))));
                    p.drawText(lblRect, Qt::AlignCenter, m_result.segLabel);
                }
            }
        }

        // 判定当前画面是否存在被选中的高亮测点
        bool hasHighlightHere = false;
        if (m_highlightedPointId > 0) {
            for (const auto &pt : m_result.points) {
                if (pt.id == m_highlightedPointId) {
                    hasHighlightHere = true;
                    break;
                }
            }
        }

        // 第 1 层：已丢失测点默认完全隐藏（不再在空白背景残留标点），仅在表格选中或鼠标悬停时弱化提示
        int targetTotal = 0;
        int targetValid = 0;
        for (const auto &pt : m_result.points) {
            if (!pt.isReference) {
                ++targetTotal;
                if (pt.valid) ++targetValid;
            }
            if (pt.valid) continue;
            const bool emphasized = (pt.id == m_highlightedPointId || pt.id == m_hoveredPointId);
            if (!emphasized)
                continue;
            const QPointF currW = imageToWidgetPoint(pt.rawPosPx, target);
            p.setPen(QPen(QColor(226, 232, 240, 175), 1.3, Qt::DashLine));
            p.setBrush(Qt::NoBrush);
            p.drawEllipse(currW, 8.0, 8.0);
            p.setPen(QPen(QColor(226, 232, 240, 190), 1.0));
            p.setBrush(QColor(148, 163, 184, 175));
            p.drawEllipse(currW, 4.2, 4.2);
        }

        // 若当前通道的目标测点已全部丢失（目标离开视野或被遮挡），在左上角展示醒目提示，不留假标点
        if (targetTotal > 0 && targetValid == 0) {
            const QString lostMsg = QStringLiteral("目标已丢失 · 等待目标回到画面");
            QFont lf = p.font();
            lf.setPointSize(9);
            lf.setBold(true);
            p.setFont(lf);
            const QFontMetrics lfm(lf);
            const double bw = lfm.horizontalAdvance(lostMsg) + 18.0;
            const double bh = 24.0;
            const QRectF pill(target.left() + 8.0, target.top() + 8.0, bw, bh);
            p.setPen(QPen(QColor(245, 158, 11, 220), 1.2));
            p.setBrush(QColor(120, 53, 15, 205));
            p.drawRoundedRect(pill, 4.0, 4.0);
            p.setPen(QColor(254, 243, 199));
            p.drawText(pill, Qt::AlignCenter, lostMsg);
        }

        // 第 2 层：有效测点的短尾迹渐变淡出 + 位移矢量
        constexpr int kMaxTrailPoints = 25;
        for (const auto &pt : m_result.points) {
            if (!pt.valid) continue;
            const bool isHighlighted = (pt.id == m_highlightedPointId);
            const double dimFactor = (hasHighlightHere && !isHighlighted) ? 0.42 : 1.0;
            const QPointF baseW = imageToWidgetPoint(pt.baselinePosPx, target);
            const QPointF currW = imageToWidgetPoint(pt.rawPosPx, target);
            const QColor c = pt.color; // 始终保留测点本色，不被报警染红

            // 2a. 短尾迹时空双维度渐变淡出（最多 25 帧且 1.5s 自动消散，停稳后自然消失）
            if (m_showTrajectory && pt.trajectoryPx.size() >= 2) {
                const int total = pt.trajectoryPx.size();
                const int startIdx = std::max(0, total - kMaxTrailPoints);
                const int segCount = total - 1 - startIdx;
                const bool hasTs = (pt.trajectoryTsMs.size() == total && m_result.observedAtMs >= 0);
                constexpr double kFadeWindowMs = 1500.0;
                if (segCount > 0) {
                    p.setBrush(Qt::NoBrush);
                    QPointF prevW = imageToWidgetPoint(pt.trajectoryPx[startIdx], target);
                    for (int i = startIdx + 1; i < total; ++i) {
                        const QPointF nextW = imageToWidgetPoint(pt.trajectoryPx[i], target);
                        const double t = double(i - startIdx) / double(segCount); // (0, 1]
                        double ageFade = 1.0;
                        if (hasTs) {
                            const double ageMs = double(std::max<qint64>(0, m_result.observedAtMs - pt.trajectoryTsMs[i]));
                            ageFade = std::clamp(1.0 - ageMs / kFadeWindowMs, 0.0, 1.0);
                        }
                        if (ageFade > 0.02) {
                            QColor segC = c;
                            const int alpha = int(std::round((18.0 + 185.0 * t * t) * ageFade * dimFactor));
                            segC.setAlpha(std::clamp(alpha, 0, 235));
                            const double width = (isHighlighted ? 1.3 : 0.9) + (isHighlighted ? 1.8 : 1.3) * t * ageFade;
                            p.setPen(QPen(segC, width, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
                            p.drawLine(prevW, nextW);
                        }
                        prevW = nextW;
                    }
                }
            }

            // 2b. 基准点标记 + 位移矢量（保留测点本色）
            if (!pt.isReference && (m_showVectors || isHighlighted)) {
                p.setPen(QPen(QColor(255, 255, 255, int(std::round(105.0 * dimFactor))), 1.0));
                p.drawLine(QPointF(baseW.x() - 3.5, baseW.y()), QPointF(baseW.x() + 3.5, baseW.y()));
                p.drawLine(QPointF(baseW.x(), baseW.y() - 3.5), QPointF(baseW.x(), baseW.y() + 3.5));

                if (m_showVectors) {
                    QColor vecC = c;
                    vecC.setAlpha(int(std::round((isHighlighted ? 230.0 : 165.0) * dimFactor)));
                    p.setPen(QPen(vecC, isHighlighted ? 2.0 : 1.35, Qt::DashLine));
                    p.drawLine(baseW, currW);

                    // 位移超过一定长度时在末端补一个小方向箭头，直观展示运动方向
                    const double vx = currW.x() - baseW.x();
                    const double vy = currW.y() - baseW.y();
                    const double vLen = std::hypot(vx, vy);
                    if (vLen >= 20.0) {
                        const double ux = vx / vLen;
                        const double uy = vy / vLen;
                        const QPointF tip(currW.x() - ux * 10.0, currW.y() - uy * 10.0);
                        const double headLen = isHighlighted ? 7.5 : 6.0;
                        const double wing = isHighlighted ? 3.8 : 3.0;
                        const QPointF leftWing(tip.x() - ux * headLen - uy * wing,
                                               tip.y() - uy * headLen + ux * wing);
                        const QPointF rightWing(tip.x() - ux * headLen + uy * wing,
                                                tip.y() - uy * headLen - ux * wing);
                        p.setPen(Qt::NoPen);
                        p.setBrush(vecC);
                        QPolygonF arrow;
                        arrow << tip << leftWing << rightWing;
                        p.drawPolygon(arrow);
                    }
                }
            }
        }

        // 第 3 层：有效测点准星、选中高亮光环与报警红圈外环
        for (const auto &pt : m_result.points) {
            if (!pt.valid) continue;
            const bool isHighlighted = (pt.id == m_highlightedPointId);
            const double dimFactor = (hasHighlightHere && !isHighlighted) ? 0.55 : 1.0;
            const QPointF currW = imageToWidgetPoint(pt.rawPosPx, target);
            QColor c = pt.color;
            c.setAlpha(int(std::round(255.0 * dimFactor)));

            // 报警改用外圈标记（软红光晕 + 醒目红色虚线外环），保留点位本色
            if (pt.alarmed) {
                p.setBrush(Qt::NoBrush);
                p.setPen(QPen(QColor(239, 68, 68, int(std::round(85.0 * dimFactor))), 3.5));
                p.drawEllipse(currW, 11.5, 11.5);
                QPen alarmPen(QColor(239, 68, 68, int(std::round(235.0 * dimFactor))), 1.6, Qt::CustomDashLine);
                alarmPen.setDashPattern({3.0, 2.2});
                p.setPen(alarmPen);
                p.drawEllipse(currW, 11.5, 11.5);
            }

            // 表格/图例选中高亮外环
            if (isHighlighted) {
                p.setBrush(Qt::NoBrush);
                p.setPen(QPen(QColor(255, 255, 255, 225), 1.8));
                p.drawEllipse(currW, pt.alarmed ? 14.5 : 10.0, pt.alarmed ? 14.5 : 10.0);
            }

            // 测点本体准星（测点本色）
            p.setPen(QPen(c, isHighlighted ? 2.3 : 1.8));
            p.setBrush(pt.isReference ? QColor(56, 189, 248, int(std::round(50.0 * dimFactor))) : Qt::NoBrush);
            if (pt.isReference) {
                p.drawRect(QRectF(currW.x() - 6.0, currW.y() - 6.0, 12.0, 12.0));
            } else {
                p.drawEllipse(currW, 6.0, 6.0);
            }
            p.drawLine(QPointF(currW.x() - 9.5, currW.y()), QPointF(currW.x() - 3.5, currW.y()));
            p.drawLine(QPointF(currW.x() + 3.5, currW.y()), QPointF(currW.x() + 9.5, currW.y()));
            p.drawLine(QPointF(currW.x(), currW.y() - 9.5), QPointF(currW.x(), currW.y() - 3.5));
            p.drawLine(QPointF(currW.x(), currW.y() + 3.5), QPointF(currW.x(), currW.y() + 9.5));
        }

        // 第 4 层：标签文字（丢失点仅在悬停/选中时显示；有效点自动防重叠避让）
        QVector<QRectF> placedLabels;

        QFont lf = p.font();
        lf.setPointSize(8);
        lf.setBold(true);
        p.setFont(lf);
        const QFontMetrics lfm(lf);

        auto drawLabelForPoint = [&](const PointMeasurement &pt) {
            const bool isHighlighted = (pt.id == m_highlightedPointId);
            const bool isHovered = (pt.id == m_hoveredPointId);
            if (!pt.valid && !isHighlighted && !isHovered)
                return;

            const QPointF currW = imageToWidgetPoint(pt.rawPosPx, target);
            // 目标标点只显示紧凑编号（不显示多少 px/mm，避免遮挡目标）；丢失点仅悬停/选中时提示“丢失”
            QString tag = pt.label;
            if (!pt.valid)
                tag += QStringLiteral(" 丢失");

            const int alarmDotSpace = (pt.valid && pt.alarmed) ? 9 : 0;
            const QRect rawBox = lfm.boundingRect(tag);
            const double w = rawBox.width() + 8.0 + alarmDotSpace;
            const double h = rawBox.height() + 3.0;
            const double pad = 4.0;

            // 候选位置（右上、右下、左上、左下、正上、正下、外扩偏移），挑选无重叠且在画面内的首个位置
            const QVector<QPointF> candidates = {
                QPointF(currW.x() + 13.0, currW.y() - h * 0.5 - 4.0),
                QPointF(currW.x() + 13.0, currW.y() + 5.0),
                QPointF(currW.x() - w - 13.0, currW.y() - h * 0.5 - 4.0),
                QPointF(currW.x() - w - 13.0, currW.y() + 5.0),
                QPointF(currW.x() - w * 0.5, currW.y() - h - 14.0),
                QPointF(currW.x() - w * 0.5, currW.y() + 14.0),
                QPointF(currW.x() + 13.0, currW.y() - h - 14.0),
                QPointF(currW.x() + 13.0, currW.y() + h + 10.0),
                QPointF(currW.x() - w - 13.0, currW.y() - h - 14.0),
                QPointF(currW.x() - w - 13.0, currW.y() + h + 10.0)
            };

            QRectF bestRect;
            double bestPenalty = 1e18;
            for (const QPointF &pos : candidates) {
                const double x = std::clamp(pos.x(), target.left() + pad, std::max(target.left() + pad, target.right() - w - pad));
                const double y = std::clamp(pos.y(), target.top() + pad, std::max(target.top() + pad, target.bottom() - h - pad));
                const QRectF cand(x, y, w, h);
                double overlapArea = 0.0;
                for (const QRectF &used : placedLabels) {
                    const QRectF inter = cand.intersected(used.adjusted(-2, -2, 2, 2));
                    if (!inter.isEmpty())
                        overlapArea += inter.width() * inter.height();
                }
                const double distPenalty = std::hypot(cand.center().x() - currW.x(), cand.center().y() - currW.y()) * 0.05;
                const double penalty = overlapArea * 100.0 + distPenalty;
                if (penalty < bestPenalty) {
                    bestPenalty = penalty;
                    bestRect = cand;
                    if (overlapArea == 0.0)
                        break;
                }
            }
            placedLabels.append(bestRect);

            const double dimFactor = (hasHighlightHere && !isHighlighted && !isHovered) ? 0.55 : 1.0;
            const double anchorDist = std::hypot(bestRect.center().x() - currW.x(), bestRect.center().y() - currW.y());
            if (anchorDist > std::max(w * 0.5 + 16.0, 28.0)) {
                QColor lineC = pt.valid ? pt.color : QColor(QStringLiteral("#94a3b8"));
                lineC.setAlpha(int(std::round(130.0 * dimFactor)));
                p.setPen(QPen(lineC, 0.9));
                p.drawLine(currW, bestRect.center());
            }

            const QColor bgColor(15, 23, 42, int(std::round((isHighlighted ? 235.0 : 195.0) * dimFactor)));
            QColor borderColor = pt.valid
                ? (isHighlighted ? QColor(255, 255, 255, 225)
                                 : (pt.alarmed ? QColor(239, 68, 68, int(std::round(220.0 * dimFactor)))
                                               : QColor(51, 65, 85, int(std::round(160.0 * dimFactor)))))
                : QColor(148, 163, 184, 150);

            p.setPen(QPen(borderColor, (isHighlighted || (pt.valid && pt.alarmed)) ? 1.2 : 0.8));
            p.setBrush(bgColor);
            p.drawRoundedRect(bestRect, 3.0, 3.0);

            QRectF textRect = bestRect;
            if (pt.valid && pt.alarmed) {
                p.setPen(Qt::NoPen);
                p.setBrush(QColor(239, 68, 68, int(std::round(240.0 * dimFactor))));
                p.drawEllipse(QPointF(bestRect.left() + 7.5, bestRect.center().y()), 2.8, 2.8);
                textRect.adjust(alarmDotSpace, 0, -2, 0);
            }

            QColor txtC = pt.valid ? pt.color : QColor(QStringLiteral("#cbd5e1"));
            txtC.setAlpha(int(std::round(255.0 * dimFactor)));
            p.setPen(txtC);
            p.drawText(textRect, Qt::AlignCenter, tag);
        };

        // 先画高亮/悬停点标签（优先占最佳位置），再画其余点
        for (const auto &pt : m_result.points)
            if (pt.id == m_highlightedPointId || pt.id == m_hoveredPointId)
                drawLabelForPoint(pt);
        for (const auto &pt : m_result.points)
            if (pt.id != m_highlightedPointId && pt.id != m_hoveredPointId)
                drawLabelForPoint(pt);

        // 框选 ROI 提示框
        if (m_dragging && m_mode == InteractionMode::TrackPoints) {
            const QRectF sel = QRectF(m_dragStart, m_dragCurrent).normalized();
            p.setPen(QPen(QColor(34, 197, 94), 1.8, Qt::DashLine));
            p.setBrush(QColor(34, 197, 94, 35));
            p.drawRect(sel);
        }

        // 标定交互叠加
        if (m_mode != InteractionMode::TrackPoints) {
            p.setPen(QPen(QColor(250, 204, 21), 2.0));
            p.setBrush(QColor(250, 204, 21, 90));
            for (int i = 0; i < m_calibPicks.size(); ++i) {
                const QPointF wp = imageToWidgetPoint(m_calibPicks[i], target);
                p.drawEllipse(wp, 5.5, 5.5);
                p.drawText(wp + QPointF(8, -6), QStringLiteral("C%1").arg(i + 1));
            }
            if (m_calibPicks.size() >= 2) {
                for (int i = 0; i + 1 < m_calibPicks.size(); ++i)
                    p.drawLine(imageToWidgetPoint(m_calibPicks[i], target),
                               imageToWidgetPoint(m_calibPicks[i + 1], target));
            }
            const QString tip = (m_mode == InteractionMode::CalibrateTwoPoint)
                ? QStringLiteral("标定模式：请依次左键点击已知长度标尺的两个端点 (%1/2)，右键取消").arg(m_calibPicks.size())
                : QStringLiteral("四点平面标定：请按顺时针依次点击矩形已知区域的4个角 (%1/4)，右键取消").arg(m_calibPicks.size());
            p.fillRect(QRectF(target.left() + 8, target.bottom() - 30, target.width() - 16, 24), QColor(15, 23, 42, 220));
            p.setPen(QColor(250, 204, 21));
            p.drawText(QRectF(target.left() + 12, target.bottom() - 30, target.width() - 24, 24),
                       Qt::AlignVCenter | Qt::AlignLeft, tip);
        }
    } else {
        p.setPen(QColor(QStringLiteral("#94a3b8")));
        const QString msg = m_monitoringAvailable
            ? m_unavailableReason
            : (m_status.isEmpty() ? QStringLiteral("%1 等待 ESP32-CAM 无线连接...").arg(m_title) : m_status);
        p.drawText(rect().adjusted(16, 16, -16, -16), Qt::AlignCenter | Qt::TextWordWrap, msg);
    }
}

void VideoWidget::mousePressEvent(QMouseEvent *event)
{
    const QRectF target = imageRect();
    if (target.isEmpty() || m_result.image.isNull())
        return;

    if (event->button() == Qt::RightButton) {
        if (m_dragging) {
            m_dragging = false;
            update();
        }
        if (m_mode != InteractionMode::TrackPoints) {
            m_calibPicks.clear();
            m_mode = InteractionMode::TrackPoints;
            emit calibrationCancelled();
            update();
            return;
        }
        const int hitId = hitTestPoint(event->position(), target);
        QMenu menu(this);
        if (hitId > 0) {
            bool isRef = false;
            for (const auto &pt : m_result.points)
                if (pt.id == hitId) isRef = pt.isReference;
            QAction *actRef = menu.addAction(isRef ? QStringLiteral("取消静态参考点 (恢复为普通测点)")
                                                   : QStringLiteral("设为静态参考点 (REF 防抖基准)"));
            QAction *actDel = menu.addAction(QStringLiteral("删除该监测点"));
            QAction *chosen = menu.exec(event->globalPosition().toPoint());
            if (chosen == actRef) emit pointToggleRefRequested(hitId);
            else if (chosen == actDel) emit pointRemoveRequested(hitId);
        } else {
            QAction *actAuto = menu.addAction(QStringLiteral("YOLO-Seg 自动识别目标并布点"));
            QAction *actClearLost = nullptr;
            QAction *actClear = nullptr;
            if (!m_result.points.isEmpty()) {
                menu.addSeparator();
                bool hasLost = false;
                for (const auto &pt : m_result.points)
                    if (!pt.valid) { hasLost = true; break; }
                if (hasLost)
                    actClearLost = menu.addAction(QStringLiteral("清理本路丢失监测点"));
                actClear = menu.addAction(QStringLiteral("清空本路全部监测点"));
            }
            QAction *chosen = menu.exec(event->globalPosition().toPoint());
            if (chosen == actAuto)
                emit autoDetectRequested();
            else if (chosen && chosen == actClearLost)
                emit clearLostPointsRequested();
            else if (chosen && chosen == actClear)
                emit clearAllPointsRequested();
        }
        return;
    }

    if (event->button() == Qt::LeftButton && target.contains(event->position())) {
        if (m_mode == InteractionMode::CalibrateTwoPoint) {
            m_calibPicks.append(widgetToImagePoint(event->position(), target));
            update();
            if (m_calibPicks.size() == 2) {
                const QPointF p1 = m_calibPicks[0], p2 = m_calibPicks[1];
                m_calibPicks.clear();
                m_mode = InteractionMode::TrackPoints;
                emit twoPointCalibPicked(p1, p2);
            }
            return;
        }
        if (m_mode == InteractionMode::CalibrateFourPoint) {
            m_calibPicks.append(widgetToImagePoint(event->position(), target));
            update();
            if (m_calibPicks.size() == 4) {
                const QVector<QPointF> quad = m_calibPicks;
                m_calibPicks.clear();
                m_mode = InteractionMode::TrackPoints;
                emit fourPointCalibPicked(quad);
            }
            return;
        }

        m_dragging = true;
        m_dragStart = event->position();
        m_dragCurrent = event->position();
        update();
    }
}

void VideoWidget::mouseMoveEvent(QMouseEvent *event)
{
    if (m_dragging) {
        m_dragCurrent = event->position();
        update();
        return;
    }
    const QRectF target = imageRect();
    const int hit = (!target.isEmpty() && !m_result.image.isNull())
        ? hitTestPoint(event->position(), target)
        : -1;
    if (hit != m_hoveredPointId) {
        m_hoveredPointId = hit;
        update();
    }
}

void VideoWidget::leaveEvent(QEvent *event)
{
    QWidget::leaveEvent(event);
    if (m_hoveredPointId != -1) {
        m_hoveredPointId = -1;
        update();
    }
}

void VideoWidget::focusOutEvent(QFocusEvent *event)
{
    QWidget::focusOutEvent(event);
    if (m_dragging) {
        m_dragging = false;
        update();
    }
}

void VideoWidget::mouseReleaseEvent(QMouseEvent *event)
{
    if (!m_dragging || event->button() != Qt::LeftButton)
        return;
    m_dragging = false;
    const QRectF target = imageRect();
    if (target.isEmpty() || m_result.image.isNull()) {
        update();
        return;
    }

    const QRectF dragRect = QRectF(m_dragStart, event->position()).normalized();
    if (dragRect.width() < 12.0 && dragRect.height() < 12.0) {
        const bool asRef = event->modifiers().testFlag(Qt::ShiftModifier);
        emit pointAddRequested(widgetToImagePoint(event->position(), target), asRef);
    } else {
        const QPointF tl = widgetToImagePoint(dragRect.topLeft(), target);
        const QPointF br = widgetToImagePoint(dragRect.bottomRight(), target);
        const QRect imgRoi(QPoint(int(std::floor(tl.x())), int(std::floor(tl.y()))),
                           QPoint(int(std::ceil(br.x())), int(std::ceil(br.y()))));
        emit roiAutoDetectRequested(imgRoi.normalized());
    }
    update();
}
