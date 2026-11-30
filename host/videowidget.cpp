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
    setMinimumSize(280, 210);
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

        // 绘制所有监测点
        for (const auto &pt : m_result.points) {
            const QPointF baseW = imageToWidgetPoint(pt.baselinePosPx, target);
            const QPointF currW = imageToWidgetPoint(pt.rawPosPx, target);
            const QColor c = !pt.valid ? QColor(QStringLiteral("#94a3b8"))
                                       : (pt.alarmed ? QColor(QStringLiteral("#ef4444")) : pt.color);

            // 1. 轨迹
            if (m_showTrajectory && pt.trajectoryPx.size() >= 2) {
                QPainterPath path;
                path.moveTo(imageToWidgetPoint(pt.trajectoryPx.first(), target));
                for (int i = 1; i < pt.trajectoryPx.size(); ++i)
                    path.lineTo(imageToWidgetPoint(pt.trajectoryPx[i], target));
                QColor trailC = c;
                trailC.setAlpha(155);
                p.setPen(QPen(trailC, 1.8));
                p.setBrush(Qt::NoBrush);
                p.drawPath(path);
            }

            // 2. 基准点十字 + 位移矢量连线
            p.setPen(QPen(QColor(255, 255, 255, 130), 1.0, Qt::DotLine));
            p.drawLine(QPointF(baseW.x() - 5, baseW.y()), QPointF(baseW.x() + 5, baseW.y()));
            p.drawLine(QPointF(baseW.x(), baseW.y() - 5), QPointF(baseW.x(), baseW.y() + 5));

            if (m_showVectors && pt.valid && !pt.isReference) {
                p.setPen(QPen(c, 1.8, Qt::DashLine));
                p.drawLine(baseW, currW);
            }

            // 3. 当前十字准星与光环
            p.setPen(QPen(c, 2.0));
            p.setBrush(pt.isReference ? QColor(56, 189, 248, 50) : Qt::NoBrush);
            if (pt.isReference) {
                p.drawRect(QRectF(currW.x() - 8, currW.y() - 8, 16, 16));
            } else {
                p.drawEllipse(currW, 8.0, 8.0);
            }
            p.drawLine(QPointF(currW.x() - 12, currW.y()), QPointF(currW.x() - 4, currW.y()));
            p.drawLine(QPointF(currW.x() + 4, currW.y()), QPointF(currW.x() + 12, currW.y()));
            p.drawLine(QPointF(currW.x(), currW.y() - 12), QPointF(currW.x(), currW.y() - 4));
            p.drawLine(QPointF(currW.x(), currW.y() + 4), QPointF(currW.x(), currW.y() + 12));

            // 4. 标签文字
            QString tag = pt.label;
            if (!pt.valid) {
                tag += QStringLiteral(" 丢失");
            } else if (!pt.isReference) {
                const QString unit = pt.unitIsMm ? QStringLiteral("mm") : QStringLiteral("px");
                tag += QStringLiteral(" %1%2").arg(pt.displacement, 0, 'f', pt.unitIsMm ? 2 : 1).arg(unit);
            }
            QFont f = p.font();
            f.setPointSize(8);
            f.setBold(true);
            p.setFont(f);
            const QFontMetrics fm(f);
            const QRect textBox = fm.boundingRect(tag).adjusted(-4, -2, 4, 2);
            QPointF labelPos(currW.x() + 11, currW.y() - 6);
            if (labelPos.x() + textBox.width() > target.right())
                labelPos.setX(currW.x() - textBox.width() - 12);
            if (labelPos.y() - textBox.height() < target.top())
                labelPos.setY(currW.y() + textBox.height() + 6);
            QRectF bgRect(labelPos.x(), labelPos.y() - textBox.height() + 3, textBox.width(), textBox.height());
            p.fillRect(bgRect, QColor(15, 23, 42, 200));
            p.setPen(c);
            p.drawText(bgRect, Qt::AlignCenter, tag);
        }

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

    // 左上角 HUD 胶囊
    QString hud = QStringLiteral("%1").arg(m_title);
    if (!m_result.image.isNull()) {
        hud += QStringLiteral(" | %1×%2 | %3 fps | %4 ms")
                   .arg(m_result.image.width())
                   .arg(m_result.image.height())
                   .arg(m_result.fps, 0, 'f', 1)
                   .arg(m_result.processMs, 0, 'f', 1);
        if (m_result.unitIsMm) hud += QStringLiteral(" | mm已标定");
        if (m_result.refActive) hud += QStringLiteral(" | REF防抖");
    } else if (!m_status.isEmpty()) {
        hud += QStringLiteral(" | ") + m_status;
    }

    QFont hf = p.font();
    hf.setPointSize(8);
    p.setFont(hf);
    const QFontMetrics fm(hf);
    const QRect hudRect = fm.boundingRect(hud).adjusted(-8, -4, 8, 4);
    p.fillRect(QRect(8, 8, hudRect.width(), hudRect.height()), QColor(15, 23, 42, 195));
    p.setPen(m_result.hasAlarm ? QColor(QStringLiteral("#f87171")) : QColor(QStringLiteral("#e2e8f0")));
    p.drawText(QRect(8, 8, hudRect.width(), hudRect.height()), Qt::AlignCenter, hud);
}

void VideoWidget::mousePressEvent(QMouseEvent *event)
{
    const QRectF target = imageRect();
    if (target.isEmpty() || m_result.image.isNull())
        return;

    if (event->button() == Qt::RightButton) {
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
        } else if (!m_result.points.isEmpty()) {
            QAction *actClear = menu.addAction(QStringLiteral("清空本路全部监测点"));
            if (menu.exec(event->globalPosition().toPoint()) == actClear)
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
