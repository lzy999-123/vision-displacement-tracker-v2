#pragma once

#include <QPointF>
#include <QRect>
#include <QVector>
#include <QWidget>

#include "channel.h"

class VideoWidget : public QWidget
{
    Q_OBJECT
public:
    enum class InteractionMode {
        TrackPoints = 0,
        CalibrateTwoPoint = 1,
        CalibrateFourPoint = 2
    };

    explicit VideoWidget(const QString &title, QWidget *parent = nullptr);

    void setResult(const ChannelResult &result);
    void setStatus(const QString &status);
    void setShowTrajectory(bool show) { m_showTrajectory = show; update(); }
    void setShowVectors(bool show) { m_showVectors = show; update(); }
    void setHighlightedPointId(int pointId);
    void setRotate180(bool rotate) { m_rotate180 = rotate; update(); }
    bool rotate180() const { return m_rotate180; }
    void setInteractionMode(InteractionMode mode);
    InteractionMode interactionMode() const { return m_mode; }
    void clear();
    void setMonitoringUnavailable(const QString &reason);

signals:
    void pointAddRequested(const QPointF &imgPos, bool asReference);
    void roiAutoDetectRequested(const QRect &imgRoi);
    void autoDetectRequested();
    void pointRemoveRequested(int pointId);
    void pointToggleRefRequested(int pointId);
    void clearLostPointsRequested();
    void clearAllPointsRequested();
    void twoPointCalibPicked(const QPointF &p1, const QPointF &p2);
    void fourPointCalibPicked(const QVector<QPointF> &quad);
    void calibrationCancelled();
    void framePresented(quint64 seq);

protected:
    void paintEvent(QPaintEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void leaveEvent(QEvent *event) override;
    void focusOutEvent(QFocusEvent *event) override;

private:
    QRectF imageRect() const;
    QPointF widgetToImagePoint(const QPointF &pos, const QRectF &target) const;
    QPointF imageToWidgetPoint(const QPointF &imgPt, const QRectF &target) const;
    int hitTestPoint(const QPointF &widgetPos, const QRectF &target) const;

    QString m_title;
    QString m_status;
    ChannelResult m_result;
    InteractionMode m_mode = InteractionMode::TrackPoints;
    bool m_showTrajectory = true;
    bool m_showVectors = false;
    int m_highlightedPointId = -1;
    int m_hoveredPointId = -1;
    bool m_rotate180 = false;
    bool m_dragging = false;
    QPointF m_dragStart;
    QPointF m_dragCurrent;
    QVector<QPointF> m_calibPicks;
    quint64 m_lastPaintedSeq = 0;
    bool m_monitoringAvailable = false;
    QString m_unavailableReason;
};
