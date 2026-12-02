#pragma once

#include <QColor>
#include <QPointF>
#include <QString>
#include <QVector>
#include <QWidget>

#include "multipointtracker.h"

// ============================================================================
// 2D 平面运动轨迹画布控件（TrajectoryCanvasWidget）
// 与“实时位移波形”、“运动路程与方向”同级，单摄像头模式与双摄像头模式均可用：
// - 单摄像头模式：实时绘制目标刚体在 (ΔX, ΔY) 平面内的连续位置轨迹
// - 双摄像头模式：水平平面下绘制真实俯视轨迹 (正视 ΔX, 侧视 ΔZ)，立面下绘制 (ΔX, 均值 ΔY)
// 支持 1:1 等比例网格、自动缩放适配、滚轮缩放、左键拖拽平移与双点击复位。
// ============================================================================
class TrajectoryCanvasWidget : public QWidget
{
    Q_OBJECT
public:
    struct TrailPoint {
        qint64 tsMs = 0;
        double x = 0.0; // 左右位移（右为正）
        double y = 0.0; // 前后或上下位移（前/下为正，与 TargetMotionRecorder 一致）
        double zAlt = 0.0; // 附加第三轴读数（双摄水平模式下为高度 ΔY，单摄下为 0）
        bool hasZAlt = false;
        bool breakBefore = false; // true = 该点前经历丢跟/遮挡断档，渲染为细虚线且不计入实测路程
    };

    explicit TrajectoryCanvasWidget(QWidget *parent = nullptr);

    void setContextInfo(const QString &subtitle, bool unitIsMm, DirectionPlaneMode planeMode,
                        bool isDualCameraMode);
    void appendPosition(qint64 timestampMs, double x, double y, bool unitIsMm,
                        bool alarmed = false, bool hasZAlt = false, double zAlt = 0.0);
    void markGap();
    void clearTrajectory();

    void setAutoFit(bool enable);
    bool autoFit() const { return m_autoFit; }
    void resetView();
    void setShowGrid(bool show);
    void setShowNetVector(bool show);
    void setSmoothCurve(bool enable);
    bool smoothCurve() const { return m_smoothCurve; }

    int pointCount() const { return m_points.size(); }
    const QVector<TrailPoint> &points() const { return m_points; }
    double totalPathLength() const { return m_totalPath; }
    QPointF latestPosition() const { return m_hasLatest ? QPointF(m_latest.x, m_latest.y) : QPointF(); }
    bool hasLatest() const { return m_hasLatest; }

signals:
    void autoFitChanged(bool autoFit);

protected:
    void paintEvent(QPaintEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;

private:
    static double niceGridStep(double rawStep);
    QString formatCoord(double val) const;
    QString formatDistance(double val) const;
    void computeViewTransform(const QRectF &canvasRect, double *scaleOut, QPointF *worldCenterOut) const;

    QString m_subtitle = QStringLiteral("2D 位置轨迹");
    bool m_unitIsMm = false;
    bool m_isDualMode = false;
    DirectionPlaneMode m_planeMode = DirectionPlaneMode::HorizontalPlane;

    QVector<TrailPoint> m_points;
    bool m_hasLatest = false;
    bool m_pendingGap = false;
    TrailPoint m_latest;
    bool m_alarmed = false;
    double m_totalPath = 0.0;

    bool m_autoFit = true;
    bool m_showGrid = true;
    bool m_showNetVector = true;
    bool m_smoothCurve = true;
    double m_manualScale = 2.0; // px per world unit (mm or px)
    QPointF m_manualCenter = QPointF(0.0, 0.0);
    bool m_dragging = false;
    QPointF m_lastDragPos;
};
