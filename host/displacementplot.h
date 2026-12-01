#pragma once

#include <QColor>
#include <QHash>
#include <QRectF>
#include <QString>
#include <QStringList>
#include <QVector>
#include <QWidget>

#include <algorithm>
#include <deque>

class DisplacementPlotWidget : public QWidget
{
    Q_OBJECT
public:
    enum class Metric {
        Magnitude = 0,  // 总位移 |ΔP|
        DeltaX = 1,     // 水平位移 ΔX
        DeltaY = 2,     // 垂直位移 ΔY
        PathLength = 3, // 累计运动路程 S
        DeltaZ = 4      // 深度位移 ΔZ（双摄像头正交侧视分量）
    };

    explicit DisplacementPlotWidget(QWidget *parent = nullptr);

    void appendSample(const QString &seriesKey, const QString &displayName, const QColor &color,
                      qint64 timestampMs, double dx, double dy, double mag,
                      bool alarmed = false, double pathLen = 0.0, bool triggerUpdate = true,
                      double dz = 0.0);
    void setSeriesActive(const QString &seriesKey, bool active, bool triggerUpdate = true);
    void removeSeries(const QString &seriesKey);
    void removeSeriesPrefix(const QString &prefix);
    void clearAll();
    void requestRepaint();

    void setMetric(Metric metric) { if (m_metric == metric) return; m_metric = metric; update(); }
    void setWindowSeconds(int seconds) { const int s = std::clamp(seconds, 5, 120); if (m_windowSec == s) return; m_windowSec = s; update(); }
    void setAlarmEnabled(bool enabled) { if (m_alarmEnabled == enabled) return; m_alarmEnabled = enabled; update(); }
    void setAlarmThreshold(double threshold) { if (std::abs(m_alarmThreshold - threshold) < 1e-9) return; m_alarmThreshold = threshold; update(); }
    void setUnitLabel(const QString &unit) { if (m_unitLabel == unit) return; m_unitLabel = unit; update(); }
    void setHideLostSeries(bool hide);
    bool hideLostSeries() const { return m_hideLostSeries; }
    void setHighlightedSeries(const QString &seriesKey);
    QString highlightedSeries() const { return m_highlightedKey; }

signals:
    void seriesClicked(const QString &seriesKey);

protected:
    void paintEvent(QPaintEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void leaveEvent(QEvent *event) override;

private:
    struct Sample {
        qint64 tsMs = 0;
        double dx = 0.0;
        double dy = 0.0;
        double mag = 0.0;
        double pathLen = 0.0;
        double dz = 0.0;
    };
    struct Series {
        QString name;
        QColor color;
        bool active = true;
        bool alarmed = false;
        std::deque<Sample> samples;
    };
    struct LegendHitBox {
        QRectF rect;
        QString key;
    };

    double valueFor(const Sample &s) const;
    bool isSeriesVisible(const QString &key, const Series &s) const;
    QString hitTestLegend(const QPointF &pos) const;

    QHash<QString, Series> m_series;
    QStringList m_order;
    Metric m_metric = Metric::Magnitude;
    int m_windowSec = 20;
    bool m_alarmEnabled = false;
    double m_alarmThreshold = 200.0;
    QString m_unitLabel = QStringLiteral("px");
    qint64 m_latestTsMs = 0;

    bool m_hideLostSeries = true;
    QString m_highlightedKey;
    QString m_hoveredLegendKey;
    QVector<LegendHitBox> m_legendHitBoxes;
    QRectF m_legendArea;
    QRectF m_lastPlotRect;
    int m_legendScrollOffset = 0;
    int m_maxLegendScroll = 0;
};
