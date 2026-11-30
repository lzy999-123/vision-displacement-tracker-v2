#pragma once

#include <QColor>
#include <QHash>
#include <QString>
#include <QVector>
#include <QWidget>

#include <deque>

class DisplacementPlotWidget : public QWidget
{
    Q_OBJECT
public:
    enum class Metric {
        Magnitude = 0, // 总位移 |ΔP|
        DeltaX = 1,    // 水平位移 ΔX
        DeltaY = 2     // 垂直位移 ΔY
    };

    explicit DisplacementPlotWidget(QWidget *parent = nullptr);

    void appendSample(const QString &seriesKey, const QString &displayName, const QColor &color,
                      qint64 timestampMs, double dx, double dy, double mag);
    void removeSeriesPrefix(const QString &prefix);
    void clearAll();

    void setMetric(Metric metric) { m_metric = metric; update(); }
    void setWindowSeconds(int seconds) { m_windowSec = std::clamp(seconds, 5, 120); update(); }
    void setAlarmThreshold(double threshold) { m_alarmThreshold = threshold; update(); }
    void setUnitLabel(const QString &unit) { m_unitLabel = unit; update(); }

protected:
    void paintEvent(QPaintEvent *event) override;

private:
    struct Sample {
        qint64 tsMs = 0;
        double dx = 0.0;
        double dy = 0.0;
        double mag = 0.0;
    };
    struct Series {
        QString name;
        QColor color;
        std::deque<Sample> samples;
    };

    double valueFor(const Sample &s) const;

    QHash<QString, Series> m_series;
    QStringList m_order;
    Metric m_metric = Metric::Magnitude;
    int m_windowSec = 20;
    double m_alarmThreshold = 5.0;
    QString m_unitLabel = QStringLiteral("px");
    qint64 m_latestTsMs = 0;
};
