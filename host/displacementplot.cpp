#include "displacementplot.h"

#include <QPainter>
#include <QPainterPath>

#include <algorithm>
#include <cmath>

DisplacementPlotWidget::DisplacementPlotWidget(QWidget *parent)
    : QWidget(parent)
{
    setMinimumHeight(180);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}

void DisplacementPlotWidget::appendSample(const QString &seriesKey, const QString &displayName,
                                          const QColor &color, qint64 timestampMs,
                                          double dx, double dy, double mag)
{
    if (!m_series.contains(seriesKey)) {
        m_order.append(seriesKey);
        m_series.insert(seriesKey, Series{displayName, color, {}});
    }
    auto &s = m_series[seriesKey];
    s.name = displayName;
    s.color = color;
    s.samples.push_back(Sample{timestampMs, dx, dy, mag});
    m_latestTsMs = std::max(m_latestTsMs, timestampMs);

    const qint64 keepAfter = m_latestTsMs - 125000;
    while (!s.samples.empty() && s.samples.front().tsMs < keepAfter)
        s.samples.pop_front();
    update();
}

void DisplacementPlotWidget::removeSeriesPrefix(const QString &prefix)
{
    for (int i = m_order.size() - 1; i >= 0; --i) {
        if (m_order[i].startsWith(prefix)) {
            m_series.remove(m_order[i]);
            m_order.removeAt(i);
        }
    }
    update();
}

void DisplacementPlotWidget::clearAll()
{
    m_series.clear();
    m_order.clear();
    m_latestTsMs = 0;
    update();
}

double DisplacementPlotWidget::valueFor(const Sample &s) const
{
    if (m_metric == Metric::DeltaX) return s.dx;
    if (m_metric == Metric::DeltaY) return s.dy;
    return s.mag;
}

void DisplacementPlotWidget::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.fillRect(rect(), QColor(QStringLiteral("#0f172a")));

    const QRectF plotRect = rect().adjusted(52, 28, -16, -24);
    if (plotRect.width() < 40 || plotRect.height() < 40)
        return;

    const qint64 winMs = qint64(m_windowSec) * 1000;
    const qint64 tEnd = m_latestTsMs;
    const qint64 tStart = tEnd - winMs;

    double yMin = (m_metric == Metric::Magnitude) ? 0.0 : -1.0;
    double yMax = std::max(1.0, m_alarmThreshold * 1.2);

    for (const QString &key : m_order) {
        const auto &s = m_series[key];
        for (const auto &pt : s.samples) {
            if (pt.tsMs < tStart) continue;
            const double v = valueFor(pt);
            if (m_metric == Metric::Magnitude)
                yMax = std::max(yMax, v * 1.15);
            else {
                yMin = std::min(yMin, v * 1.15);
                yMax = std::max(yMax, v * 1.15);
            }
        }
    }
    if (m_metric != Metric::Magnitude) {
        const double absMax = std::max({std::abs(yMin), std::abs(yMax), m_alarmThreshold * 1.15, 1.0});
        yMin = -absMax;
        yMax = absMax;
    }

    // 网格与坐标轴
    p.setPen(QPen(QColor(QStringLiteral("#1e293b")), 1.0));
    constexpr int kRows = 4;
    QFont af = p.font();
    af.setPointSize(8);
    p.setFont(af);
    for (int i = 0; i <= kRows; ++i) {
        const double frac = double(i) / double(kRows);
        const double y = plotRect.bottom() - frac * plotRect.height();
        p.setPen(QPen(QColor(QStringLiteral("#1e293b")), 1.0));
        p.drawLine(QPointF(plotRect.left(), y), QPointF(plotRect.right(), y));
        const double val = yMin + frac * (yMax - yMin);
        p.setPen(QColor(QStringLiteral("#94a3b8")));
        p.drawText(QRectF(4, y - 8, 44, 16), Qt::AlignRight | Qt::AlignVCenter, QString::number(val, 'f', 1));
    }

    for (int i = 0; i <= 4; ++i) {
        const double frac = double(i) / 4.0;
        const double x = plotRect.left() + frac * plotRect.width();
        p.setPen(QPen(QColor(QStringLiteral("#1e293b")), 1.0));
        p.drawLine(QPointF(x, plotRect.top()), QPointF(x, plotRect.bottom()));
        const int secLabel = -int(std::round((1.0 - frac) * m_windowSec));
        p.setPen(QColor(QStringLiteral("#94a3b8")));
        p.drawText(QRectF(x - 20, plotRect.bottom() + 4, 40, 16), Qt::AlignCenter,
                   secLabel == 0 ? QStringLiteral("0s") : QStringLiteral("%1s").arg(secLabel));
    }

    p.setPen(QPen(QColor(QStringLiteral("#334155")), 1.0));
    p.drawRect(plotRect);

    auto mapY = [&](double val) {
        const double norm = (val - yMin) / std::max(1e-9, yMax - yMin);
        return plotRect.bottom() - std::clamp(norm, 0.0, 1.0) * plotRect.height();
    };

    // 报警阈值线
    auto drawThreshLine = [&](double thr) {
        if (thr < yMin || thr > yMax) return;
        const double ty = mapY(thr);
        p.setPen(QPen(QColor(239, 68, 68, 175), 1.2, Qt::DashLine));
        p.drawLine(QPointF(plotRect.left(), ty), QPointF(plotRect.right(), ty));
    };
    drawThreshLine(m_alarmThreshold);
    if (m_metric != Metric::Magnitude)
        drawThreshLine(-m_alarmThreshold);

    // 各测点曲线
    p.save();
    p.setClipRect(plotRect);
    int legendX = int(plotRect.left()) + 4;
    for (const QString &key : m_order) {
        const auto &s = m_series[key];
        QPainterPath path;
        bool started = false;
        qint64 prevTs = -1;
        double lastVal = 0.0;
        for (const auto &pt : s.samples) {
            if (pt.tsMs < tStart) continue;
            const double x = plotRect.left() + double(pt.tsMs - tStart) / double(winMs) * plotRect.width();
            lastVal = valueFor(pt);
            const double y = mapY(lastVal);
            if (!started || (prevTs >= 0 && pt.tsMs - prevTs > 1200)) {
                path.moveTo(x, y);
                started = true;
            } else {
                path.lineTo(x, y);
            }
            prevTs = pt.tsMs;
        }
        if (started) {
            p.setPen(QPen(s.color, 1.8));
            p.setBrush(Qt::NoBrush);
            p.drawPath(path);
        }
    }
    p.restore();

    // 顶部图例与单位
    p.setPen(QColor(QStringLiteral("#cbd5e1")));
    const QString title = QStringLiteral("实时位移波形 (%1)").arg(m_unitLabel);
    p.drawText(QRectF(8, 4, 150, 20), Qt::AlignVCenter | Qt::AlignLeft, title);
    legendX = 160;
    for (const QString &key : m_order) {
        const auto &s = m_series[key];
        if (s.samples.empty()) continue;
        const double latest = valueFor(s.samples.back());
        const QString item = QStringLiteral("%1:%2").arg(s.name).arg(latest, 0, 'f', 2);
        const int w = p.fontMetrics().horizontalAdvance(item) + 18;
        if (legendX + w > width() - 10) break;
        p.setPen(s.color);
        p.drawText(QRectF(legendX, 4, w, 20), Qt::AlignVCenter | Qt::AlignLeft, item);
        legendX += w;
    }
}
