#include "displacementplot.h"

#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>

DisplacementPlotWidget::DisplacementPlotWidget(QWidget *parent)
    : QWidget(parent)
{
    setMinimumHeight(135);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setMouseTracking(true);
}

void DisplacementPlotWidget::appendSample(const QString &seriesKey, const QString &displayName,
                                          const QColor &color, qint64 timestampMs,
                                          double dx, double dy, double mag,
                                          bool alarmed, double pathLen, bool triggerUpdate,
                                          double dz)
{
    if (!m_series.contains(seriesKey)) {
        m_order.append(seriesKey);
        m_series.insert(seriesKey, Series{displayName, color, true, alarmed, {}});
    }
    auto &s = m_series[seriesKey];
    s.name = displayName;
    s.color = color;
    s.active = true;
    s.alarmed = alarmed;
    s.samples.push_back(Sample{timestampMs, dx, dy, mag, pathLen, dz});
    m_latestTsMs = std::max(m_latestTsMs, timestampMs);

    const qint64 keepAfter = m_latestTsMs - 125000;
    while (!s.samples.empty() && s.samples.front().tsMs < keepAfter)
        s.samples.pop_front();
    if (triggerUpdate)
        update();
}

void DisplacementPlotWidget::setSeriesActive(const QString &seriesKey, bool active, bool triggerUpdate)
{
    auto it = m_series.find(seriesKey);
    if (it == m_series.end())
        return;
    bool changed = (it->active != active);
    it->active = active;
    if (!active && it->alarmed) {
        it->alarmed = false;
        changed = true;
    }
    if (changed && triggerUpdate)
        update();
}

void DisplacementPlotWidget::requestRepaint()
{
    update();
}

void DisplacementPlotWidget::removeSeries(const QString &seriesKey)
{
    if (!m_series.contains(seriesKey))
        return;
    m_series.remove(seriesKey);
    m_order.removeAll(seriesKey);
    if (m_highlightedKey == seriesKey)
        m_highlightedKey.clear();
    if (m_hoveredLegendKey == seriesKey)
        m_hoveredLegendKey.clear();
    update();
}

void DisplacementPlotWidget::removeSeriesPrefix(const QString &prefix)
{
    bool changed = false;
    for (int i = m_order.size() - 1; i >= 0; --i) {
        if (m_order[i].startsWith(prefix)) {
            if (m_highlightedKey == m_order[i])
                m_highlightedKey.clear();
            if (m_hoveredLegendKey == m_order[i])
                m_hoveredLegendKey.clear();
            m_series.remove(m_order[i]);
            m_order.removeAt(i);
            changed = true;
        }
    }
    if (changed)
        update();
}

void DisplacementPlotWidget::clearAll()
{
    m_series.clear();
    m_order.clear();
    m_latestTsMs = 0;
    m_highlightedKey.clear();
    m_hoveredLegendKey.clear();
    m_legendScrollOffset = 0;
    update();
}

void DisplacementPlotWidget::setHideLostSeries(bool hide)
{
    if (m_hideLostSeries == hide)
        return;
    m_hideLostSeries = hide;
    m_legendScrollOffset = 0;
    update();
}

void DisplacementPlotWidget::setHighlightedSeries(const QString &seriesKey)
{
    if (m_highlightedKey == seriesKey)
        return;
    m_highlightedKey = seriesKey;
    update();
}

double DisplacementPlotWidget::valueFor(const Sample &s) const
{
    if (m_metric == Metric::DeltaX) return s.dx;
    if (m_metric == Metric::DeltaY) return s.dy;
    if (m_metric == Metric::DeltaZ) return s.dz;
    if (m_metric == Metric::PathLength) return s.pathLen;
    return s.mag;
}

bool DisplacementPlotWidget::isSeriesVisible(const QString &key, const Series &s) const
{
    if (s.samples.empty())
        return false;
    if (!m_hideLostSeries || s.active)
        return true;
    return !m_highlightedKey.isEmpty() && key == m_highlightedKey;
}

QString DisplacementPlotWidget::hitTestLegend(const QPointF &pos) const
{
    for (const auto &box : m_legendHitBoxes) {
        if (box.rect.contains(pos))
            return box.key;
    }
    return QString();
}

void DisplacementPlotWidget::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.fillRect(rect(), QColor(QStringLiteral("#0f172a")));

    m_legendHitBoxes.clear();
    m_legendArea = QRectF();
    m_maxLegendScroll = 0;

    QStringList visibleKeys;
    int hiddenLostCount = 0;
    for (const QString &key : m_order) {
        const auto &s = m_series[key];
        if (s.samples.empty())
            continue;
        if (isSeriesVisible(key, s))
            visibleKeys.append(key);
        else if (!s.active)
            ++hiddenLostCount;
    }

    const bool hasActiveHighlight = !m_highlightedKey.isEmpty() && visibleKeys.contains(m_highlightedKey);

    QFont titleFont = p.font();
    titleFont.setPointSize(8);
    titleFont.setBold(true);
    QFont itemFont = p.font();
    itemFont.setPointSize(8);
    itemFont.setBold(false);
    const QFontMetrics itemFm(itemFont);

    // 决定图例布局：宽屏使用右侧侧边栏（自动 1~2 列 + 滚轮兜底），窄屏使用顶部自动换行多行图例
    const bool useSideLegend = (width() >= 420 && !visibleKeys.isEmpty());
    const int kLegendRowH = 22;
    const int kHeaderH = 26;
    int sideLegendWidth = 0;
    int sideCols = 1;
    int topLegendExtraH = 0;

    // 预计算窄屏顶部多行图例的行数与命中区域
    struct TopLegendItem {
        QString key;
        QString label;
        QString valText;
        QRectF rect;
    };
    QVector<TopLegendItem> topItems;

    if (useSideLegend) {
        const int availRows = std::max(1, (height() - kHeaderH - 12) / kLegendRowH);
        const int singleColW = 148;
        const int twoColW = 264;
        if (visibleKeys.size() > availRows && width() - twoColW >= 320) {
            sideCols = 2;
            sideLegendWidth = twoColW;
        } else {
            sideCols = 1;
            sideLegendWidth = singleColW;
        }
    } else if (!visibleKeys.isEmpty()) {
        double curX = 10.0;
        double curY = double(kHeaderH);
        const double maxX = width() - 10.0;
        const double rowH = 19.0;
        for (const QString &key : visibleKeys) {
            const auto &s = m_series[key];
            const double latest = valueFor(s.samples.back());
            const QString valText = s.active ? QString::number(latest, 'f', 1) : QStringLiteral("丢失");
            const QString full = QStringLiteral("%1 %2").arg(s.name, valText);
            const double w = itemFm.horizontalAdvance(full) + 22.0;
            if (curX > 10.0 && curX + w > maxX) {
                curX = 10.0;
                curY += rowH + 3.0;
            }
            topItems.append(TopLegendItem{key, s.name, valText, QRectF(curX, curY, w, rowH)});
            curX += w + 6.0;
        }
        topLegendExtraH = int(curY - kHeaderH + rowH + 6.0);
    }

    const QRectF plotRect = rect().adjusted(
        52,
        kHeaderH + topLegendExtraH,
        useSideLegend ? -(sideLegendWidth + 14) : -16,
        -24);
    m_lastPlotRect = plotRect;

    // 顶部标题与状态提示
    p.setFont(titleFont);
    p.setPen(QColor(QStringLiteral("#e2e8f0")));
    QString title = QStringLiteral("实时位移波形 (%1)").arg(m_unitLabel);
    if (hiddenLostCount > 0)
        title += QStringLiteral("  · 已隐藏 %1 条丢失曲线").arg(hiddenLostCount);
    const double titleRight = useSideLegend ? (width() - sideLegendWidth - 10.0) : (width() - 10.0);
    p.drawText(QRectF(10, 4, std::max(120.0, titleRight - 10.0), 18), Qt::AlignVCenter | Qt::AlignLeft, title);

    if (plotRect.width() < 40 || plotRect.height() < 40)
        return;

    const qint64 winMs = qint64(m_windowSec) * 1000;
    const qint64 tEnd = m_latestTsMs;
    const qint64 tStart = tEnd - winMs;

    const bool nonNegativeMetric = (m_metric == Metric::Magnitude || m_metric == Metric::PathLength);
    double yMin = nonNegativeMetric ? 0.0 : -1.0;
    const double alarmFloor = m_alarmEnabled ? (m_alarmThreshold * 1.2) : 10.0;
    double yMax = std::max(1.0, alarmFloor);

    for (const QString &key : visibleKeys) {
        const auto &s = m_series[key];
        for (const auto &pt : s.samples) {
            if (pt.tsMs < tStart) continue;
            const double v = valueFor(pt);
            if (nonNegativeMetric) {
                yMax = std::max(yMax, v * 1.15);
            } else {
                yMin = std::min(yMin, v * 1.15);
                yMax = std::max(yMax, v * 1.15);
            }
        }
    }
    if (!nonNegativeMetric) {
        const double absMax = std::max({std::abs(yMin), std::abs(yMax), m_alarmEnabled ? (m_alarmThreshold * 1.15) : 10.0, 1.0});
        yMin = -absMax;
        yMax = absMax;
    }

    // 网格与坐标轴
    constexpr int kRows = 4;
    QFont af = p.font();
    af.setPointSize(8);
    af.setBold(false);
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

    // 报警阈值线（仅开启超限报警且为位移分量时绘制）
    if (m_alarmEnabled && m_metric != Metric::PathLength) {
        auto drawThreshLine = [&](double thr) {
            if (thr < yMin || thr > yMax) return;
            const double ty = mapY(thr);
            p.setPen(QPen(QColor(239, 68, 68, 155), 1.1, Qt::DashLine));
            p.drawLine(QPointF(plotRect.left(), ty), QPointF(plotRect.right(), ty));
        };
        drawThreshLine(m_alarmThreshold);
        if (!nonNegativeMetric)
            drawThreshLine(-m_alarmThreshold);
    }

    // 辅助函数：绘制单条曲线（非高亮先画，高亮曲线最后置顶绘制）
    auto drawSingleSeries = [&](const QString &key, bool isHighlighted) {
        const auto &s = m_series[key];
        QPainterPath path;
        bool started = false;
        qint64 prevTs = -1;
        QPointF lastPt;
        double lastVal = 0.0;
        for (const auto &pt : s.samples) {
            if (pt.tsMs < tStart) continue;
            const double x = plotRect.left() + double(pt.tsMs - tStart) / double(winMs) * plotRect.width();
            lastVal = valueFor(pt);
            const double y = mapY(lastVal);
            lastPt = QPointF(x, y);
            if (!started || (prevTs >= 0 && pt.tsMs - prevTs > 1200)) {
                path.moveTo(x, y);
                started = true;
            } else {
                path.lineTo(x, y);
            }
            prevTs = pt.tsMs;
        }
        if (!started)
            return;

        p.setBrush(Qt::NoBrush);
        QColor stroke = s.color;
        Qt::PenStyle style = s.active ? Qt::SolidLine : Qt::DashLine;

        if (isHighlighted) {
            QColor glow = stroke;
            glow.setAlpha(65);
            p.setPen(QPen(glow, 6.0, style, Qt::RoundCap, Qt::RoundJoin));
            p.drawPath(path);

            stroke.setAlpha(s.active ? 255 : 210);
            p.setPen(QPen(stroke, 2.6, style, Qt::RoundCap, Qt::RoundJoin));
            p.drawPath(path);

            // 高亮曲线末端指示点 + 实时数值气泡
            p.setPen(QPen(QColor(255, 255, 255, 235), 1.4));
            p.setBrush(stroke);
            p.drawEllipse(lastPt, 3.8, 3.8);

            QFont bf = p.font();
            bf.setPointSize(8);
            bf.setBold(true);
            p.setFont(bf);
            const QFontMetrics bfm(bf);
            const QString badge = QStringLiteral("%1: %2 %3%4")
                                      .arg(s.name)
                                      .arg(lastVal, 0, 'f', 2)
                                      .arg(m_unitLabel)
                                      .arg(s.active ? QString() : QStringLiteral(" (丢失)"));
            const double bw = bfm.horizontalAdvance(badge) + 12.0;
            const double bh = 18.0;
            double bx = lastPt.x() - bw - 8.0;
            if (bx < plotRect.left() + 4.0)
                bx = std::min(plotRect.right() - bw - 4.0, lastPt.x() + 8.0);
            double by = std::clamp(lastPt.y() - bh * 0.5, plotRect.top() + 4.0, plotRect.bottom() - bh - 4.0);
            const QRectF badgeRect(bx, by, bw, bh);
            p.setPen(QPen(stroke, 1.1));
            p.setBrush(QColor(15, 23, 42, 230));
            p.drawRoundedRect(badgeRect, 3.0, 3.0);
            p.setPen(QColor(QStringLiteral("#f8fafc")));
            p.drawText(badgeRect, Qt::AlignCenter, badge);
        } else {
            const int alpha = hasActiveHighlight ? 55 : (s.active ? 225 : 115);
            const double width = hasActiveHighlight ? 1.1 : (s.active ? 1.8 : 1.3);
            stroke.setAlpha(alpha);
            p.setPen(QPen(stroke, width, style, Qt::RoundCap, Qt::RoundJoin));
            p.drawPath(path);
        }
    };

    p.save();
    p.setClipRect(plotRect);
    for (const QString &key : visibleKeys) {
        if (hasActiveHighlight && key == m_highlightedKey)
            continue;
        drawSingleSeries(key, false);
    }
    if (hasActiveHighlight)
        drawSingleSeries(m_highlightedKey, true);
    p.restore();

    // 无可见曲线时的占位提示
    if (visibleKeys.isEmpty()) {
        p.setFont(af);
        p.setPen(QColor(QStringLiteral("#64748b")));
        const QString emptyMsg = (hiddenLostCount > 0)
            ? QStringLiteral("当前 %1 个测点均处于丢失状态（可勾选“显示丢失曲线”或清理丢失点）").arg(hiddenLostCount)
            : QStringLiteral("点击视频画面添加监测点后显示实时位移波形");
        p.drawText(plotRect.adjusted(12, 12, -12, -12), Qt::AlignCenter | Qt::TextWordWrap, emptyMsg);
        return;
    }

    // 绘制图例（右侧侧边栏或窄屏顶部多行，完整展示不截断，支持点击高亮）
    if (useSideLegend) {
        const QRectF sidePanel(width() - sideLegendWidth - 6.0, 6.0, sideLegendWidth, height() - 12.0);
        m_legendArea = sidePanel;

        p.setPen(QPen(QColor(QStringLiteral("#1e293b")), 1.0));
        p.setBrush(QColor(15, 23, 42, 240));
        p.drawRoundedRect(sidePanel, 4.0, 4.0);

        // 图例栏标题
        p.setFont(titleFont);
        p.setPen(QColor(QStringLiteral("#94a3b8")));
        const QString legendTitle = hasActiveHighlight
            ? QStringLiteral("图例 (点击取消高亮)")
            : QStringLiteral("图例 (%1)").arg(visibleKeys.size());
        p.drawText(QRectF(sidePanel.left() + 8.0, sidePanel.top() + 3.0, sidePanel.width() - 16.0, 18.0),
                   Qt::AlignVCenter | Qt::AlignLeft, legendTitle);

        const QRectF listRect = sidePanel.adjusted(4.0, 22.0, -4.0, -4.0);
        const int totalRows = (visibleKeys.size() + sideCols - 1) / sideCols;
        const int contentH = totalRows * kLegendRowH;
        m_maxLegendScroll = std::max(0, contentH - int(listRect.height()));
        m_legendScrollOffset = std::clamp(m_legendScrollOffset, 0, m_maxLegendScroll);

        const double colW = listRect.width() / double(sideCols);
        p.save();
        p.setClipRect(listRect);
        for (int idx = 0; idx < visibleKeys.size(); ++idx) {
            const QString &key = visibleKeys[idx];
            const auto &s = m_series[key];
            const int row = idx / sideCols;
            const int col = idx % sideCols;
            const QRectF itemRect(listRect.left() + col * colW + 2.0,
                                  listRect.top() + row * kLegendRowH - m_legendScrollOffset + 1.0,
                                  colW - 4.0,
                                  kLegendRowH - 2.0);
            if (itemRect.bottom() < listRect.top() || itemRect.top() > listRect.bottom())
                continue;

            m_legendHitBoxes.append(LegendHitBox{itemRect, key});

            const bool isHl = (hasActiveHighlight && key == m_highlightedKey);
            const bool isHover = (key == m_hoveredLegendKey);
            const double dim = (hasActiveHighlight && !isHl) ? 0.45 : 1.0;

            if (isHl) {
                QColor fill = s.color;
                fill.setAlpha(45);
                p.setPen(QPen(s.color, 1.2));
                p.setBrush(fill);
                p.drawRoundedRect(itemRect, 3.0, 3.0);
            } else if (isHover) {
                p.setPen(Qt::NoPen);
                p.setBrush(QColor(30, 41, 59, 190));
                p.drawRoundedRect(itemRect, 3.0, 3.0);
            }

            // 颜色块（报警点外加细红框）
            QColor sw = s.color;
            sw.setAlpha(int(std::round((s.active ? 255.0 : 120.0) * dim)));
            const QRectF swatch(itemRect.left() + 5.0, itemRect.center().y() - 4.0, 8.0, 8.0);
            p.setPen(s.alarmed ? QPen(QColor(239, 68, 68, 235), 1.3) : Qt::NoPen);
            p.setBrush(sw);
            p.drawRoundedRect(swatch, 2.0, 2.0);

            // 名称与当前值
            QFont f = itemFont;
            f.setBold(isHl);
            p.setFont(f);
            QColor nameColor = s.active ? QColor(QStringLiteral("#e2e8f0")) : QColor(QStringLiteral("#94a3b8"));
            nameColor.setAlpha(int(std::round(255.0 * dim)));
            p.setPen(nameColor);

            const double latest = valueFor(s.samples.back());
            const QString valStr = s.active ? QString::number(latest, 'f', 1) : QStringLiteral("丢失");
            const double valW = (sideCols == 1) ? 46.0 : 38.0;
            const QRectF nameRect(swatch.right() + 5.0, itemRect.top(), itemRect.width() - valW - 18.0, itemRect.height());
            const QRectF valRect(itemRect.right() - valW - 4.0, itemRect.top(), valW, itemRect.height());

            p.drawText(nameRect, Qt::AlignVCenter | Qt::AlignLeft, s.name);

            QColor valColor = s.alarmed ? QColor(QStringLiteral("#f87171"))
                                        : (s.active ? s.color : QColor(QStringLiteral("#64748b")));
            valColor.setAlpha(int(std::round(255.0 * dim)));
            p.setPen(valColor);
            p.drawText(valRect, Qt::AlignVCenter | Qt::AlignRight, valStr);
        }
        p.restore();

        // 若内容超出高度，在右侧绘极细滚动条提示
        if (m_maxLegendScroll > 0) {
            const double trackH = listRect.height();
            const double thumbH = std::max(18.0, trackH * trackH / double(contentH));
            const double thumbY = listRect.top() + (trackH - thumbH) * double(m_legendScrollOffset) / double(m_maxLegendScroll);
            p.setPen(Qt::NoPen);
            p.setBrush(QColor(100, 116, 139, 140));
            p.drawRoundedRect(QRectF(sidePanel.right() - 4.0, thumbY, 2.5, thumbH), 1.2, 1.2);
        }
    } else {
        // 窄屏顶部多行自动换行图例
        for (const auto &it : topItems) {
            const auto &s = m_series[it.key];
            m_legendHitBoxes.append(LegendHitBox{it.rect, it.key});

            const bool isHl = (hasActiveHighlight && it.key == m_highlightedKey);
            const bool isHover = (it.key == m_hoveredLegendKey);
            const double dim = (hasActiveHighlight && !isHl) ? 0.45 : 1.0;

            if (isHl) {
                QColor fill = s.color;
                fill.setAlpha(45);
                p.setPen(QPen(s.color, 1.1));
                p.setBrush(fill);
                p.drawRoundedRect(it.rect, 3.0, 3.0);
            } else if (isHover) {
                p.setPen(Qt::NoPen);
                p.setBrush(QColor(30, 41, 59, 190));
                p.drawRoundedRect(it.rect, 3.0, 3.0);
            }

            QColor sw = s.color;
            sw.setAlpha(int(std::round((s.active ? 255.0 : 120.0) * dim)));
            const QRectF swatch(it.rect.left() + 4.0, it.rect.center().y() - 3.5, 7.0, 7.0);
            p.setPen(s.alarmed ? QPen(QColor(239, 68, 68, 235), 1.2) : Qt::NoPen);
            p.setBrush(sw);
            p.drawRoundedRect(swatch, 2.0, 2.0);

            QFont f = itemFont;
            f.setBold(isHl);
            p.setFont(f);
            QColor tc = s.active ? s.color : QColor(QStringLiteral("#94a3b8"));
            tc.setAlpha(int(std::round(255.0 * dim)));
            p.setPen(tc);
            p.drawText(it.rect.adjusted(14.0, 0, -4.0, 0), Qt::AlignVCenter | Qt::AlignLeft,
                       QStringLiteral("%1 %2").arg(it.label, it.valText));
        }
    }
}

void DisplacementPlotWidget::mousePressEvent(QMouseEvent *event)
{
    if (event->button() != Qt::LeftButton) {
        QWidget::mousePressEvent(event);
        return;
    }
    const QString hit = hitTestLegend(event->position());
    if (!hit.isEmpty()) {
        const QString next = (hit == m_highlightedKey) ? QString() : hit;
        setHighlightedSeries(next);
        emit seriesClicked(next);
        return;
    }
    if (m_lastPlotRect.contains(event->position()) && !m_highlightedKey.isEmpty()) {
        setHighlightedSeries(QString());
        emit seriesClicked(QString());
        return;
    }
    QWidget::mousePressEvent(event);
}

void DisplacementPlotWidget::mouseMoveEvent(QMouseEvent *event)
{
    const QString hit = hitTestLegend(event->position());
    if (hit != m_hoveredLegendKey) {
        m_hoveredLegendKey = hit;
        setCursor(hit.isEmpty() ? Qt::ArrowCursor : Qt::PointingHandCursor);
        update();
    }
    QWidget::mouseMoveEvent(event);
}

void DisplacementPlotWidget::wheelEvent(QWheelEvent *event)
{
    if (m_maxLegendScroll > 0 && m_legendArea.contains(event->position())) {
        const int delta = event->angleDelta().y();
        m_legendScrollOffset = std::clamp(m_legendScrollOffset - delta / 4, 0, m_maxLegendScroll);
        update();
        event->accept();
        return;
    }
    QWidget::wheelEvent(event);
}

void DisplacementPlotWidget::leaveEvent(QEvent *event)
{
    if (!m_hoveredLegendKey.isEmpty()) {
        m_hoveredLegendKey.clear();
        setCursor(Qt::ArrowCursor);
        update();
    }
    QWidget::leaveEvent(event);
}
