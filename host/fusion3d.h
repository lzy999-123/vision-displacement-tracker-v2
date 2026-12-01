#pragma once

#include <QVector>
#include <QString>
#include <cmath>

#include "multipointtracker.h"

// 正交双视角 3D 位移合成结果：
// 设通道 1（正视）提供 (ΔX, ΔY)，通道 2（侧视 90°）提供 (ΔZ, ΔY_side)。
// 两者按同名索引位置或相同编号点位，并在时间戳对齐误差窗内配对。
struct Fusion3DPoint {
    QString label;
    bool valid = false;
    bool unitIsMm = false;
    double deltaX = 0.0;
    double deltaY = 0.0;
    double deltaZ = 0.0;
    double magnitude3D = 0.0;
    qint64 skewMs = 0;
};

namespace Fusion3D {
inline QVector<Fusion3DPoint> computeOrthogonal(const QVector<PointMeasurement> &cam1, qint64 ts1Ms,
                                                const QVector<PointMeasurement> &cam2, qint64 ts2Ms,
                                                qint64 maxSkewMs = 250,
                                                double sideDepthSign = 1.0)
{
    QVector<Fusion3DPoint> out;
    QVector<PointMeasurement> m1, m2;
    for (const auto &p : cam1)
        if (!p.isReference) m1.append(p);
    for (const auto &p : cam2)
        if (!p.isReference) m2.append(p);

    const int count = std::min(m1.size(), m2.size());
    const qint64 skew = (ts1Ms >= 0 && ts2Ms >= 0) ? std::abs(ts1Ms - ts2Ms) : 0;
    const bool timeSynced = (ts1Ms < 0 || ts2Ms < 0 || skew <= maxSkewMs);

    for (int i = 0; i < count; ++i) {
        const auto &a = m1[i];
        const auto &b = m2[i];
        Fusion3DPoint f;
        f.label = a.label;
        f.skewMs = skew;
        f.unitIsMm = a.unitIsMm && b.unitIsMm;
        f.valid = timeSynced && a.valid && b.valid && (a.unitIsMm == b.unitIsMm);
        if (f.valid) {
            f.deltaX = a.deltaX;
            f.deltaY = 0.5 * (a.deltaY + b.deltaY);
            f.deltaZ = sideDepthSign * b.deltaX;
            f.magnitude3D = std::sqrt(f.deltaX * f.deltaX + f.deltaY * f.deltaY + f.deltaZ * f.deltaZ);
        }
        out.append(f);
    }
    return out;
}
} // namespace Fusion3D
