#include "multipointtracker.h"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cmath>

namespace {
constexpr int kPatchRadius = 10; // 21x21 template patch
constexpr double kPi = 3.14159265358979323846;

double dist2D(const QPointF &a, const QPointF &b)
{
    return std::hypot(a.x() - b.x(), a.y() - b.y());
}

cv::Rect clampRect(const cv::Rect &r, int w, int h)
{
    const int x1 = std::max(0, r.x);
    const int y1 = std::max(0, r.y);
    const int x2 = std::min(w, r.x + r.width);
    const int y2 = std::min(h, r.y + r.height);
    return cv::Rect(x1, y1, std::max(0, x2 - x1), std::max(0, y2 - y1));
}

// 3x3 抛物线亚像素峰值精化
QPointF refinePeakSubPixel(const cv::Mat &resp, const cv::Point &peak)
{
    double dx = 0.0;
    double dy = 0.0;
    if (peak.x > 0 && peak.x + 1 < resp.cols) {
        const float l = resp.at<float>(peak.y, peak.x - 1);
        const float c = resp.at<float>(peak.y, peak.x);
        const float r = resp.at<float>(peak.y, peak.x + 1);
        const double denom = 2.0 * (l - 2.0 * c + r);
        if (std::abs(denom) > 1e-6)
            dx = std::clamp((l - r) / denom, -0.5, 0.5);
    }
    if (peak.y > 0 && peak.y + 1 < resp.rows) {
        const float t = resp.at<float>(peak.y - 1, peak.x);
        const float c = resp.at<float>(peak.y, peak.x);
        const float b = resp.at<float>(peak.y + 1, peak.x);
        const double denom = 2.0 * (t - 2.0 * c + b);
        if (std::abs(denom) > 1e-6)
            dy = std::clamp((t - b) / denom, -0.5, 0.5);
    }
    return QPointF(peak.x + dx, peak.y + dy);
}

QString formatLabel(int id, bool isRef)
{
    return isRef ? QStringLiteral("REF%1").arg(id) : QStringLiteral("P%1").arg(id);
}
} // namespace

bool ScaleCalibration::isCalibrated() const
{
    if (mode == CalibrationMode::TwoPointScale)
        return mmPerPx > 1e-9;
    if (mode == CalibrationMode::PlanarHomography)
        return homography.rows == 3 && homography.cols == 3 && homography.type() == CV_64F;
    return false;
}

void ScaleCalibration::reset()
{
    mode = CalibrationMode::None;
    mmPerPx = 0.0;
    imagePoints.clear();
    widthMm = 0.0;
    heightMm = 0.0;
    homography.release();
}

bool ScaleCalibration::setTwoPointScale(const QPointF &p1, const QPointF &p2, double realDistanceMm)
{
    const double pxDist = dist2D(p1, p2);
    if (pxDist < 2.0 || realDistanceMm <= 0.0)
        return false;
    mode = CalibrationMode::TwoPointScale;
    mmPerPx = realDistanceMm / pxDist;
    imagePoints = {p1, p2};
    widthMm = realDistanceMm;
    heightMm = 0.0;
    homography.release();
    return true;
}

bool ScaleCalibration::setPlanarHomography(const QVector<QPointF> &imgQuad, double realWidthMm, double realHeightMm)
{
    if (imgQuad.size() != 4 || realWidthMm <= 0.0 || realHeightMm <= 0.0)
        return false;
    std::vector<cv::Point2f> src(4), dst(4);
    for (int i = 0; i < 4; ++i)
        src[i] = cv::Point2f(float(imgQuad[i].x()), float(imgQuad[i].y()));
    dst[0] = cv::Point2f(0.0f, 0.0f);
    dst[1] = cv::Point2f(float(realWidthMm), 0.0f);
    dst[2] = cv::Point2f(float(realWidthMm), float(realHeightMm));
    dst[3] = cv::Point2f(0.0f, float(realHeightMm));

    cv::Mat h = cv::getPerspectiveTransform(src, dst);
    if (h.empty())
        return false;
    mode = CalibrationMode::PlanarHomography;
    imagePoints = imgQuad;
    widthMm = realWidthMm;
    heightMm = realHeightMm;
    homography = h;
    // Approximate nominal mm/px for fallback reference
    const double topPx = dist2D(imgQuad[0], imgQuad[1]);
    mmPerPx = (topPx > 1.0) ? (realWidthMm / topPx) : 0.0;
    return true;
}

QPointF ScaleCalibration::imageToPhysical(const QPointF &imgPt) const
{
    if (mode == CalibrationMode::PlanarHomography && isCalibrated()) {
        std::vector<cv::Point2f> in{cv::Point2f(float(imgPt.x()), float(imgPt.y()))};
        std::vector<cv::Point2f> out;
        cv::perspectiveTransform(in, out, homography);
        if (!out.empty())
            return QPointF(out[0].x, out[0].y);
    }
    if (mode == CalibrationMode::TwoPointScale && mmPerPx > 1e-9)
        return QPointF(imgPt.x() * mmPerPx, imgPt.y() * mmPerPx);
    return imgPt;
}

QPointF ScaleCalibration::deltaToOutputUnits(const QPointF &baseImg, const QPointF &currImg, bool *inMm) const
{
    const bool cal = isCalibrated();
    if (inMm) *inMm = cal;
    if (!cal)
        return currImg - baseImg;
    return imageToPhysical(currImg) - imageToPhysical(baseImg);
}

QColor MultiPointTracker::colorForId(int id, bool isRef)
{
    if (isRef) return QColor(QStringLiteral("#38bdf8")); // Sky blue for static reference
    static const QColor palette[] = {
        QColor(QStringLiteral("#22c55e")), // Green
        QColor(QStringLiteral("#f59e0b")), // Amber
        QColor(QStringLiteral("#ec4899")), // Pink
        QColor(QStringLiteral("#a855f7")), // Purple
        QColor(QStringLiteral("#14b8a6")), // Teal
        QColor(QStringLiteral("#f97316")), // Orange
        QColor(QStringLiteral("#eab308")), // Yellow
        QColor(QStringLiteral("#6366f1"))  // Indigo
    };
    return palette[(id - 1) % (sizeof(palette) / sizeof(palette[0]))];
}

void MultiPointTracker::setConfig(const TrackerConfig &cfg)
{
    m_config = cfg;
    m_config.emaAlpha = std::clamp(m_config.emaAlpha, 0.05, 1.0);
    m_config.deadzonePx = std::max(0.0, m_config.deadzonePx);
    m_config.alarmThreshold = std::max(0.01, m_config.alarmThreshold);
    if (m_lastTimestampMs >= 0)
        recomputeMetrics(m_lastTimestampMs);
}

void MultiPointTracker::setCalibration(const ScaleCalibration &cal)
{
    m_calibration = cal;
    for (auto &pt : m_points) {
        pt.pub.maxDisplacement = 0.0;
        pt.history.clear();
    }
    if (m_lastTimestampMs >= 0)
        recomputeMetrics(m_lastTimestampMs);
}

int MultiPointTracker::addPoint(const QPointF &posPx, TrackingAlgorithm algo, bool isReference, const cv::Mat &currentBgr)
{
    InternalPoint pt;
    pt.pub.id = m_nextId++;
    pt.pub.isReference = isReference;
    pt.pub.label = formatLabel(pt.pub.id, isReference);
    pt.pub.color = colorForId(pt.pub.id, isReference);
    pt.pub.algorithm = algo;
    pt.pub.baselinePosPx = posPx;
    pt.pub.rawPosPx = posPx;
    pt.pub.compensatedPosPx = posPx;
    pt.pub.valid = true;
    pt.pub.quality = 1.0;
    pt.lastValidPx = posPx;
    pt.smoothedPx = posPx;

    if (!currentBgr.empty()) {
        cv::Mat gray;
        if (currentBgr.channels() == 3)
            cv::cvtColor(currentBgr, gray, cv::COLOR_BGR2GRAY);
        else
            gray = currentBgr;
        initializePointInGray(pt, gray);
    } else if (!m_prevGray.empty()) {
        initializePointInGray(pt, m_prevGray);
    }

    pt.pub.trajectoryPx.append(pt.pub.rawPosPx);
    m_points.append(std::move(pt));
    return m_points.last().pub.id;
}

QVector<int> MultiPointTracker::addTargetsInRoi(const cv::Mat &bgr, const QRect &roi,
                                                TrackingAlgorithm algo, int maxCount)
{
    QVector<int> addedIds;
    if (bgr.empty() || roi.width() < 8 || roi.height() < 8)
        return addedIds;

    cv::Mat gray;
    if (bgr.channels() == 3)
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    else
        gray = bgr;

    const cv::Rect rect = clampRect(cv::Rect(roi.x(), roi.y(), roi.width(), roi.height()), gray.cols, gray.rows);
    if (rect.width < 8 || rect.height < 8)
        return addedIds;

    const cv::Mat crop = gray(rect);
    if (algo == TrackingAlgorithm::DarkCircleCentroid || algo == TrackingAlgorithm::BrightLedCentroid) {
        cv::Mat blurred, bin;
        cv::GaussianBlur(crop, blurred, cv::Size(5, 5), 1.0);
        const int threshType = (algo == TrackingAlgorithm::BrightLedCentroid)
            ? (cv::THRESH_BINARY | cv::THRESH_OTSU)
            : (cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        cv::threshold(blurred, bin, 0, 255, threshType);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        struct Candidate {
            QPointF center;
            double area;
        };
        std::vector<Candidate> cands;
        for (const auto &c : contours) {
            const double area = cv::contourArea(c);
            const double perim = cv::arcLength(c, true);
            if (area < 9.0 || area > 0.65 * rect.area() || perim <= 1e-3)
                continue;
            const double circularity = 4.0 * kPi * area / (perim * perim);
            if (circularity < 0.45)
                continue;
            const cv::Moments m = cv::moments(c);
            if (m.m00 <= 1e-6) continue;
            cands.push_back({QPointF(rect.x + m.m10 / m.m00, rect.y + m.m01 / m.m00), area});
        }
        std::sort(cands.begin(), cands.end(), [](const Candidate &a, const Candidate &b) {
            return a.area > b.area;
        });
        for (size_t i = 0; i < cands.size() && int(addedIds.size()) < maxCount; ++i)
            addedIds.append(addPoint(cands[i].center, algo, false, bgr));
    } else {
        std::vector<cv::Point2f> corners;
        cv::goodFeaturesToTrack(crop, corners, maxCount, 0.04, 14.0);
        if (!corners.empty()) {
            cv::cornerSubPix(crop, corners, cv::Size(5, 5), cv::Size(-1, -1),
                             cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 20, 0.01));
            for (const auto &c : corners)
                addedIds.append(addPoint(QPointF(rect.x + c.x, rect.y + c.y), algo, false, bgr));
        }
    }
    return addedIds;
}

bool MultiPointTracker::removePoint(int id)
{
    for (int i = 0; i < m_points.size(); ++i) {
        if (m_points[i].pub.id == id) {
            m_points.removeAt(i);
            if (m_lastTimestampMs >= 0)
                recomputeMetrics(m_lastTimestampMs);
            return true;
        }
    }
    return false;
}

bool MultiPointTracker::toggleReference(int id)
{
    for (auto &pt : m_points) {
        if (pt.pub.id == id) {
            pt.pub.isReference = !pt.pub.isReference;
            pt.pub.label = formatLabel(pt.pub.id, pt.pub.isReference);
            pt.pub.color = colorForId(pt.pub.id, pt.pub.isReference);
            pt.pub.alarmed = false;
            if (m_lastTimestampMs >= 0)
                recomputeMetrics(m_lastTimestampMs);
            return true;
        }
    }
    return false;
}

void MultiPointTracker::clearPoints()
{
    m_points.clear();
}

void MultiPointTracker::zeroAllBaselines()
{
    for (auto &pt : m_points) {
        if (!pt.pub.valid)
            continue;
        pt.pub.baselinePosPx = pt.pub.rawPosPx;
        pt.pub.compensatedPosPx = pt.pub.rawPosPx;
        pt.pub.deltaX = 0.0;
        pt.pub.deltaY = 0.0;
        pt.pub.displacement = 0.0;
        pt.pub.maxDisplacement = 0.0;
        pt.pub.speed = 0.0;
        pt.pub.alarmed = false;
        pt.pub.trajectoryPx = {pt.pub.rawPosPx};
        pt.history.clear();
        if (!m_prevGray.empty() && pt.pub.algorithm == TrackingAlgorithm::OpticalFlowHybrid) {
            const cv::Rect r = clampRect(
                cv::Rect(int(std::round(pt.pub.baselinePosPx.x())) - kPatchRadius,
                         int(std::round(pt.pub.baselinePosPx.y())) - kPatchRadius,
                         2 * kPatchRadius + 1, 2 * kPatchRadius + 1),
                m_prevGray.cols, m_prevGray.rows);
            if (r.width >= 9 && r.height >= 9)
                pt.refPatch = m_prevGray(r).clone();
        }
    }
}

QVector<PointMeasurement> MultiPointTracker::measurements() const
{
    QVector<PointMeasurement> out;
    out.reserve(m_points.size());
    for (const auto &pt : m_points)
        out.append(pt.pub);
    return out;
}

void MultiPointTracker::initializePointInGray(InternalPoint &pt, const cv::Mat &gray)
{
    if (gray.empty()) return;
    QPointF pos = pt.pub.baselinePosPx;
    pos.setX(std::clamp(pos.x(), 2.0, double(gray.cols - 3)));
    pos.setY(std::clamp(pos.y(), 2.0, double(gray.rows - 3)));

    if (pt.pub.algorithm == TrackingAlgorithm::DarkCircleCentroid ||
        pt.pub.algorithm == TrackingAlgorithm::BrightLedCentroid) {
        QPointF refined;
        double area = 0.0;
        double qual = 0.0;
        if (locateCircleBlob(gray, pos, 0.0, 22.0,
                             pt.pub.algorithm == TrackingAlgorithm::BrightLedCentroid,
                             &refined, &area, &qual)) {
            pos = refined;
            pt.expectedArea = area;
            pt.expectedRadius = std::clamp(std::sqrt(area / kPi), 3.0, 40.0);
            pt.pub.quality = qual;
        }
    } else {
        // Snap lightly to strongest corner within a tiny ±5 px neighborhood if strong
        const cv::Rect snapRoi = clampRect(
            cv::Rect(int(std::round(pos.x())) - 5, int(std::round(pos.y())) - 5, 11, 11),
            gray.cols, gray.rows);
        if (snapRoi.width >= 7 && snapRoi.height >= 7) {
            std::vector<cv::Point2f> corners;
            cv::goodFeaturesToTrack(gray(snapRoi), corners, 1, 0.05, 3.0);
            if (!corners.empty()) {
                cv::cornerSubPix(gray(snapRoi), corners, cv::Size(3, 3), cv::Size(-1, -1),
                                 cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 15, 0.01));
                const QPointF candidate(snapRoi.x + corners[0].x, snapRoi.y + corners[0].y);
                if (dist2D(candidate, pos) <= 5.5)
                    pos = candidate;
            }
        }
        const cv::Rect patchRect = clampRect(
            cv::Rect(int(std::round(pos.x())) - kPatchRadius,
                     int(std::round(pos.y())) - kPatchRadius,
                     2 * kPatchRadius + 1, 2 * kPatchRadius + 1),
            gray.cols, gray.rows);
        if (patchRect.width >= 9 && patchRect.height >= 9)
            pt.refPatch = gray(patchRect).clone();
    }

    pt.pub.baselinePosPx = pos;
    pt.pub.rawPosPx = pos;
    pt.pub.compensatedPosPx = pos;
    pt.lastValidPx = pos;
    pt.smoothedPx = pos;
    pt.initializedInImage = true;
}

bool MultiPointTracker::locateCircleBlob(const cv::Mat &gray, const QPointF &hintPx, double expectedArea,
                                         double searchRadius, bool brightMode,
                                         QPointF *outPos, double *outArea, double *outQuality) const
{
    const int rPx = std::max(16, int(std::ceil(searchRadius)));
    const cv::Rect roi = clampRect(
        cv::Rect(int(std::round(hintPx.x())) - rPx, int(std::round(hintPx.y())) - rPx, 2 * rPx + 1, 2 * rPx + 1),
        gray.cols, gray.rows);
    if (roi.width < 9 || roi.height < 9)
        return false;

    const cv::Mat crop = gray(roi);
    cv::Mat blurred, bin;
    cv::GaussianBlur(crop, blurred, cv::Size(3, 3), 0.8);
    const int threshFlags = brightMode ? (cv::THRESH_BINARY | cv::THRESH_OTSU)
                                       : (cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    const double otsuThresh = cv::threshold(blurred, bin, 0, 255, threshFlags);

    // Reject completely flat/low-contrast patches (e.g. blank wall)
    cv::Scalar meanBg, stdBg;
    cv::meanStdDev(blurred, meanBg, stdBg);
    if (stdBg[0] < 6.0)
        return false;

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty())
        return false;

    const QPointF localHint(hintPx.x() - roi.x, hintPx.y() - roi.y);
    int bestIdx = -1;
    double bestScore = 1e18;
    double bestArea = 0.0;
    double bestCirc = 0.0;

    for (size_t i = 0; i < contours.size(); ++i) {
        const double area = cv::contourArea(contours[i]);
        const double perim = cv::arcLength(contours[i], true);
        if (area < 6.0 || area > 0.75 * roi.area() || perim <= 1e-3)
            continue;
        if (expectedArea > 1.0 && (area < 0.25 * expectedArea || area > 3.2 * expectedArea))
            continue;
        const double circ = std::min(1.0, 4.0 * kPi * area / (perim * perim));
        if (circ < 0.40)
            continue;
        const cv::Moments m = cv::moments(contours[i]);
        if (m.m00 <= 1e-6) continue;
        const QPointF c(m.m10 / m.m00, m.m01 / m.m00);
        const double d = dist2D(c, localHint);
        if (d > searchRadius)
            continue;
        const double areaPenalty = (expectedArea > 1.0) ? std::abs(area - expectedArea) / expectedArea * 4.0 : 0.0;
        const double score = d + areaPenalty;
        if (score < bestScore) {
            bestScore = score;
            bestIdx = int(i);
            bestArea = area;
            bestCirc = circ;
        }
    }

    if (bestIdx < 0)
        return false;

    // 紧致边界框内计算灰度加权亚像素质心（利用边缘抗锯齿灰度提升精度至 <0.05 px）
    cv::Rect bbox = cv::boundingRect(contours[bestIdx]);
    bbox = clampRect(cv::Rect(bbox.x - 1, bbox.y - 1, bbox.width + 2, bbox.height + 2), crop.cols, crop.rows);
    cv::Mat mask = cv::Mat::zeros(crop.size(), CV_8U);
    cv::drawContours(mask, contours, bestIdx, cv::Scalar(255), cv::FILLED);
    cv::dilate(mask(bbox), mask(bbox), cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));

    double sumW = 0.0, sumWx = 0.0, sumWy = 0.0;
    for (int y = bbox.y; y < bbox.y + bbox.height; ++y) {
        const uchar *gRow = crop.ptr<uchar>(y);
        const uchar *mRow = mask.ptr<uchar>(y);
        for (int x = bbox.x; x < bbox.x + bbox.width; ++x) {
            if (!mRow[x]) continue;
            const double val = double(gRow[x]);
            const double w = brightMode ? std::max(0.0, val - otsuThresh * 0.85)
                                        : std::max(0.0, (255.0 - val) - (255.0 - otsuThresh) * 0.85);
            if (w <= 0.0) continue;
            sumW += w;
            sumWx += w * x;
            sumWy += w * y;
        }
    }
    if (sumW <= 1e-6)
        return false;

    if (outPos) *outPos = QPointF(roi.x + sumWx / sumW, roi.y + sumWy / sumW);
    if (outArea) *outArea = bestArea;
    if (outQuality) *outQuality = std::clamp(0.5 + 0.5 * bestCirc, 0.0, 1.0);
    return true;
}

bool MultiPointTracker::recoverByTemplate(const cv::Mat &gray, const InternalPoint &pt,
                                          const QPointF &centerHint, double searchRadius,
                                          QPointF *outPos, double *outQuality) const
{
    if (pt.refPatch.empty() || gray.cols < pt.refPatch.cols || gray.rows < pt.refPatch.rows)
        return false;
    const int halfW = pt.refPatch.cols / 2;
    const int halfH = pt.refPatch.rows / 2;
    const int rPx = int(std::ceil(searchRadius));
    const cv::Rect searchRect = clampRect(
        cv::Rect(int(std::round(centerHint.x())) - rPx - halfW,
                 int(std::round(centerHint.y())) - rPx - halfH,
                 2 * (rPx + halfW) + 1, 2 * (rPx + halfH) + 1),
        gray.cols, gray.rows);
    if (searchRect.width < pt.refPatch.cols + 2 || searchRect.height < pt.refPatch.rows + 2)
        return false;

    cv::Mat resp;
    cv::matchTemplate(gray(searchRect), pt.refPatch, resp, cv::TM_CCOEFF_NORMED);
    double maxVal = 0.0;
    cv::Point maxLoc;
    cv::minMaxLoc(resp, nullptr, &maxVal, nullptr, &maxLoc);
    if (maxVal < 0.72)
        return false;

    const QPointF subPeak = refinePeakSubPixel(resp, maxLoc);
    if (outPos) {
        *outPos = QPointF(searchRect.x + subPeak.x() + halfW,
                          searchRect.y + subPeak.y() + halfH);
    }
    if (outQuality)
        *outQuality = std::clamp(maxVal, 0.0, 1.0);
    return true;
}

QVector<PointMeasurement> MultiPointTracker::processFrame(const cv::Mat &bgr, qint64 timestampMs)
{
    if (bgr.empty())
        return measurements();

    cv::Mat gray;
    if (bgr.channels() == 3)
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    else
        gray = bgr;

    for (auto &pt : m_points) {
        if (!pt.initializedInImage)
            initializePointInGray(pt, gray);
    }

    // 1. 批量处理双向 LK 光流监测点
    std::vector<int> lkIndices;
    std::vector<cv::Point2f> prevPts;
    for (int i = 0; i < m_points.size(); ++i) {
        auto &pt = m_points[i];
        if (pt.pub.algorithm == TrackingAlgorithm::OpticalFlowHybrid && pt.pub.valid && !m_prevGray.empty()) {
            lkIndices.push_back(i);
            prevPts.emplace_back(float(pt.lastValidPx.x()), float(pt.lastValidPx.y()));
        }
    }

    if (!lkIndices.empty() && !m_prevGray.empty()) {
        std::vector<cv::Point2f> nextPts, backPts;
        std::vector<uchar> statusFwd, statusBwd;
        std::vector<float> errFwd, errBwd;
        const cv::Size winSize(21, 21);
        const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);

        cv::calcOpticalFlowPyrLK(m_prevGray, gray, prevPts, nextPts, statusFwd, errFwd, winSize, 3, criteria);
        cv::calcOpticalFlowPyrLK(gray, m_prevGray, nextPts, backPts, statusBwd, errBwd, winSize, 3, criteria);

        for (size_t k = 0; k < lkIndices.size(); ++k) {
            auto &pt = m_points[lkIndices[k]];
            const cv::Point2f &np = nextPts[k];
            const double fbErr = std::hypot(prevPts[k].x - backPts[k].x, prevPts[k].y - backPts[k].y);
            const bool inBounds = (np.x >= 2.0f && np.y >= 2.0f && np.x < gray.cols - 2 && np.y < gray.rows - 2);
            if (statusFwd[k] && statusBwd[k] && inBounds && fbErr <= 1.8) {
                QPointF pos(np.x, np.y);
                double qual = std::clamp(1.0 - fbErr / 2.5, 0.2, 1.0);
                // 若与基准模板在极小窗高度相关，则做防漂移精化
                QPointF anchored;
                double corrQual = 0.0;
                if (recoverByTemplate(gray, pt, pos, 3.0, &anchored, &corrQual) && corrQual >= 0.86) {
                    pos = QPointF(0.65 * pos.x() + 0.35 * anchored.x(),
                                  0.65 * pos.y() + 0.35 * anchored.y());
                    qual = std::max(qual, corrQual);
                }
                pt.lastValidPx = pos;
                pt.pub.valid = true;
                pt.pub.lostFrames = 0;
                pt.pub.quality = qual;
            } else {
                pt.pub.valid = false;
                pt.pub.lostFrames++;
            }
        }
    }

    // 2. 处理丢失点的局部重找 + 圆点/LED 质心模式点
    for (auto &pt : m_points) {
        if (pt.pub.algorithm == TrackingAlgorithm::OpticalFlowHybrid) {
            if (!pt.pub.valid) {
                QPointF recovered;
                double qual = 0.0;
                if (recoverByTemplate(gray, pt, pt.lastValidPx, 32.0, &recovered, &qual) ||
                    recoverByTemplate(gray, pt, pt.pub.baselinePosPx, 32.0, &recovered, &qual)) {
                    pt.lastValidPx = recovered;
                    pt.pub.valid = true;
                    pt.pub.lostFrames = 0;
                    pt.pub.quality = qual;
                } else {
                    pt.pub.lostFrames++;
                }
            }
        } else {
            const bool bright = (pt.pub.algorithm == TrackingAlgorithm::BrightLedCentroid);
            const double r = pt.pub.valid ? std::max(24.0, pt.expectedRadius * 3.0)
                                          : std::max(42.0, pt.expectedRadius * 5.0);
            QPointF pos;
            double area = 0.0, qual = 0.0;
            if (locateCircleBlob(gray, pt.lastValidPx, pt.expectedArea, r, bright, &pos, &area, &qual) ||
                (!pt.pub.valid && locateCircleBlob(gray, pt.pub.baselinePosPx, pt.expectedArea, r, bright, &pos, &area, &qual))) {
                pt.lastValidPx = pos;
                pt.pub.valid = true;
                pt.pub.lostFrames = 0;
                pt.pub.quality = qual;
            } else {
                pt.pub.valid = false;
                pt.pub.lostFrames++;
            }
        }

        if (pt.pub.valid) {
            const double a = m_config.emaAlpha;
            pt.smoothedPx = QPointF(a * pt.lastValidPx.x() + (1.0 - a) * pt.smoothedPx.x(),
                                    a * pt.lastValidPx.y() + (1.0 - a) * pt.smoothedPx.y());
            pt.pub.rawPosPx = pt.smoothedPx;
            if (pt.pub.trajectoryPx.isEmpty() || dist2D(pt.pub.trajectoryPx.last(), pt.pub.rawPosPx) >= 0.4) {
                pt.pub.trajectoryPx.append(pt.pub.rawPosPx);
                if (pt.pub.trajectoryPx.size() > m_config.maxTrajectoryLength)
                    pt.pub.trajectoryPx.removeFirst();
            }
        }
    }

    m_prevGray = gray.clone();
    m_lastTimestampMs = timestampMs;
    recomputeMetrics(timestampMs);
    return measurements();
}

void MultiPointTracker::recomputeMetrics(qint64 timestampMs)
{
    // 计算有效静态参考点的平均漂移向量
    QPointF refShiftPx(0.0, 0.0);
    int validRefs = 0;
    if (m_config.refCompensationEnabled) {
        for (const auto &pt : m_points) {
            if (pt.pub.isReference && pt.pub.valid) {
                refShiftPx += (pt.pub.rawPosPx - pt.pub.baselinePosPx);
                ++validRefs;
            }
        }
        if (validRefs > 0)
            refShiftPx /= double(validRefs);
    }

    for (auto &pt : m_points) {
        if (!pt.pub.valid) {
            pt.pub.speed = 0.0;
            pt.pub.alarmed = false;
            continue;
        }

        if (pt.pub.isReference) {
            pt.pub.compensatedPosPx = pt.pub.rawPosPx;
        } else {
            pt.pub.compensatedPosPx = pt.pub.rawPosPx - refShiftPx;
        }

        QPointF effectivePx = pt.pub.compensatedPosPx;
        if (dist2D(effectivePx, pt.pub.baselinePosPx) < m_config.deadzonePx)
            effectivePx = pt.pub.baselinePosPx;

        bool inMm = false;
        const QPointF delta = m_calibration.deltaToOutputUnits(pt.pub.baselinePosPx, effectivePx, &inMm);
        pt.pub.unitIsMm = inMm;
        pt.pub.deltaX = delta.x();
        pt.pub.deltaY = delta.y();
        pt.pub.displacement = std::hypot(delta.x(), delta.y());
        if (!pt.pub.isReference && pt.pub.displacement > pt.pub.maxDisplacement)
            pt.pub.maxDisplacement = pt.pub.displacement;

        // 250ms 窗口平滑速率
        if (timestampMs >= 0) {
            pt.history.emplace_back(timestampMs, delta);
            while (pt.history.size() > 2 && (timestampMs - pt.history.front().first) > 350)
                pt.history.pop_front();
            if (pt.history.size() >= 2) {
                const qint64 dtMs = timestampMs - pt.history.front().first;
                if (dtMs >= 40) {
                    const double d = dist2D(pt.history.back().second, pt.history.front().second);
                    pt.pub.speed = d * 1000.0 / double(dtMs);
                }
            }
        }

        pt.pub.alarmed = !pt.pub.isReference && (pt.pub.displacement >= m_config.alarmThreshold);
    }
}
