#include "multipointtracker.h"
#include "yolosegmenter.h"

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

// 当 YOLO-Seg 未命中（非 COCO 物体）时，使用轻量 GrabCut（缩放至 <=140px，2 轮迭代）分割前景，避免框选四角背景
bool estimateGrabCutMask(const cv::Mat &bgr, const cv::Rect &roi, cv::Mat *maskOut, QVector<QPointF> *contourOut)
{
    if (bgr.empty() || bgr.channels() != 3 || roi.width < 28 || roi.height < 28)
        return false;

    // 跳过极低对比度的平坦纯色块（如空白地砖），避免 GrabCut 退化耗时
    cv::Mat roiGray;
    cv::cvtColor(bgr(roi), roiGray, cv::COLOR_BGR2GRAY);
    cv::Scalar meanVal, stdVal;
    cv::meanStdDev(roiGray, meanVal, stdVal);
    if (stdVal[0] < 7.0)
        return false;

    const int padX = std::clamp(int(std::round(roi.width * 0.20)), 8, 40);
    const int padY = std::clamp(int(std::round(roi.height * 0.20)), 8, 40);
    const cv::Rect ext = clampRect(
        cv::Rect(roi.x - padX, roi.y - padY, roi.width + 2 * padX, roi.height + 2 * padY),
        bgr.cols, bgr.rows);
    if (ext.width < 24 || ext.height < 24)
        return false;

    const cv::Mat patch = bgr(ext);
    const int maxDim = std::max(ext.width, ext.height);
    const double scale = (maxDim > 140) ? (140.0 / double(maxDim)) : 1.0;
    cv::Mat small;
    if (scale < 0.99)
        cv::resize(patch, small, cv::Size(std::max(16, int(std::round(ext.width * scale))),
                                          std::max(16, int(std::round(ext.height * scale)))),
                   0, 0, cv::INTER_AREA);
    else
        small = patch;

    const int rx = std::clamp(int(std::round((roi.x - ext.x) * scale)), 1, std::max(1, small.cols - 4));
    const int ry = std::clamp(int(std::round((roi.y - ext.y) * scale)), 1, std::max(1, small.rows - 4));
    const int rw = std::clamp(int(std::round(roi.width * scale)), 3, std::max(3, small.cols - rx - 1));
    const int rh = std::clamp(int(std::round(roi.height * scale)), 3, std::max(3, small.rows - ry - 1));
    if (rw < 6 || rh < 6)
        return false;

    cv::Mat gcMask(small.size(), CV_8UC1, cv::Scalar(cv::GC_BGD));
    cv::Mat bgdModel, fgdModel;
    try {
        cv::grabCut(small, gcMask, cv::Rect(rx, ry, rw, rh), bgdModel, fgdModel, 2, cv::GC_INIT_WITH_RECT);
    } catch (const cv::Exception &) {
        return false;
    }

    cv::Mat fgSmall = ((gcMask == cv::GC_FGD) | (gcMask == cv::GC_PR_FGD));
    cv::Mat fgFullExt;
    cv::resize(fgSmall, fgFullExt, ext.size(), 0, 0, cv::INTER_NEAREST);
    const cv::Rect localRoi(roi.x - ext.x, roi.y - ext.y, roi.width, roi.height);
    cv::Mat roiMask = fgFullExt(localRoi).clone();

    const double fgFrac = double(cv::countNonZero(roiMask)) / double(std::max(1, roi.area()));
    if (fgFrac < 0.08 || fgFrac > 0.94)
        return false;

    if (maskOut)
        *maskOut = roiMask;

    if (contourOut) {
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(roiMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        size_t bestIdx = 0;
        double bestArea = 0.0;
        for (size_t i = 0; i < contours.size(); ++i) {
            const double a = cv::contourArea(contours[i]);
            if (a > bestArea) {
                bestArea = a;
                bestIdx = i;
            }
        }
        if (bestArea >= 16.0) {
            std::vector<cv::Point> approx;
            cv::approxPolyDP(contours[bestIdx], approx, std::max(1.5, 0.01 * cv::arcLength(contours[bestIdx], true)), true);
            contourOut->clear();
            contourOut->reserve(int(approx.size()));
            for (const auto &pt : approx)
                contourOut->append(QPointF(roi.x + pt.x, roi.y + pt.y));
        }
    }
    return true;
}

cv::Mat buildInnerEllipseMask(const cv::Size &sz)
{
    cv::Mat mask = cv::Mat::zeros(sz, CV_8UC1);
    const cv::Point center(sz.width / 2, sz.height / 2);
    const cv::Size axes(std::max(2, int(std::round(sz.width * 0.42))),
                        std::max(2, int(std::round(sz.height * 0.42))));
    cv::ellipse(mask, center, axes, 0.0, 0.0, 360.0, cv::Scalar(255), cv::FILLED);
    return mask;
}

double circularHueDiffDeg(double h1, double h2)
{
    double d = std::abs(h1 - h2);
    if (d > 90.0) d = 180.0 - d;
    return d;
}

// 提取目标的高饱和颜色外观指纹（24x8 H-S 直方图 + 24-bin 1D 色相直方图 + 主色相）
TargetSignature extractColorSignature(const cv::Mat &bgr, const cv::Mat &fullMask, const cv::Rect &box,
                                      int yoloClassId = -1, const QString &yoloLabel = QString())
{
    TargetSignature sig;
    sig.yoloClassId = yoloClassId;
    sig.yoloLabel = yoloLabel;
    if (bgr.empty() || bgr.channels() != 3 || fullMask.empty())
        return sig;
    const cv::Rect r = clampRect(box, bgr.cols, bgr.rows);
    if (r.width < 6 || r.height < 6)
        return sig;

    sig.aspectRatio = double(std::max(1, r.height)) / double(std::max(1, r.width));

    cv::Mat hsv;
    cv::cvtColor(bgr(r), hsv, cv::COLOR_BGR2HSV);
    const cv::Mat localMask = fullMask(r);
    if (cv::countNonZero(localMask) < 20)
        return sig;

    // 仅采样彩色非反光像素（商标、瓶盖等），过滤透明水体、白光反射和暗影
    cv::Mat chromaMask;
    cv::inRange(hsv, cv::Scalar(0, 45, 25), cv::Scalar(180, 255, 242), chromaMask);
    cv::bitwise_and(chromaMask, localMask, chromaMask);
    const int chromaCount = cv::countNonZero(chromaMask);
    sig.hasChromaticColor = (chromaCount >= 35);
    const cv::Mat &histMask = sig.hasChromaticColor ? chromaMask : localMask;

    const int channels2D[] = {0, 1};
    const int histSize2D[] = {24, 8};
    const float hRange[] = {0.0f, 180.0f};
    const float sRange[] = {0.0f, 256.0f};
    const float *ranges2D[] = {hRange, sRange};
    cv::calcHist(&hsv, 1, channels2D, histMask, sig.colorHist, 2, histSize2D, ranges2D, true, false);
    cv::normalize(sig.colorHist, sig.colorHist, 1.0, 0.0, cv::NORM_L1);

    const int channels1D[] = {0};
    const int histSize1D[] = {24};
    const float *ranges1D[] = {hRange};
    cv::calcHist(&hsv, 1, channels1D, histMask, sig.hueHist, 1, histSize1D, ranges1D, true, false);
    cv::normalize(sig.hueHist, sig.hueHist, 1.0, 0.0, cv::NORM_L1);

    if (sig.hasChromaticColor) {
        // 饱和度加权环形均值色相（OpenCV Hue ∈ [0, 180) 对应 0..2π）
        double sumCos = 0.0, sumSin = 0.0, sumW = 0.0;
        for (int y = 0; y < hsv.rows; ++y) {
            const cv::Vec3b *hRow = hsv.ptr<cv::Vec3b>(y);
            const uchar *mRow = chromaMask.ptr<uchar>(y);
            for (int x = 0; x < hsv.cols; ++x) {
                if (!mRow[x]) continue;
                const double w = double(hRow[x][1]);
                const double rad = double(hRow[x][0]) * (2.0 * kPi / 180.0);
                sumCos += w * std::cos(rad);
                sumSin += w * std::sin(rad);
                sumW += w;
            }
        }
        if (sumW > 1e-3 && std::hypot(sumCos, sumSin) > sumW * 0.15) {
            double meanHue = std::atan2(sumSin, sumCos) * (180.0 / (2.0 * kPi));
            if (meanHue < 0.0) meanHue += 180.0;
            sig.dominantHue = meanHue;
        }
    }

    sig.valid = (yoloClassId >= 0 || !sig.colorHist.empty());
    return sig;
}

// 严格颜色外观相似度校验：利用 1D 色相直方图交集 + 环形主色相差，
// 彻底防止“紫瓶移出后误锁黄瓶”之类的跨色串台漏洞。
double matchColorSimilarity(const TargetSignature &refSig, const TargetSignature &candSig, bool *rejectedByColor)
{
    if (rejectedByColor) *rejectedByColor = false;
    if (refSig.colorHist.empty() || candSig.colorHist.empty())
        return 0.4;

    const double hsIntersect = std::clamp(
        cv::compareHist(refSig.colorHist, candSig.colorHist, cv::HISTCMP_INTERSECT), 0.0, 1.0);
    const double hsCorrel = std::clamp(
        cv::compareHist(refSig.colorHist, candSig.colorHist, cv::HISTCMP_CORREL), -1.0, 1.0);

    if (refSig.hasChromaticColor) {
        if (!candSig.hasChromaticColor || refSig.hueHist.empty() || candSig.hueHist.empty()) {
            if (rejectedByColor) *rejectedByColor = true;
            return 0.0;
        }
        const double hueIntersect = std::clamp(
            cv::compareHist(refSig.hueHist, candSig.hueHist, cv::HISTCMP_INTERSECT), 0.0, 1.0);

        // 主色相差过大且色相直方图重叠低 -> 明确异色物体（如紫瓶 vs 黄瓶），硬拒绝
        if (refSig.dominantHue >= 0.0 && candSig.dominantHue >= 0.0) {
            const double hueDiff = circularHueDiffDeg(refSig.dominantHue, candSig.dominantHue);
            if (hueDiff > 26.0 && hueIntersect < 0.45) {
                if (rejectedByColor) *rejectedByColor = true;
                return 0.0;
            }
        }
        if (hueIntersect < 0.30) {
            if (rejectedByColor) *rejectedByColor = true;
            return 0.0;
        }
        return 0.55 * hueIntersect + 0.25 * hsIntersect + 0.20 * std::max(0.0, hsCorrel);
    }

    if (hsIntersect < 0.25 && hsCorrel < 0.25) {
        if (rejectedByColor) *rejectedByColor = true;
        return 0.0;
    }
    return 0.55 * hsIntersect + 0.45 * std::max(0.0, hsCorrel);
}

// 计算两个等尺寸 21x21 灰度模板的归一化互相关 ZNCC ∈ [-1, 1]
double normalizedPatchCorr(const cv::Mat &a, const cv::Mat &b)
{
    if (a.empty() || b.empty() || a.size() != b.size() || a.type() != b.type())
        return 0.0;
    cv::Mat resp;
    cv::matchTemplate(a, b, resp, cv::TM_CCOEFF_NORMED);
    if (resp.empty())
        return 0.0;
    const double val = double(resp.at<float>(0, 0));
    return std::isfinite(val) ? val : 0.0;
}

// 提取单个测点周围 15×15 局部彩色主色相（用于检测测点是否滑落到异色/无色背景上）
void extractLocalPatchHue(const cv::Mat &bgr, const QPointF &pos, bool *hasChromaOut, double *hueOut)
{
    if (hasChromaOut) *hasChromaOut = false;
    if (hueOut) *hueOut = -1.0;
    if (bgr.empty() || bgr.channels() != 3)
        return;

    const cv::Rect r = clampRect(
        cv::Rect(int(std::round(pos.x())) - 7, int(std::round(pos.y())) - 7, 15, 15),
        bgr.cols, bgr.rows);
    if (r.width < 5 || r.height < 5)
        return;

    cv::Mat hsv;
    cv::cvtColor(bgr(r), hsv, cv::COLOR_BGR2HSV);
    double sumCos = 0.0, sumSin = 0.0, sumW = 0.0;
    int chromaPx = 0;
    for (int y = 0; y < hsv.rows; ++y) {
        const cv::Vec3b *row = hsv.ptr<cv::Vec3b>(y);
        for (int x = 0; x < hsv.cols; ++x) {
            if (row[x][1] < 45 || row[x][2] < 25 || row[x][2] > 242)
                continue;
            ++chromaPx;
            const double w = double(row[x][1]);
            const double rad = double(row[x][0]) * (2.0 * kPi / 180.0);
            sumCos += w * std::cos(rad);
            sumSin += w * std::sin(rad);
            sumW += w;
        }
    }
    if (chromaPx >= 18 && sumW > 1e-3 && std::hypot(sumCos, sumSin) > sumW * 0.25) {
        double meanHue = std::atan2(sumSin, sumCos) * (180.0 / (2.0 * kPi));
        if (meanHue < 0.0) meanHue += 180.0;
        if (hasChromaOut) *hasChromaOut = true;
        if (hueOut) *hueOut = meanHue;
    }
}

bool localPatchColorMatches(const cv::Mat &bgr, const QPointF &pos, bool refChromatic, double refHue)
{
    if (!refChromatic || refHue < 0.0 || bgr.empty() || bgr.channels() != 3)
        return true;
    bool candChroma = false;
    double candHue = -1.0;
    extractLocalPatchHue(bgr, pos, &candChroma, &candHue);
    if (!candChroma || candHue < 0.0)
        return false;
    return circularHueDiffDeg(refHue, candHue) <= 32.0;
}

// 精确亚像素双线性插值抽取 (2R+1)×(2R+1) 模板，彻底消除整数取整导致的 ±0.5 px 静态跳变
bool extractSubpixPatch(const cv::Mat &gray, const QPointF &pos, int radius, cv::Mat *outPatch)
{
    const int sz = 2 * radius + 1;
    if (gray.empty() || gray.cols < sz || gray.rows < sz || !outPatch)
        return false;
    const float cx = std::clamp(float(pos.x()), float(radius), float(gray.cols - 1 - radius));
    const float cy = std::clamp(float(pos.y()), float(radius), float(gray.rows - 1 - radius));
    // 若点太靠画面边缘，仍然直接按真实亚像素中心抽取（getRectSubPix 内部边界外推）
    const bool nearBorder = (std::abs(cx - float(pos.x())) > 0.01f || std::abs(cy - float(pos.y())) > 0.01f);
    cv::Mat patch;
    cv::getRectSubPix(gray, cv::Size(sz, sz),
                      nearBorder ? cv::Point2f(float(pos.x()), float(pos.y())) : cv::Point2f(cx, cy),
                      patch);
    if (patch.empty() || patch.cols != sz || patch.rows != sz)
        return false;
    *outPatch = patch;
    return true;
}

QPointF snapPointInsideMask(const QPointF &pt, const cv::Mat &fullMask, const cv::Rect &box)
{
    if (fullMask.empty())
        return pt;
    const int ix = std::clamp(int(std::round(pt.x())), 0, fullMask.cols - 1);
    const int iy = std::clamp(int(std::round(pt.y())), 0, fullMask.rows - 1);
    if (fullMask.at<uchar>(iy, ix) > 0)
        return QPointF(ix, iy);

    const cv::Rect r = clampRect(box, fullMask.cols, fullMask.rows);
    if (r.width < 2 || r.height < 2)
        return pt;
    std::vector<cv::Point> fgPts;
    cv::findNonZero(fullMask(r), fgPts);
    if (fgPts.empty())
        return pt;

    const double lx = pt.x() - r.x;
    const double ly = pt.y() - r.y;
    double bestD2 = 1e18;
    cv::Point bestP = fgPts.front();
    for (const auto &p : fgPts) {
        const double dx = p.x - lx;
        const double dy = p.y - ly;
        const double d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
            bestD2 = d2;
            bestP = p;
        }
    }
    return QPointF(r.x + bestP.x, r.y + bestP.y);
}

double medianDouble(std::vector<double> &v)
{
    const size_t n = v.size();
    const size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    if (n % 2 == 1)
        return v[mid];
    const double upper = v[mid];
    const double lower = *std::max_element(v.begin(), v.begin() + mid);
    return 0.5 * (lower + upper);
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
    m_config.maxKeyPointsPerObject = std::clamp(m_config.maxKeyPointsPerObject, 1, 8);
    m_config.maxTrajectoryLength = std::clamp(m_config.maxTrajectoryLength, 2, 120);
    m_config.trajectoryLifetimeMs = std::clamp(m_config.trajectoryLifetimeMs, 300, 10000);
    for (auto &pt : m_points) {
        while (pt.pub.trajectoryPx.size() > m_config.maxTrajectoryLength) {
            pt.pub.trajectoryPx.removeFirst();
            if (!pt.pub.trajectoryTsMs.isEmpty())
                pt.pub.trajectoryTsMs.removeFirst();
        }
    }
    if (m_lastTimestampMs >= 0)
        recomputeMetrics(m_lastTimestampMs);
}

QString MultiPointTracker::formatDirectionLabel(double angleDeg, bool hasDirection, bool withAngle,
                                                DirectionPlaneMode planeMode)
{
    if (!hasDirection)
        return QStringLiteral("静止");
    double a = std::fmod(angleDeg, 360.0);
    if (a < 0.0) a += 360.0;
    const int sector = int(std::floor((a + 22.5) / 45.0)) % 8;
    static const QString kHorizontalDirs[8] = {
        QStringLiteral("→ 右"),
        QStringLiteral("↗ 右后"),
        QStringLiteral("↑ 后"),
        QStringLiteral("↖ 左后"),
        QStringLiteral("← 左"),
        QStringLiteral("↙ 左前"),
        QStringLiteral("↓ 前"),
        QStringLiteral("↘ 右前")
    };
    static const QString kVerticalDirs[8] = {
        QStringLiteral("→ 右"),
        QStringLiteral("↗ 右上"),
        QStringLiteral("↑ 上"),
        QStringLiteral("↖ 左上"),
        QStringLiteral("← 左"),
        QStringLiteral("↙ 左下"),
        QStringLiteral("↓ 下"),
        QStringLiteral("↘ 右下")
    };
    const QString &dirText = (planeMode == DirectionPlaneMode::HorizontalPlane)
        ? kHorizontalDirs[sector]
        : kVerticalDirs[sector];
    const int roundedDeg = int(std::round(a)) % 360;
    if (!withAngle)
        return dirText;
    return QStringLiteral("%1 %2°").arg(dirText).arg(roundedDeg);
}

void MultiPointTracker::setCalibration(const ScaleCalibration &cal)
{
    m_calibration = cal;
    for (auto &pt : m_points) {
        pt.pub.maxDisplacement = 0.0;
        pt.pub.pathLength = 0.0;
        pt.lastPathAnchorPx = pt.pub.compensatedPosPx;
        pt.history.clear();
        pt.historyPx.clear();
    }
    if (m_lastTimestampMs >= 0)
        recomputeMetrics(m_lastTimestampMs);
}

int MultiPointTracker::addPoint(const QPointF &posPx, TrackingAlgorithm algo, bool isReference, const cv::Mat &currentBgr)
{
    if (m_points.size() >= kMaxPointsPerChannel)
        return -1;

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
    pt.lastPathAnchorPx = posPx;

    if (!currentBgr.empty()) {
        cv::Mat gray;
        if (currentBgr.channels() == 3)
            cv::cvtColor(currentBgr, gray, cv::COLOR_BGR2GRAY);
        else
            gray = currentBgr;
        initializePointInGray(pt, gray, currentBgr);
    } else if (!m_prevGray.empty()) {
        initializePointInGray(pt, m_prevGray);
    }

    pt.pub.trajectoryPx.append(pt.pub.rawPosPx);
    pt.pub.trajectoryTsMs.append(m_lastTimestampMs >= 0 ? m_lastTimestampMs : 0);

    // 若手动点选位置落在某个已识别的 YOLO 目标框内，自动归入该目标组享受 YOLO 重锁
    if (!isReference && algo == TrackingAlgorithm::OpticalFlowHybrid) {
        const cv::Point clickPt(int(std::round(pt.pub.rawPosPx.x())), int(std::round(pt.pub.rawPosPx.y())));
        for (const auto &g : m_groups) {
            if (g.yoloClassId >= 0 && g.lastBox.width > 4 && g.lastBox.height > 4 && g.lastBox.contains(clickPt)) {
                pt.objectGroupId = g.groupId;
                pt.boxNormPos = QPointF(
                    std::clamp((pt.pub.rawPosPx.x() - g.lastBox.x) / double(g.lastBox.width), 0.08, 0.92),
                    std::clamp((pt.pub.rawPosPx.y() - g.lastBox.y) / double(g.lastBox.height), 0.08, 0.92));
                pt.hasBoxNormPos = true;
                break;
            }
        }
    }

    m_points.append(std::move(pt));
    return m_points.last().pub.id;
}

QVector<int> MultiPointTracker::addTargetsWithinMask(const cv::Mat &bgr, const cv::Mat &gray,
                                                     const cv::Rect &rect, const cv::Mat &fgMask,
                                                     TrackingAlgorithm algo, int maxCount)
{
    QVector<int> addedIds;
    if (rect.width < 8 || rect.height < 8 || maxCount <= 0)
        return addedIds;

    const cv::Mat crop = gray(rect);
    const bool hasMask = !fgMask.empty() && fgMask.size() == rect.size();

    auto isNearExisting = [&](const QPointF &cand) {
        for (const auto &existing : m_points) {
            if (existing.pub.valid && dist2D(existing.pub.rawPosPx, cand) < 10.0)
                return true;
        }
        return false;
    };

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
            const double lx = m.m10 / m.m00;
            const double ly = m.m01 / m.m00;
            if (hasMask) {
                const int ix = std::clamp(int(std::round(lx)), 0, fgMask.cols - 1);
                const int iy = std::clamp(int(std::round(ly)), 0, fgMask.rows - 1);
                if (fgMask.at<uchar>(iy, ix) == 0)
                    continue;
            }
            cands.push_back({QPointF(rect.x + lx, rect.y + ly), area});
        }
        std::sort(cands.begin(), cands.end(), [](const Candidate &a, const Candidate &b) {
            return a.area > b.area;
        });
        for (size_t i = 0; i < cands.size() && int(addedIds.size()) < maxCount; ++i) {
            if (!isNearExisting(cands[i].center))
                addedIds.append(addPoint(cands[i].center, algo, false, bgr));
        }
        return addedIds;
    }

    // 通用纹理模式（LK光流+模板）：语义分区关键特征点提取
    // 优先选取“顶部结构（如瓶盖）” + “中部高饱和纹理/商标”，过滤易抖动的透明反光底部与弱纹理杂点
    cv::Mat baseMask = hasMask ? fgMask : buildInnerEllipseMask(rect.size());
    const int baseFgPx = cv::countNonZero(baseMask);
    cv::Mat pickMask = baseMask;

    // 仅做轻度腐蚀（1~3px），既避开边缘背景，又不会把细窄的瓶盖/顶部结构腐蚀掉
    if (baseFgPx >= 120) {
        const int erodeR = std::clamp(std::min(rect.width, rect.height) / 24, 1, 3);
        const cv::Mat kernel = cv::getStructuringElement(
            cv::MORPH_ELLIPSE, cv::Size(2 * erodeR + 1, 2 * erodeR + 1));
        cv::Mat eroded;
        cv::erode(baseMask, eroded, kernel);
        if (cv::countNonZero(eroded) >= std::max(50, int(baseFgPx * 0.25)))
            pickMask = eroded;
    }

    const int poolLimit = std::max(maxCount * 8, 36);
    std::vector<cv::Point2f> corners;
    cv::goodFeaturesToTrack(crop, corners, poolLimit, 0.05, 8.0, pickMask);
    if (int(corners.size()) < std::min(2, maxCount)) {
        corners.clear();
        cv::goodFeaturesToTrack(crop, corners, poolLimit, 0.025, 8.0, pickMask);
    }
    if (corners.empty() && pickMask.data != baseMask.data) {
        cv::goodFeaturesToTrack(crop, corners, poolLimit, 0.025, 8.0, baseMask);
    }
    if (corners.empty())
        return addedIds;

    cv::cornerSubPix(crop, corners, cv::Size(5, 5), cv::Size(-1, -1),
                     cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 20, 0.01));

    // 计算前景距离图、角点响应图及彩色饱和度图（用于偏好印刷商标/彩色瓶盖、抑制白色高光与透明水体）
    cv::Mat distMap, eigMap, hsvCrop;
    cv::distanceTransform(baseMask, distMap, cv::DIST_L2, 3);
    cv::cornerMinEigenVal(crop, eigMap, 3);
    const bool hasColor = (!bgr.empty() && bgr.channels() == 3);
    if (hasColor)
        cv::cvtColor(bgr(rect), hsvCrop, cv::COLOR_BGR2HSV);

    // 计算前景实际竖直边界，以便划分顶部（瓶盖）/中部（商标）/下部
    int fgMinY = rect.height - 1, fgMaxY = 0;
    int fgMinX = rect.width - 1, fgMaxX = 0;
    for (int y = 0; y < baseMask.rows; ++y) {
        const uchar *row = baseMask.ptr<uchar>(y);
        for (int x = 0; x < baseMask.cols; ++x) {
            if (row[x]) {
                fgMinY = std::min(fgMinY, y);
                fgMaxY = std::max(fgMaxY, y);
                fgMinX = std::min(fgMinX, x);
                fgMaxX = std::max(fgMaxX, x);
            }
        }
    }
    if (fgMaxY <= fgMinY) {
        fgMinY = 0;
        fgMaxY = std::max(1, rect.height - 1);
    }
    if (fgMaxX <= fgMinX) {
        fgMinX = 0;
        fgMaxX = std::max(1, rect.width - 1);
    }
    const double fgH = double(std::max(1, fgMaxY - fgMinY));
    const double fgW = double(std::max(1, fgMaxX - fgMinX));
    const double minSpacing = std::clamp(0.20 * std::min(fgW, fgH), 14.0, 28.0);

    struct ScoredCorner {
        QPointF imgPos;
        double relY = 0.5;
        double score = 0.0;
    };
    std::vector<ScoredCorner> scored;
    scored.reserve(corners.size());

    for (const auto &c : corners) {
        const int ix = std::clamp(int(std::round(c.x)), 0, baseMask.cols - 1);
        const int iy = std::clamp(int(std::round(c.y)), 0, baseMask.rows - 1);
        if (baseMask.at<uchar>(iy, ix) == 0)
            continue;

        const double edgeDist = double(distMap.at<float>(iy, ix));
        const double eig = std::max(1e-6, double(eigMap.at<float>(iy, ix)));
        const double relY = std::clamp((double(iy) - fgMinY) / fgH, 0.0, 1.0);

        // 顶部区域（如瓶盖较窄）对距边缘距离要求适度放宽，中部要求更稳健落在主体内部
        const double depthNorm = (relY < 0.28) ? 5.0 : 9.0;
        const double depthWeight = 0.30 + 0.70 * std::min(1.0, edgeDist / depthNorm);

        // 局部 5×5 色彩饱和度与高光惩罚：高饱和印刷商标/彩色瓶盖加分，白色镜面反光/透明底部大幅降权
        double colorWeight = 1.0;
        if (hasColor) {
            const cv::Rect lr = clampRect(cv::Rect(ix - 2, iy - 2, 5, 5), hsvCrop.cols, hsvCrop.rows);
            const cv::Scalar meanHsv = cv::mean(hsvCrop(lr));
            const double sat = meanHsv[1];
            const double val = meanHsv[2];
            if (sat >= 42.0 && val >= 25.0 && val <= 238.0) {
                colorWeight = 1.35 + 0.65 * std::min(1.0, (sat - 42.0) / 110.0); // 偏好商标/瓶盖等彩色特征
            } else if (sat < 22.0 && val > 210.0) {
                colorWeight = 0.22; // 严惩透明塑料高光/白色反光面
            } else if (sat < 25.0) {
                colorWeight = 0.65;
            }
        }

        // 竖直区域先验：中部商标与顶部瓶盖优先，底部透明区降权
        double zonePrior = 1.0;
        if (relY >= 0.76)
            zonePrior = 0.35;

        scored.push_back({QPointF(rect.x + c.x, rect.y + c.y), relY, eig * depthWeight * colorWeight * zonePrior});
    }

    std::sort(scored.begin(), scored.end(), [](const ScoredCorner &a, const ScoredCorner &b) {
        return a.score > b.score;
    });

    QVector<QPointF> picked;
    auto tryPickFrom = [&](double minRelY, double maxRelY, int quota, double spacing) {
        int pickedHere = 0;
        for (const auto &sc : scored) {
            if (int(addedIds.size()) >= maxCount || pickedHere >= quota)
                break;
            if (sc.relY < minRelY || sc.relY > maxRelY)
                continue;
            if (isNearExisting(sc.imgPos))
                continue;
            bool tooClose = false;
            for (const auto &p : picked) {
                if (dist2D(p, sc.imgPos) < spacing) {
                    tooClose = true;
                    break;
                }
            }
            if (tooClose)
                continue;
            picked.append(sc.imgPos);
            const int newId = addPoint(sc.imgPos, algo, false, bgr);
            if (newId > 0) {
                addedIds.append(newId);
                ++pickedHere;
            }
        }
    };

    if (hasMask && fgH >= 36.0 && maxCount >= 2) {
        // 1) 顶部必要特征点（如瓶盖，最多取 1 个最强点）
        tryPickFrom(0.02, 0.28, 1, minSpacing);
        // 2) 中部核心特征区（如中间商标，取剩余名额，保持适当间距）
        const int midQuota = std::max(1, maxCount - int(addedIds.size()));
        tryPickFrom(0.28, 0.74, midQuota, minSpacing);
        // 3) 若中部/顶部未凑满，放宽区域兜底（适配下部才有纹理的物体或通用物体）
        if (int(addedIds.size()) < maxCount)
            tryPickFrom(0.0, 1.0, maxCount - int(addedIds.size()), std::max(12.0, minSpacing * 0.8));
    } else {
        tryPickFrom(0.0, 1.0, maxCount, std::max(12.0, minSpacing));
    }

    return addedIds;
}

void MultiPointTracker::registerObjectGroup(const QVector<int> &pointIds, const cv::Mat &bgr,
                                            int yoloClassId, const QString &yoloLabel,
                                            const cv::Rect &objBox, const cv::Mat &fullMask)
{
    if (pointIds.isEmpty())
        return;

    const int gid = m_nextGroupId++;
    QPointF centroid(0.0, 0.0);
    int cnt = 0;
    for (const auto &pt : m_points) {
        if (pointIds.contains(pt.pub.id)) {
            centroid += pt.pub.rawPosPx;
            ++cnt;
        }
    }
    if (cnt == 0)
        return;
    centroid /= double(cnt);

    TrackedObjectGroup grp;
    grp.groupId = gid;
    grp.yoloClassId = yoloClassId;
    grp.yoloLabel = yoloLabel;
    grp.lastBox = objBox;
    grp.lastYoloCheckMs = m_lastTimestampMs;
    grp.missedYoloCount = 0;
    if (!bgr.empty() && bgr.channels() == 3 && !fullMask.empty())
        grp.refSignature = extractColorSignature(bgr, fullMask, objBox, yoloClassId, yoloLabel);

    for (auto &pt : m_points) {
        if (!pointIds.contains(pt.pub.id))
            continue;
        pt.objectGroupId = gid;
        pt.groupRelOffsetPx = pt.pub.rawPosPx - centroid;
        if (yoloClassId >= 0 && objBox.width > 4 && objBox.height > 4) {
            pt.boxNormPos = QPointF(
                std::clamp((pt.pub.rawPosPx.x() - objBox.x) / double(objBox.width), 0.08, 0.92),
                std::clamp((pt.pub.rawPosPx.y() - objBox.y) / double(objBox.height), 0.08, 0.92));
            pt.hasBoxNormPos = true;
        }
    }
    m_groups.append(std::move(grp));
}

QVector<int> MultiPointTracker::addTargetsInRoi(const cv::Mat &bgr, const QRect &roi,
                                                TrackingAlgorithm algo, int maxCount,
                                                RoiDetectSummary *summaryOut)
{
    RoiDetectSummary summary;
    const int effectiveMax = (maxCount > 0) ? maxCount : m_config.maxKeyPointsPerObject;
    if (bgr.empty() || roi.width() < 8 || roi.height() < 8 || effectiveMax <= 0) {
        if (summaryOut) *summaryOut = summary;
        return {};
    }

    cv::Mat gray;
    if (bgr.channels() == 3)
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    else
        gray = bgr;

    const cv::Rect rect = clampRect(cv::Rect(roi.x(), roi.y(), roi.width(), roi.height()), gray.cols, gray.rows);
    if (rect.width < 8 || rect.height < 8) {
        if (summaryOut) *summaryOut = summary;
        return {};
    }

    cv::Mat fgMask;
    int matchedYoloClass = -1;
    QString matchedYoloLabel;
    cv::Rect matchedBox = rect;
    cv::Mat matchedFullMask;

    // 1. 优先尝试 YOLOv8-Seg 实例分割获取前景物体像素级掩膜（过小选框跳过重型推理）
    if (bgr.channels() == 3 && rect.width >= 24 && rect.height >= 24) {
        const auto instances = YoloSegmenter::instance().segment(bgr, 0.16f);
        const int matchIdx = YoloSegmenter::matchBestForRoi(instances, rect);
        if (matchIdx >= 0) {
            const auto &inst = instances[matchIdx];
            fgMask = inst.mask(rect).clone();
            matchedYoloClass = inst.classId;
            matchedYoloLabel = inst.classNameZh;
            matchedBox = inst.box;
            matchedFullMask = inst.mask;
            summary.usedYoloSeg = true;
            summary.detectedLabel = QStringLiteral("%1 %2%")
                                        .arg(inst.classNameZh)
                                        .arg(int(std::round(inst.confidence * 100.0f)));
            summary.contourPx = inst.contour;
        }
    }

    // 2. 若未命中 COCO 已知类别且为通用纹理模式，自动降级为轻量 GrabCut 前景抠图（失败再退回内缩椭圆掩膜）
    if (fgMask.empty() && algo == TrackingAlgorithm::OpticalFlowHybrid) {
        cv::Mat gcMask;
        QVector<QPointF> gcContour;
        if (estimateGrabCutMask(bgr, rect, &gcMask, &gcContour)) {
            fgMask = gcMask;
            summary.usedGrabCut = true;
            summary.detectedLabel = QStringLiteral("前景抠图");
            summary.contourPx = gcContour;
        }
    }

    // 生成跨摄像头目标外观指纹（类别 + 高饱和 HSV/Hue 直方图 + 主色相 + 外接框高宽比）
    if (bgr.channels() == 3) {
        cv::Mat sigFullMask = matchedFullMask;
        if (sigFullMask.empty()) {
            sigFullMask = cv::Mat::zeros(bgr.size(), CV_8UC1);
            const cv::Mat local = fgMask.empty() ? buildInnerEllipseMask(rect.size()) : fgMask;
            local.copyTo(sigFullMask(rect));
        }
        summary.signature = extractColorSignature(bgr, sigFullMask, matchedBox, matchedYoloClass, matchedYoloLabel);
    }

    summary.addedIds = addTargetsWithinMask(bgr, gray, rect, fgMask, algo, effectiveMax);
    if (!summary.addedIds.isEmpty())
        registerObjectGroup(summary.addedIds, bgr, matchedYoloClass, matchedYoloLabel, matchedBox, matchedFullMask);
    if (summaryOut)
        *summaryOut = summary;
    return summary.addedIds;
}

RoiDetectSummary MultiPointTracker::autoDetectPrimaryObject(const cv::Mat &bgr,
                                                            TrackingAlgorithm algo, int maxCount)
{
    RoiDetectSummary summary;
    const int effectiveMax = (maxCount > 0) ? maxCount : m_config.maxKeyPointsPerObject;
    if (bgr.empty() || bgr.channels() != 3 || effectiveMax <= 0)
        return summary;

    const auto instances = YoloSegmenter::instance().segment(bgr, 0.25f);
    const int bestIdx = YoloSegmenter::pickPrimaryTarget(instances, bgr.size());
    if (bestIdx < 0)
        return summary;

    const auto &inst = instances[bestIdx];
    const cv::Rect rect = clampRect(inst.box, bgr.cols, bgr.rows);
    if (rect.width < 8 || rect.height < 8)
        return summary;

    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    const cv::Mat fgMask = inst.mask(rect).clone();

    summary.usedYoloSeg = true;
    summary.detectedLabel = QStringLiteral("%1 %2%")
                                .arg(inst.classNameZh)
                                .arg(int(std::round(inst.confidence * 100.0f)));
    summary.contourPx = inst.contour;
    summary.signature = extractColorSignature(bgr, inst.mask, inst.box, inst.classId, inst.classNameZh);

    summary.addedIds = addTargetsWithinMask(bgr, gray, rect, fgMask, algo, effectiveMax);
    if (!summary.addedIds.isEmpty())
        registerObjectGroup(summary.addedIds, bgr, inst.classId, inst.classNameZh, inst.box, inst.mask);
    return summary;
}

RoiDetectSummary MultiPointTracker::lockTargetBySignature(const cv::Mat &bgr, const TargetSignature &sig,
                                                          TrackingAlgorithm algo, int maxCount,
                                                          bool clearExistingTargets)
{
    RoiDetectSummary summary;
    const int effectiveMax = (maxCount > 0) ? maxCount : m_config.maxKeyPointsPerObject;
    if (bgr.empty() || bgr.channels() != 3 || !sig.valid || effectiveMax <= 0)
        return summary;

    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

    // 路径 1：基于 YOLO-Seg 类别 + 严格色相交集与主色相匹配，精准锁定对侧画面中的同一目标，绝不误锁异色同类物体
    const auto instances = YoloSegmenter::instance().segment(bgr, 0.14f);
    if (!instances.isEmpty()) {
        int bestIdx = -1;
        double bestScore = -1.0;
        double bestColorSim = 0.0;

        for (int i = 0; i < instances.size(); ++i) {
            const auto &inst = instances[i];
            if (inst.mask.empty() || inst.box.width < 10 || inst.box.height < 10)
                continue;
            const bool sameClass = (sig.yoloClassId >= 0 && inst.classId == sig.yoloClassId);
            if (sig.yoloClassId >= 0 && !sameClass && inst.isBackgroundFurniture)
                continue;

            bool rejectedByColor = false;
            const TargetSignature candSig = extractColorSignature(bgr, inst.mask, inst.box, inst.classId, inst.classNameZh);
            const double colorSim = matchColorSimilarity(sig, candSig, &rejectedByColor);
            if (rejectedByColor)
                continue; // 颜色不匹配直接硬拒绝（例如紫瓶移出后绝不锁到黄瓶上）

            const double candAr = double(std::max(1, inst.box.height)) / double(std::max(1, inst.box.width));
            const double arSim = std::min(candAr, std::max(0.1, sig.aspectRatio)) /
                                 std::max(candAr, std::max(0.1, sig.aspectRatio));

            if (!sameClass && colorSim < 0.50)
                continue;
            const double score = (sameClass ? 1.25 : 0.0) + 1.80 * colorSim + 0.25 * arSim + 0.15 * double(inst.confidence);
            if (score > bestScore) {
                bestScore = score;
                bestIdx = i;
                bestColorSim = colorSim;
            }
        }

        if (bestIdx >= 0) {
            if (clearExistingTargets)
                clearTargetPointsKeepRef();
            const auto &inst = instances[bestIdx];
            const cv::Rect rect = clampRect(inst.box, bgr.cols, bgr.rows);
            const cv::Mat fgMask = inst.mask(rect).clone();
            summary.usedYoloSeg = true;
            summary.detectedLabel = QStringLiteral("%1 %2%")
                                        .arg(inst.classNameZh)
                                        .arg(int(std::round(inst.confidence * 100.0f)));
            summary.contourPx = inst.contour;
            summary.matchConfidence = std::clamp(bestColorSim, 0.0, 1.0);
            summary.signature = sig;
            summary.addedIds = addTargetsWithinMask(bgr, gray, rect, fgMask, algo, effectiveMax);
            if (!summary.addedIds.isEmpty())
                registerObjectGroup(summary.addedIds, bgr, inst.classId, inst.classNameZh, inst.box, inst.mask);
            return summary;
        }
    }

    // 若源目标是已知 YOLO 类别（如水瓶）且 YOLO 可用却未命中任何同色同类物体，直接返回未找到，避免误锁异色杂物
    if (sig.yoloClassId >= 0 && YoloSegmenter::instance().isAvailable())
        return summary;

    // 路径 2：非 COCO 物体兜底——基于源目标 HSV 颜色直方图反向投影定位匹配前景团块，并做二次颜色指纹复核
    if (!sig.colorHist.empty()) {
        cv::Mat hsv;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
        const int channels[] = {0, 1};
        const float hRange[] = {0.0f, 180.0f};
        const float sRange[] = {0.0f, 256.0f};
        const float *ranges[] = {hRange, sRange};
        cv::Mat backproj;
        cv::calcBackProject(&hsv, 1, channels, sig.colorHist, backproj, ranges, 255.0, true);
        cv::GaussianBlur(backproj, backproj, cv::Size(9, 9), 2.0);

        cv::Mat satMask;
        cv::inRange(hsv, cv::Scalar(0, 42, 25), cv::Scalar(180, 255, 242), satMask);
        cv::bitwise_and(backproj, satMask, backproj);

        double maxV = 0.0;
        cv::minMaxLoc(backproj, nullptr, &maxV);
        if (maxV >= 15.0) {
            cv::Mat bin;
            cv::threshold(backproj, bin, std::max(10.0, maxV * 0.38), 255, cv::THRESH_BINARY);
            cv::morphologyEx(bin, bin, cv::MORPH_CLOSE,
                             cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(11, 11)));
            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            double bestArea = 0.0;
            cv::Rect bestRect;
            int bestCIdx = -1;
            double bestSim = 0.0;
            for (size_t i = 0; i < contours.size(); ++i) {
                const double a = cv::contourArea(contours[i]);
                if (a < 180.0 || a > 0.65 * double(bgr.cols * bgr.rows))
                    continue;
                const cv::Rect r = cv::boundingRect(contours[i]);
                if (r.width < 12 || r.height < 12)
                    continue;
                cv::Mat candMask = cv::Mat::zeros(bgr.size(), CV_8UC1);
                cv::drawContours(candMask, contours, int(i), cv::Scalar(255), cv::FILLED);
                bool rejected = false;
                const TargetSignature candSig = extractColorSignature(bgr, candMask, r);
                const double sim = matchColorSimilarity(sig, candSig, &rejected);
                if (rejected)
                    continue;
                if (a > bestArea) {
                    bestArea = a;
                    bestRect = r;
                    bestCIdx = int(i);
                    bestSim = sim;
                }
            }
            if (bestCIdx >= 0) {
                if (clearExistingTargets)
                    clearTargetPointsKeepRef();
                cv::Mat fullMask = cv::Mat::zeros(bgr.size(), CV_8UC1);
                cv::drawContours(fullMask, contours, bestCIdx, cv::Scalar(255), cv::FILLED);
                const cv::Rect rect = clampRect(bestRect, bgr.cols, bgr.rows);
                summary.usedGrabCut = true;
                summary.detectedLabel = QStringLiteral("颜色匹配目标");
                summary.matchConfidence = std::clamp(bestSim, 0.0, 1.0);
                summary.signature = sig;
                for (const auto &pt : contours[bestCIdx])
                    summary.contourPx.append(QPointF(pt.x, pt.y));
                summary.addedIds = addTargetsWithinMask(bgr, gray, rect, fullMask(rect).clone(), algo, effectiveMax);
                if (!summary.addedIds.isEmpty())
                    registerObjectGroup(summary.addedIds, bgr, -1, summary.detectedLabel, rect, fullMask);
            }
        }
    }

    return summary;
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

QVector<int> MultiPointTracker::removeLostPoints()
{
    QVector<int> removed;
    for (int i = m_points.size() - 1; i >= 0; --i) {
        if (!m_points[i].pub.valid) {
            removed.append(m_points[i].pub.id);
            m_points.removeAt(i);
        }
    }
    if (!removed.isEmpty() && m_lastTimestampMs >= 0)
        recomputeMetrics(m_lastTimestampMs);
    return removed;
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
    m_groups.clear();
}

void MultiPointTracker::clearTargetPointsKeepRef()
{
    for (int i = m_points.size() - 1; i >= 0; --i) {
        if (!m_points[i].pub.isReference)
            m_points.removeAt(i);
    }
    m_groups.clear();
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
        pt.pub.pathLength = 0.0;
        pt.pub.maxDisplacement = 0.0;
        pt.pub.speed = 0.0;
        pt.pub.motionAngleDeg = 0.0;
        pt.pub.hasMotionDirection = false;
        pt.pub.isMoving = false;
        pt.pub.alarmed = false;
        pt.pub.trajectoryPx = {pt.pub.rawPosPx};
        pt.pub.trajectoryTsMs = {m_lastTimestampMs >= 0 ? m_lastTimestampMs : 0};
        pt.lastPathAnchorPx = pt.pub.rawPosPx;
        pt.history.clear();
        pt.historyPx.clear();
        if (!m_prevGray.empty() && pt.pub.algorithm == TrackingAlgorithm::OpticalFlowHybrid) {
            pt.refPatchBias = QPointF(0.0, 0.0);
            if (extractSubpixPatch(m_prevGray, pt.pub.baselinePosPx, kPatchRadius, &pt.refPatch)) {
                pt.livePatch = pt.refPatch.clone();
                QPointF selfMatch;
                if (recoverByPatch(m_prevGray, pt.refPatch, pt.pub.baselinePosPx, 2.0, 0.85, &selfMatch, nullptr)) {
                    const QPointF bias = pt.pub.baselinePosPx - selfMatch;
                    if (dist2D(bias, QPointF(0.0, 0.0)) <= 1.0)
                        pt.refPatchBias = bias;
                }
            }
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

void MultiPointTracker::initializePointInGray(InternalPoint &pt, const cv::Mat &gray, const cv::Mat &bgr)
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
        pt.refPatchBias = QPointF(0.0, 0.0);
        if (extractSubpixPatch(gray, pos, kPatchRadius, &pt.refPatch)) {
            pt.livePatch = pt.refPatch.clone();
            QPointF selfMatch;
            if (recoverByPatch(gray, pt.refPatch, pos, 2.0, 0.85, &selfMatch, nullptr)) {
                const QPointF bias = pos - selfMatch;
                if (dist2D(bias, QPointF(0.0, 0.0)) <= 1.0)
                    pt.refPatchBias = bias;
            }
        }
        extractLocalPatchHue(bgr, pos, &pt.refPatchChromatic, &pt.refPatchHue);
        pt.lastRefCorr = 1.0;
    }

    pt.pub.baselinePosPx = pos;
    pt.pub.rawPosPx = pos;
    pt.pub.compensatedPosPx = pos;
    pt.lastValidPx = pos;
    pt.smoothedPx = pos;
    pt.lastPathAnchorPx = pos;
    pt.initializedInImage = true;
}

void MultiPointTracker::updateLivePatch(InternalPoint &pt, const cv::Mat &gray, bool forceReplace)
{
    if (gray.empty() || pt.pub.algorithm != TrackingAlgorithm::OpticalFlowHybrid)
        return;
    cv::Mat curr;
    if (!extractSubpixPatch(gray, pt.lastValidPx, kPatchRadius, &curr))
        return;

    if (forceReplace || pt.livePatch.empty() || pt.livePatch.size() != curr.size()) {
        pt.livePatch = curr.clone();
    } else {
        // 缓和自适应更新外观模板（应对水瓶靠近变大、光照和塑料反光变化）
        cv::addWeighted(pt.livePatch, 0.85, curr, 0.15, 0.0, pt.livePatch);
    }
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

bool MultiPointTracker::recoverByPatch(const cv::Mat &gray, const cv::Mat &patch,
                                       const QPointF &centerHint, double searchRadius, double minCorr,
                                       QPointF *outPos, double *outQuality) const
{
    if (patch.empty() || gray.cols < patch.cols || gray.rows < patch.rows)
        return false;
    const int halfW = patch.cols / 2;
    const int halfH = patch.rows / 2;
    const int rPx = int(std::ceil(searchRadius));
    const cv::Rect searchRect = clampRect(
        cv::Rect(int(std::round(centerHint.x())) - rPx - halfW,
                 int(std::round(centerHint.y())) - rPx - halfH,
                 2 * (rPx + halfW) + 1, 2 * (rPx + halfH) + 1),
        gray.cols, gray.rows);
    if (searchRect.width < patch.cols + 2 || searchRect.height < patch.rows + 2)
        return false;

    cv::Mat resp;
    cv::matchTemplate(gray(searchRect), patch, resp, cv::TM_CCOEFF_NORMED);
    double maxVal = 0.0;
    cv::Point maxLoc;
    cv::minMaxLoc(resp, nullptr, &maxVal, nullptr, &maxLoc);
    if (maxVal < minCorr)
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

bool MultiPointTracker::recoverByTemplate(const cv::Mat &gray, const InternalPoint &pt,
                                          const QPointF &centerHint, double searchRadius,
                                          QPointF *outPos, double *outQuality) const
{
    if (recoverByPatch(gray, pt.livePatch, centerHint, searchRadius, 0.66, outPos, outQuality))
        return true;
    if (recoverByPatch(gray, pt.refPatch, centerHint, searchRadius, 0.68, outPos, outQuality)) {
        if (outPos) *outPos += pt.refPatchBias;
        return true;
    }
    return false;
}

void MultiPointTracker::runYoloRelockIfNeeded(const cv::Mat &bgr, const cv::Mat &gray, qint64 timestampMs)
{
    if (bgr.empty() || bgr.channels() != 3 || m_groups.isEmpty() || timestampMs < 0)
        return;

    // 清理已无任何成员点的空组，并检查哪些 YOLO 目标组需要触发重锁或在场防粘背景校验
    QVector<int> triggeredGroupIndices;
    for (int gi = m_groups.size() - 1; gi >= 0; --gi) {
        auto &grp = m_groups[gi];
        int members = 0, validCnt = 0, lostCnt = 0, maxLost = 0;
        double sumRefCorr = 0.0;
        for (const auto &pt : m_points) {
            if (pt.objectGroupId != grp.groupId || pt.pub.isReference)
                continue;
            ++members;
            if (pt.pub.valid) {
                ++validCnt;
                sumRefCorr += pt.lastRefCorr;
            } else {
                ++lostCnt;
                maxLost = std::max(maxLost, pt.pub.lostFrames);
            }
        }
        if (members == 0) {
            m_groups.removeAt(gi);
            continue;
        }
        if (grp.yoloClassId < 0)
            continue;

        const qint64 sinceLast = (grp.lastYoloCheckMs >= 0) ? (timestampMs - grp.lastYoloCheckMs) : 100000;
        const double avgRefCorr = (validCnt > 0) ? (sumRefCorr / double(validCnt)) : 0.0;
        // 仅在测点已丢失（等待目标返回）或外观相关度异常偏低时才低频调用 YOLO，
        // 正常健康跟踪时完全靠每帧 <0.05ms 的 ZNCC + 色相校验，保持 2~3ms 流畅帧率
        const bool needRecovery = (lostCnt > 0) &&
            ((validCnt == 0 && sinceLast >= 950) || (validCnt > 0 && maxLost >= 3 && sinceLast >= 1400));
        const bool needLowConfCheck = (lostCnt == 0 && validCnt > 0 && avgRefCorr < 0.48 && sinceLast >= 1600);
        if (needRecovery || needLowConfCheck)
            triggeredGroupIndices.append(gi);
    }

    if (triggeredGroupIndices.isEmpty())
        return;

    bool ranYolo = false;
    const auto instances = YoloSegmenter::instance().trySegment(bgr, &ranYolo, 0.16f);
    if (!ranYolo)
        return; // 另一路通道正在占用模型，本帧立刻跳过不阻塞视频流畅度
    for (int gi : triggeredGroupIndices) {
        auto &grp = m_groups[gi];
        grp.lastYoloCheckMs = timestampMs;

        const double diag = std::max(1.0, std::hypot(double(bgr.cols), double(bgr.rows)));
        const QPointF prevCenter(grp.lastBox.x + grp.lastBox.width * 0.5,
                                 grp.lastBox.y + grp.lastBox.height * 0.5);

        int bestInstIdx = -1;
        double bestScore = -1.0;

        for (int i = 0; i < instances.size(); ++i) {
            const auto &inst = instances[i];
            if (inst.classId != grp.yoloClassId || inst.mask.empty())
                continue;

            // 1. 严格颜色指纹硬门控（紫瓶移出屏幕后绝不允许跨色锁定画面中的黄瓶！）
            double colorSim = 0.5;
            if (grp.refSignature.valid) {
                bool rejectedByColor = false;
                const TargetSignature candSig = extractColorSignature(bgr, inst.mask, inst.box, inst.classId, inst.classNameZh);
                colorSim = matchColorSimilarity(grp.refSignature, candSig, &rejectedByColor);
                if (rejectedByColor)
                    continue; // 颜色不匹配无条件跳过，无论位置多近或是否有残留点
            }

            // 2. 统计当前存活的同组点落在候选物体掩膜内的比例
            int validMembers = 0, insideCount = 0;
            for (const auto &pt : m_points) {
                if (pt.objectGroupId != grp.groupId || !pt.pub.valid || pt.pub.isReference)
                    continue;
                ++validMembers;
                const int px = std::clamp(int(std::round(pt.lastValidPx.x())), 0, inst.mask.cols - 1);
                const int py = std::clamp(int(std::round(pt.lastValidPx.y())), 0, inst.mask.rows - 1);
                if (inst.mask.at<uchar>(py, px) > 0)
                    ++insideCount;
            }
            const double anchorScore = (validMembers > 0) ? (1.8 * double(insideCount) / double(validMembers)) : 0.0;

            // 3. 空间临近度
            const QPointF candCenter(inst.box.x + inst.box.width * 0.5, inst.box.y + inst.box.height * 0.5);
            const double proxScore = std::max(0.0, 1.0 - dist2D(candCenter, prevCenter) / (0.65 * diag));

            const double totalScore = anchorScore + 1.40 * colorSim + 0.30 * proxScore + 0.15 * double(inst.confidence);
            if (totalScore > bestScore) {
                bestScore = totalScore;
                bestInstIdx = i;
            }
        }

        // 未在当前画面找到任何同类别且颜色匹配的真实目标 -> 判定目标已离开画面，强制清除残留假点！
        if (bestInstIdx < 0 || bestScore < 0.55) {
            grp.missedYoloCount++;
            double sumRefCorr = 0.0;
            int validCnt = 0;
            for (const auto &pt : m_points) {
                if (pt.objectGroupId == grp.groupId && pt.pub.valid && !pt.pub.isReference) {
                    sumRefCorr += pt.lastRefCorr;
                    ++validCnt;
                }
            }
            const double avgRefCorr = (validCnt > 0) ? (sumRefCorr / double(validCnt)) : 0.0;
            if (validCnt > 0 && (grp.missedYoloCount >= 2 || avgRefCorr < 0.58)) {
                for (auto &pt : m_points) {
                    if (pt.objectGroupId == grp.groupId && !pt.pub.isReference) {
                        pt.pub.valid = false;
                        pt.pub.lostFrames = std::max(pt.pub.lostFrames + 1, 2);
                        pt.pub.speed = 0.0;
                        pt.pub.isMoving = false;
                        pt.pub.alarmed = false;
                        pt.pub.trajectoryPx.clear();
                        pt.pub.trajectoryTsMs.clear();
                    }
                }
            }
            continue;
        }

        grp.missedYoloCount = 0;
        const auto &inst = instances[bestInstIdx];
        grp.lastBox = inst.box;

        // 轻度内缩掩膜，确保重锁的点落在物体内部而不是边缘上
        cv::Mat safeMask = inst.mask;
        const int erodeR = std::clamp(std::min(inst.box.width, inst.box.height) / 22, 1, 3);
        cv::Mat eroded;
        cv::erode(inst.mask, eroded,
                  cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * erodeR + 1, 2 * erodeR + 1)));
        if (cv::countNonZero(eroded) >= 40)
            safeMask = eroded;

        // 重算该组刚体相对偏移与重锁丢失点 / 拉回滑出背景的点
        QPointF groupCentroid(0.0, 0.0);
        int groupCnt = 0;

        for (auto &pt : m_points) {
            if (pt.objectGroupId != grp.groupId || pt.pub.isReference ||
                pt.pub.algorithm != TrackingAlgorithm::OpticalFlowHybrid)
                continue;

            const double nx = pt.hasBoxNormPos ? pt.boxNormPos.x() : 0.5;
            const double ny = pt.hasBoxNormPos ? pt.boxNormPos.y() : 0.5;
            const QPointF yoloPred = snapPointInsideMask(
                QPointF(inst.box.x + nx * inst.box.width, inst.box.y + ny * inst.box.height),
                safeMask, inst.box);

            if (!pt.pub.valid) {
                QPointF recovered;
                double qual = 0.0;
                bool matchedByPatch = recoverByPatch(gray, pt.refPatch, yoloPred, 26.0, 0.58, &recovered, &qual);
                if (matchedByPatch)
                    recovered += pt.refPatchBias;
                else
                    matchedByPatch = recoverByPatch(gray, pt.livePatch, yoloPred, 26.0, 0.58, &recovered, &qual);

                if (matchedByPatch) {
                    const int rx = std::clamp(int(std::round(recovered.x())), 0, inst.mask.cols - 1);
                    const int ry = std::clamp(int(std::round(recovered.y())), 0, inst.mask.rows - 1);
                    if (inst.mask.at<uchar>(ry, rx) == 0)
                        matchedByPatch = false;
                }

                QPointF finalPos = matchedByPatch ? recovered : yoloPred;
                if (!matchedByPatch) {
                    const cv::Rect localRoi = clampRect(
                        cv::Rect(int(std::round(yoloPred.x())) - 10, int(std::round(yoloPred.y())) - 10, 21, 21),
                        gray.cols, gray.rows);
                    if (localRoi.width >= 9 && localRoi.height >= 9) {
                        std::vector<cv::Point2f> corners;
                        cv::goodFeaturesToTrack(gray(localRoi), corners, 1, 0.04, 4.0, safeMask(localRoi));
                        if (!corners.empty()) {
                            cv::cornerSubPix(gray(localRoi), corners, cv::Size(3, 3), cv::Size(-1, -1),
                                             cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 12, 0.02));
                            finalPos = QPointF(localRoi.x + corners[0].x, localRoi.y + corners[0].y);
                        }
                    }
                    qual = 0.72;
                }

                pt.lastValidPx = finalPos;
                pt.smoothedPx = finalPos;
                pt.pub.rawPosPx = finalPos;
                pt.pub.valid = true;
                pt.pub.lostFrames = 0;
                pt.pub.quality = qual;
                pt.lastRefCorr = qual;
                updateLivePatch(pt, gray, true);
            } else {
                // 漂移检查：若点已滑出物体掩膜外（粘到了背景地板/纸箱），立刻拉回到真实目标内部
                const int px = std::clamp(int(std::round(pt.lastValidPx.x())), 0, inst.mask.cols - 1);
                const int py = std::clamp(int(std::round(pt.lastValidPx.y())), 0, inst.mask.rows - 1);
                if (inst.mask.at<uchar>(py, px) == 0) {
                    const QPointF snapped = snapPointInsideMask(pt.lastValidPx, safeMask, inst.box);
                    if (dist2D(pt.lastValidPx, snapped) > 5.0) {
                        pt.lastValidPx = yoloPred;
                        pt.smoothedPx = yoloPred;
                        pt.pub.rawPosPx = yoloPred;
                        updateLivePatch(pt, gray, true);
                    }
                } else {
                    if (inst.box.width > 4 && inst.box.height > 4) {
                        pt.boxNormPos = QPointF(
                            std::clamp((pt.lastValidPx.x() - inst.box.x) / double(inst.box.width), 0.08, 0.92),
                            std::clamp((pt.lastValidPx.y() - inst.box.y) / double(inst.box.height), 0.08, 0.92));
                        pt.hasBoxNormPos = true;
                    }
                }
            }
            groupCentroid += pt.lastValidPx;
            ++groupCnt;
        }

        if (groupCnt > 0) {
            groupCentroid /= double(groupCnt);
            for (auto &pt : m_points) {
                if (pt.objectGroupId == grp.groupId && pt.pub.valid && !pt.pub.isReference)
                    pt.groupRelOffsetPx = pt.lastValidPx - groupCentroid;
            }
        }
    }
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
            initializePointInGray(pt, gray, bgr);
    }

    // 1. 批量处理双向 LK 光流监测点（扩大 25×25 4 层金字塔以适应手推较快位移与轻微运动模糊）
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
        const cv::Size winSize(25, 25);
        const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);

        cv::calcOpticalFlowPyrLK(m_prevGray, gray, prevPts, nextPts, statusFwd, errFwd, winSize, 4, criteria);
        cv::calcOpticalFlowPyrLK(gray, m_prevGray, nextPts, backPts, statusBwd, errBwd, winSize, 4, criteria);

        for (size_t k = 0; k < lkIndices.size(); ++k) {
            auto &pt = m_points[lkIndices[k]];
            const cv::Point2f &np = nextPts[k];
            const double fbErr = std::hypot(prevPts[k].x - backPts[k].x, prevPts[k].y - backPts[k].y);
            const bool inBounds = (np.x >= 4.0f && np.y >= 4.0f && np.x < gray.cols - 4 && np.y < gray.rows - 4);
            bool accepted = false;
            QPointF pos(np.x, np.y);
            double qual = 0.0;
            double refCorr = 0.0;

            if (statusFwd[k] && statusBwd[k] && inBounds) {
                if (fbErr <= 2.4) {
                    accepted = true;
                    qual = std::clamp(1.0 - fbErr / 3.2, 0.25, 1.0);
                } else if (fbErr <= 4.0) {
                    // 轻微运动模糊宽容分支：若局部模板相关度仍高则不判丢失
                    QPointF confirmed;
                    double corrQ = 0.0;
                    if (recoverByPatch(gray, pt.livePatch, pos, 5.0, 0.62, &confirmed, &corrQ)) {
                        pos = confirmed;
                        qual = corrQ;
                        accepted = true;
                    } else if (recoverByPatch(gray, pt.refPatch, pos, 5.0, 0.65, &confirmed, &corrQ)) {
                        pos = confirmed + pt.refPatchBias;
                        qual = corrQ;
                        accepted = true;
                    }
                }
            }

            // 关键防粘背景校验：即使 LK 光流在静止背景(纸箱/地板)上 fbErr=0，
            // 也必须验证当前外观模板 ZNCC 与初始局部色相是否仍与目标一致，不一致立刻判丢失！
            if (accepted && !pt.refPatch.empty()) {
                cv::Mat currPatch;
                if (extractSubpixPatch(gray, pos, kPatchRadius, &currPatch)) {
                    refCorr = normalizedPatchCorr(currPatch, pt.refPatch);
                    const double liveCorr = normalizedPatchCorr(currPatch, pt.livePatch);
                    const bool colorOk = localPatchColorMatches(bgr, pos, pt.refPatchChromatic, pt.refPatchHue);

                    if (refCorr < 0.35 && liveCorr < 0.48) {
                        accepted = false; // 纹理完全变成背景（纸箱/地板），立即判定丢失
                    } else if (pt.refPatchChromatic && !colorOk && refCorr < 0.58) {
                        accepted = false; // 彩色商标/瓶盖局部色相丢失或变色，立即判定丢失
                    } else {
                        qual = std::min(qual, std::max(refCorr, liveCorr));
                    }
                }
            }

            if (accepted) {
                // 若与基准模板在极小窗高度相关，则做防漂移精化（附带自匹配零偏补偿，彻底消除静止微漂）
                QPointF anchored;
                double corrQual = 0.0;
                if (recoverByPatch(gray, pt.refPatch, pos, 3.0, 0.86, &anchored, &corrQual)) {
                    anchored += pt.refPatchBias;
                    pos = QPointF(0.65 * pos.x() + 0.35 * anchored.x(),
                                  0.65 * pos.y() + 0.35 * anchored.y());
                    qual = std::max(qual, corrQual);
                    refCorr = std::max(refCorr, corrQual);
                }
                pt.lastValidPx = pos;
                pt.pub.valid = true;
                pt.pub.lostFrames = 0;
                pt.pub.quality = qual;
                pt.lastRefCorr = refCorr;
                // 仅在仍与初始基准模板高度吻合且颜色一致时才微调 livePatch，杜绝模板被背景纸箱/地板污染
                if (refCorr >= 0.52 && localPatchColorMatches(bgr, pos, pt.refPatchChromatic, pt.refPatchHue))
                    updateLivePatch(pt, gray, false);
            } else {
                pt.pub.valid = false;
                pt.pub.lostFrames++;
                pt.lastRefCorr = 0.0;
            }
        }
    }

    // 2. 同目标刚体同伴预测 + 扩大半径局部模板重找（附带颜色与高置信度校验，严禁误吸背景/异色瓶）
    for (int i = 0; i < m_points.size(); ++i) {
        auto &pt = m_points[i];
        if (pt.pub.algorithm == TrackingAlgorithm::OpticalFlowHybrid) {
            if (!pt.pub.valid) {
                bool recoveredOk = false;
                QPointF recovered;
                double qual = 0.0;

                // 2a. 若同目标组有高置信存活同伴点，先根据刚体相对偏移直接预测当前坐标并精准搜索
                if (pt.objectGroupId > 0) {
                    std::vector<double> predXs, predYs;
                    for (int j = 0; j < m_points.size(); ++j) {
                        const auto &sib = m_points[j];
                        if (j == i || sib.objectGroupId != pt.objectGroupId || !sib.pub.valid ||
                            sib.pub.isReference || sib.lastRefCorr < 0.48)
                            continue;
                        const QPointF p = sib.lastValidPx + (pt.groupRelOffsetPx - sib.groupRelOffsetPx);
                        predXs.push_back(p.x());
                        predYs.push_back(p.y());
                    }
                    if (!predXs.empty()) {
                        const QPointF sibPred(medianDouble(predXs), medianDouble(predYs));
                        if (recoverByPatch(gray, pt.refPatch, sibPred, 28.0, 0.65, &recovered, &qual)) {
                            recovered += pt.refPatchBias;
                            if (localPatchColorMatches(bgr, recovered, pt.refPatchChromatic, pt.refPatchHue))
                                recoveredOk = true;
                        } else if (recoverByPatch(gray, pt.livePatch, sibPred, 28.0, 0.65, &recovered, &qual) &&
                                   localPatchColorMatches(bgr, recovered, pt.refPatchChromatic, pt.refPatchHue)) {
                            recoveredOk = true;
                        }
                    }
                }

                // 2b. 常规扩大半径搜索（长时丢失点降频以保流畅，必须通过基准/外观颜色校验）
                if (!recoveredOk) {
                    const bool shouldSearch = (pt.pub.lostFrames <= 10) || (pt.pub.lostFrames % 5 == 0);
                    if (shouldSearch) {
                        if (recoverByTemplate(gray, pt, pt.lastValidPx, 52.0, &recovered, &qual) &&
                            localPatchColorMatches(bgr, recovered, pt.refPatchChromatic, pt.refPatchHue)) {
                            recoveredOk = true;
                        } else if (recoverByTemplate(gray, pt, pt.pub.baselinePosPx, 36.0, &recovered, &qual) &&
                                   localPatchColorMatches(bgr, recovered, pt.refPatchChromatic, pt.refPatchHue)) {
                            recoveredOk = true;
                        }
                    }
                }

                if (recoveredOk) {
                    pt.lastValidPx = recovered;
                    pt.smoothedPx = recovered;
                    pt.pub.valid = true;
                    pt.pub.lostFrames = 0;
                    pt.pub.quality = qual;
                    pt.lastRefCorr = qual;
                    updateLivePatch(pt, gray, false);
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
    }

    // 3. 更新各目标组的大致边框位置（跟随存活点移动），并在丢失/移动时按需触发 YOLO-Seg 兜底重锁
    for (auto &grp : m_groups) {
        if (grp.lastBox.width <= 0 || grp.lastBox.height <= 0)
            continue;
        std::vector<double> dxList, dyList;
        for (const auto &pt : m_points) {
            if (pt.objectGroupId == grp.groupId && pt.pub.valid && pt.hasBoxNormPos && !pt.pub.isReference) {
                const double expectX = grp.lastBox.x + pt.boxNormPos.x() * grp.lastBox.width;
                const double expectY = grp.lastBox.y + pt.boxNormPos.y() * grp.lastBox.height;
                dxList.push_back(pt.lastValidPx.x() - expectX);
                dyList.push_back(pt.lastValidPx.y() - expectY);
            }
        }
        if (!dxList.empty()) {
            const int shiftX = int(std::round(medianDouble(dxList)));
            const int shiftY = int(std::round(medianDouble(dyList)));
            grp.lastBox.x = std::clamp(grp.lastBox.x + shiftX, 0, std::max(0, bgr.cols - grp.lastBox.width));
            grp.lastBox.y = std::clamp(grp.lastBox.y + shiftY, 0, std::max(0, bgr.rows - grp.lastBox.height));
        }
    }
    runYoloRelockIfNeeded(bgr, gray, timestampMs);

    // 4. 速度自适应平滑滤波（静止微抖区强力抑制 JPEG 压缩噪声，移动时无缝恢复响应速度）与尾迹更新
    for (auto &pt : m_points) {
        if (pt.pub.valid) {
            double effAlpha = m_config.emaAlpha;
            if (effAlpha < 0.999) {
                const double stepDelta = dist2D(pt.lastValidPx, pt.smoothedPx);
                const double quietBand = std::max(0.35, m_config.deadzonePx);
                const double calmAlpha = std::min(effAlpha, 0.14);
                if (stepDelta <= quietBand) {
                    effAlpha = calmAlpha;
                } else if (stepDelta < quietBand + 2.0) {
                    const double t = (stepDelta - quietBand) / 2.0;
                    effAlpha = calmAlpha + t * (effAlpha - calmAlpha);
                } else if (stepDelta >= 4.0) {
                    effAlpha = std::min(1.0, effAlpha * 1.25);
                }
            }
            pt.smoothedPx = QPointF(effAlpha * pt.lastValidPx.x() + (1.0 - effAlpha) * pt.smoothedPx.x(),
                                    effAlpha * pt.lastValidPx.y() + (1.0 - effAlpha) * pt.smoothedPx.y());
            pt.pub.rawPosPx = pt.smoothedPx;

            // 先按时间戳淘汰超过生命周期的旧尾迹点，确保目标停下来后轨迹自然消散
            if (timestampMs >= 0 && m_config.trajectoryLifetimeMs > 0) {
                const qint64 cutoff = timestampMs - qint64(m_config.trajectoryLifetimeMs);
                while (!pt.pub.trajectoryTsMs.isEmpty() && pt.pub.trajectoryTsMs.first() < cutoff) {
                    pt.pub.trajectoryTsMs.removeFirst();
                    if (!pt.pub.trajectoryPx.isEmpty())
                        pt.pub.trajectoryPx.removeFirst();
                }
            }

            if (pt.pub.trajectoryPx.isEmpty() || dist2D(pt.pub.trajectoryPx.last(), pt.pub.rawPosPx) >= 0.4) {
                pt.pub.trajectoryPx.append(pt.pub.rawPosPx);
                pt.pub.trajectoryTsMs.append(timestampMs >= 0 ? timestampMs : 0);
                while (pt.pub.trajectoryPx.size() > m_config.maxTrajectoryLength) {
                    pt.pub.trajectoryPx.removeFirst();
                    if (!pt.pub.trajectoryTsMs.isEmpty())
                        pt.pub.trajectoryTsMs.removeFirst();
                }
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
            pt.pub.isMoving = false;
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

        // 锚点死区累计运动路程：静止微抖不漂移，缓慢连续运动亦不丢步
        if (!pt.pub.isReference) {
            const double stepThreshPx = std::max(0.85, m_config.deadzonePx * 2.5);
            const double stepPx = dist2D(pt.pub.compensatedPosPx, pt.lastPathAnchorPx);
            if (stepPx >= stepThreshPx) {
                const QPointF stepOut = m_calibration.deltaToOutputUnits(pt.lastPathAnchorPx, pt.pub.compensatedPosPx);
                pt.pub.pathLength += std::hypot(stepOut.x(), stepOut.y());
                pt.lastPathAnchorPx = pt.pub.compensatedPosPx;
            }
        }

        // 250~350ms 窗口平滑速率 + 实时运动方向解算（保持最近有效运动方向）
        pt.pub.isMoving = false;
        if (timestampMs >= 0) {
            if (pt.history.empty() || timestampMs > pt.history.back().first) {
                pt.history.emplace_back(timestampMs, delta);
                pt.historyPx.emplace_back(timestampMs, pt.pub.compensatedPosPx);
            }
            while (pt.history.size() > 2 && (timestampMs - pt.history.front().first) > 350)
                pt.history.pop_front();
            while (pt.historyPx.size() > 2 && (timestampMs - pt.historyPx.front().first) > 400)
                pt.historyPx.pop_front();

            if (pt.history.size() >= 2) {
                const qint64 dtMs = timestampMs - pt.history.front().first;
                if (dtMs >= 40) {
                    const double windowPx = (pt.historyPx.size() >= 2)
                        ? dist2D(pt.historyPx.back().second, pt.historyPx.front().second)
                        : 999.0;
                    if (m_config.deadzonePx > 0.0 && windowPx < std::max(0.55, m_config.deadzonePx * 1.6)) {
                        pt.pub.speed = 0.0;
                    } else {
                        const double d = dist2D(pt.history.back().second, pt.history.front().second);
                        pt.pub.speed = d * 1000.0 / double(dtMs);
                    }
                }
            }

            if (!pt.pub.isReference && pt.historyPx.size() >= 2) {
                const QPointF recentPx = pt.historyPx.back().second - pt.historyPx.front().second;
                const double recentDistPx = std::hypot(recentPx.x(), recentPx.y());
                const double moveThreshPx = std::max(1.5, m_config.deadzonePx * 6.0);
                if (recentDistPx >= moveThreshPx) {
                    const double rad = std::atan2(-recentPx.y(), recentPx.x());
                    const double c = std::cos(rad);
                    const double s = std::sin(rad);
                    if (!pt.pub.hasMotionDirection) {
                        pt.dirCos = c;
                        pt.dirSin = s;
                    } else {
                        pt.dirCos = 0.55 * c + 0.45 * pt.dirCos;
                        pt.dirSin = 0.55 * s + 0.45 * pt.dirSin;
                    }
                    double deg = std::atan2(pt.dirSin, pt.dirCos) * 180.0 / kPi;
                    if (deg < 0.0) deg += 360.0;
                    pt.pub.motionAngleDeg = deg;
                    pt.pub.hasMotionDirection = true;
                    pt.pub.isMoving = true;
                }
            }
        }

        // 若目标缓慢移动未触发瞬时速度阈值但已产生明显净位移，用总体位移方向作为方向兜底
        if (!pt.pub.isReference && !pt.pub.hasMotionDirection) {
            const double netPx = dist2D(pt.pub.compensatedPosPx, pt.pub.baselinePosPx);
            if (netPx >= std::max(2.0, m_config.deadzonePx * 6.0)) {
                const QPointF net = pt.pub.compensatedPosPx - pt.pub.baselinePosPx;
                double deg = std::atan2(-net.y(), net.x()) * 180.0 / kPi;
                if (deg < 0.0) deg += 360.0;
                pt.dirCos = std::cos(deg * kPi / 180.0);
                pt.dirSin = std::sin(deg * kPi / 180.0);
                pt.pub.motionAngleDeg = deg;
                pt.pub.hasMotionDirection = true;
            }
        }

        pt.pub.alarmed = m_config.alarmEnabled && !pt.pub.isReference && (pt.pub.displacement >= m_config.alarmThreshold);
    }
}
