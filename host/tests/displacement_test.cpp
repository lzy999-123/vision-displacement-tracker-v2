#include <QImage>
#include <QtTest>
#include <opencv2/imgproc.hpp>

#include "cameramode.h"
#include "dualcameramode.h"
#include "fusion3d.h"
#include "motiontracker.h"
#include "multipointtracker.h"
#include "singlecameramode.h"
#include "trajectorycanvas.h"
#include "yolosegmenter.h"

namespace {
cv::Mat renderTexturedScene(int w, int h, double shiftX, double shiftY)
{
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(225, 225, 225));
    // 绘制两个高对比方形纹理块（代表自然特征角点）和一个深色圆形靶标
    auto drawCrossBlock = [&](double cx, double cy, int half) {
        const int x = int(std::round(cx + shiftX));
        const int y = int(std::round(cy + shiftY));
        cv::rectangle(img, cv::Rect(x - half, y - half, half * 2, half * 2), cv::Scalar(40, 40, 40), 2);
        cv::line(img, cv::Point(x - half, y), cv::Point(x + half, y), cv::Scalar(30, 30, 30), 2);
        cv::line(img, cv::Point(x, y - half), cv::Point(x, y + half), cv::Scalar(30, 30, 30), 2);
    };
    drawCrossBlock(120.0, 120.0, 14);
    drawCrossBlock(260.0, 180.0, 14);

    // 亚像素抗锯齿深色圆点（利用 8x 超采样绘制以检验亚像素质心精度）
    constexpr int S = 8;
    cv::Mat hi(h * S, w * S, CV_8UC3, cv::Scalar(235, 235, 235));
    const cv::Point circleCenter(int(std::round((360.0 + shiftX) * S)),
                                 int(std::round((240.0 + shiftY) * S)));
    cv::circle(hi, circleCenter, 9 * S, cv::Scalar(20, 20, 20), cv::FILLED, cv::LINE_AA);
    cv::Mat lo;
    cv::resize(hi, lo, cv::Size(w, h), 0, 0, cv::INTER_AREA);

    // 仅复制圆形所在区域避免覆盖上面的纹理块
    const cv::Rect circleRoi(320, 200, 90, 90);
    lo(circleRoi).copyTo(img(circleRoi));
    return img;
}
} // namespace

class DisplacementTest : public QObject
{
    Q_OBJECT

private slots:
    void opticalFlowSubPixelAndMultiPoint();
    void darkCircleSubPixelCentroid();
    void referencePointShakeCompensation();
    void twoPointAndPlanarHomographyCalibration();
    void roiBatchDetectionAnd3DFusion();
    void shortTrajectoryAndRemoveLostPoints();
    void yoloSegmenterLoadAndForegroundRoi();
    void segmentedMotionDistanceAndDirection();
    void fastMotionAndOcclusionRecovery();
    void singleAndDualCameraModesSeparated();
    void antiJitterLandmarksAndCrossCameraLock();
    void dualCameraCircularTrajectoryAndGapBreak();
};

void DisplacementTest::opticalFlowSubPixelAndMultiPoint()
{
    MultiPointTracker tracker;
    TrackerConfig cfg;
    cfg.deadzonePx = 0.0;
    cfg.emaAlpha = 1.0;
    tracker.setConfig(cfg);

    const cv::Mat f0 = renderTexturedScene(480, 360, 0.0, 0.0);
    const int p1 = tracker.addPoint(QPointF(120.0, 120.0), TrackingAlgorithm::OpticalFlowHybrid, false, f0);
    const int p2 = tracker.addPoint(QPointF(260.0, 180.0), TrackingAlgorithm::OpticalFlowHybrid, false, f0);
    QVERIFY(p1 > 0 && p2 > 0);

    tracker.processFrame(f0, 0);
    const cv::Mat f1 = renderTexturedScene(480, 360, 6.0, -4.0);
    const auto res = tracker.processFrame(f1, 100);
    QCOMPARE(res.size(), 2);
    QVERIFY(res[0].valid && res[1].valid);
    QVERIFY(std::abs(res[0].deltaX - 6.0) < 0.35);
    QVERIFY(std::abs(res[0].deltaY - (-4.0)) < 0.35);
    QVERIFY(std::abs(res[1].deltaX - 6.0) < 0.35);
    QVERIFY(std::abs(res[1].deltaY - (-4.0)) < 0.35);
    QVERIFY(res[0].speed > 10.0);
}

void DisplacementTest::darkCircleSubPixelCentroid()
{
    MultiPointTracker tracker;
    TrackerConfig cfg;
    cfg.deadzonePx = 0.0;
    cfg.emaAlpha = 1.0;
    tracker.setConfig(cfg);

    const cv::Mat f0 = renderTexturedScene(480, 360, 0.0, 0.0);
    const int p = tracker.addPoint(QPointF(361.0, 239.0), TrackingAlgorithm::DarkCircleCentroid, false, f0);
    QVERIFY(p > 0);
    tracker.processFrame(f0, 0);

    // 验证 0.5 px 亚像素级移动
    const cv::Mat fSub = renderTexturedScene(480, 360, 2.5, -1.5);
    const auto res = tracker.processFrame(fSub, 50);
    QCOMPARE(res.size(), 1);
    QVERIFY(res[0].valid);
    QVERIFY2(std::abs(res[0].deltaX - 2.5) < 0.2,
             qPrintable(QString("deltaX=%1").arg(res[0].deltaX)));
    QVERIFY2(std::abs(res[0].deltaY - (-1.5)) < 0.2,
             qPrintable(QString("deltaY=%1").arg(res[0].deltaY)));
}

void DisplacementTest::referencePointShakeCompensation()
{
    MultiPointTracker tracker;
    TrackerConfig cfg;
    cfg.refCompensationEnabled = true;
    cfg.deadzonePx = 0.0;
    cfg.emaAlpha = 1.0;
    tracker.setConfig(cfg);

    // 场景中 P1 为静态参考点（随相机整体晃动 +5, -3），圆点 P2 自身向右多移动了 +4（总像素偏移 +9, -3）
    const cv::Mat f0 = renderTexturedScene(480, 360, 0.0, 0.0);
    tracker.addPoint(QPointF(120.0, 120.0), TrackingAlgorithm::OpticalFlowHybrid, true, f0); // REF
    tracker.addPoint(QPointF(360.0, 240.0), TrackingAlgorithm::DarkCircleCentroid, false, f0);
    tracker.processFrame(f0, 0);

    cv::Mat f1 = renderTexturedScene(480, 360, 5.0, -3.0);
    // 让圆点在相机晃动基础上再额外右移 +4 px（相对真实运动 = (+4, 0)）
    cv::Mat fCircle = renderTexturedScene(480, 360, 9.0, -3.0);
    fCircle(cv::Rect(320, 200, 90, 90)).copyTo(f1(cv::Rect(320, 200, 90, 90)));

    const auto res = tracker.processFrame(f1, 100);
    QCOMPARE(res.size(), 2);
    QVERIFY(res[0].isReference && res[0].valid);
    QVERIFY(!res[1].isReference && res[1].valid);
    // 扣除相机晃动 (+5, -3) 后，P2 净位移应接近 (+4, 0)
    QVERIFY2(std::abs(res[1].deltaX - 4.0) < 0.35,
             qPrintable(QString("compensated deltaX=%1").arg(res[1].deltaX)));
    QVERIFY2(std::abs(res[1].deltaY) < 0.35,
             qPrintable(QString("compensated deltaY=%1").arg(res[1].deltaY)));
}

void DisplacementTest::twoPointAndPlanarHomographyCalibration()
{
    ScaleCalibration cal2;
    QVERIFY(cal2.setTwoPointScale(QPointF(0, 0), QPointF(200, 0), 50.0)); // 0.25 mm/px
    bool inMm = false;
    const QPointF d2 = cal2.deltaToOutputUnits(QPointF(100, 100), QPointF(140, 120), &inMm);
    QVERIFY(inMm);
    QVERIFY(std::abs(d2.x() - 10.0) < 1e-4);
    QVERIFY(std::abs(d2.y() - 5.0) < 1e-4);

    ScaleCalibration cal4;
    const QVector<QPointF> quad = {QPointF(100, 100), QPointF(300, 100), QPointF(340, 250), QPointF(60, 250)};
    QVERIFY(cal4.setPlanarHomography(quad, 200.0, 150.0));
    const QPointF mappedCorner = cal4.imageToPhysical(QPointF(340, 250));
    QVERIFY(std::abs(mappedCorner.x() - 200.0) < 1e-2);
    QVERIFY(std::abs(mappedCorner.y() - 150.0) < 1e-2);
}

void DisplacementTest::roiBatchDetectionAnd3DFusion()
{
    MultiPointTracker tracker;
    const cv::Mat f0 = renderTexturedScene(480, 360, 0.0, 0.0);
    const QVector<int> ids = tracker.addTargetsInRoi(f0, QRect(320, 200, 90, 90),
                                                     TrackingAlgorithm::DarkCircleCentroid, 4);
    QCOMPARE(ids.size(), 1);

    PointMeasurement a;
    a.label = QStringLiteral("P1");
    a.valid = true;
    a.unitIsMm = true;
    a.deltaX = 3.0;
    a.deltaY = 4.0;

    PointMeasurement b;
    b.label = QStringLiteral("P1");
    b.valid = true;
    b.unitIsMm = true;
    b.deltaX = 12.0; // Z axis from side view
    b.deltaY = 4.0;

    const auto fused = Fusion3D::computeOrthogonal({a}, 1000, {b}, 1050);
    QCOMPARE(fused.size(), 1);
    QVERIFY(fused[0].valid);
    QVERIFY(std::abs(fused[0].magnitude3D - 13.0) < 1e-6);
}

void DisplacementTest::shortTrajectoryAndRemoveLostPoints()
{
    MultiPointTracker tracker;
    QCOMPARE(tracker.config().maxTrajectoryLength, 25);

    const cv::Mat f0 = renderTexturedScene(480, 360, 0.0, 0.0);
    const int pKeep = tracker.addPoint(QPointF(120.0, 120.0), TrackingAlgorithm::OpticalFlowHybrid, false, f0);
    const int pLost = tracker.addPoint(QPointF(360.0, 240.0), TrackingAlgorithm::DarkCircleCentroid, false, f0);
    QVERIFY(pKeep > 0 && pLost > 0);
    tracker.processFrame(f0, 0);

    // 连续移动 35 帧，验证轨迹长度被限制在 25 帧内
    for (int i = 1; i <= 35; ++i) {
        const cv::Mat fi = renderTexturedScene(480, 360, double(i) * 1.2, 0.0);
        const auto m = tracker.processFrame(fi, i * 40);
        QCOMPARE(m.size(), 2);
        QVERIFY(m[0].trajectoryPx.size() <= 25);
    }

    // 目标停稳 2 秒后，旧轨迹应完全过期消失（剩 <= 1 个点，不再画拖尾）
    const cv::Mat fStopped = renderTexturedScene(480, 360, 35.0 * 1.2, 0.0);
    const auto afterStop = tracker.processFrame(fStopped, 35 * 40 + 2000);
    QVERIFY2(afterStop[0].trajectoryPx.size() <= 1,
             qPrintable(QString("Expected trail cleared after stop, got %1").arg(afterStop[0].trajectoryPx.size())));

    // 将右侧圆点区域涂白，使 pLost 丢跟，同时保留 pKeep 有效
    cv::Mat occluded = renderTexturedScene(480, 360, 35.0 * 1.2, 0.0);
    occluded(cv::Rect(300, 180, 160, 140)).setTo(cv::Scalar(235, 235, 235));
    const auto afterOcclude = tracker.processFrame(occluded, 35 * 40 + 2050);
    QCOMPARE(afterOcclude.size(), 2);
    QVERIFY(afterOcclude[0].valid);
    QVERIFY(!afterOcclude[1].valid);

    const QVector<int> removed = tracker.removeLostPoints();
    QCOMPARE(removed.size(), 1);
    QCOMPARE(removed[0], pLost);
    QCOMPARE(tracker.pointCount(), 1);
    QCOMPARE(tracker.measurements()[0].id, pKeep);
}

void DisplacementTest::yoloSegmenterLoadAndForegroundRoi()
{
    QString err;
    QVERIFY2(YoloSegmenter::instance().ensureLoaded(&err), qPrintable(err));

    // 构造场景：浅色背景，框选四角有强烈背景干扰（模拟背景椅子角），中心为深蓝彩色前景方块（模拟物体）
    cv::Mat img(360, 480, CV_8UC3, cv::Scalar(235, 235, 235));
    // ROI = (140, 80, 200, 200)，在四个外角放极高对比黑格干扰
    cv::rectangle(img, cv::Rect(142, 82, 22, 22), cv::Scalar(15, 15, 15), cv::FILLED);
    cv::rectangle(img, cv::Rect(316, 82, 22, 22), cv::Scalar(15, 15, 15), cv::FILLED);
    cv::rectangle(img, cv::Rect(142, 256, 22, 22), cv::Scalar(15, 15, 15), cv::FILLED);
    cv::rectangle(img, cv::Rect(316, 256, 22, 22), cv::Scalar(15, 15, 15), cv::FILLED);

    // 中心前景物体 (190, 125, 100, 110) 内有清晰纹理
    const cv::Rect fgRect(190, 125, 100, 110);
    cv::rectangle(img, fgRect, cv::Scalar(170, 80, 25), cv::FILLED);
    cv::rectangle(img, cv::Rect(205, 145, 70, 70), cv::Scalar(230, 220, 180), 2);
    cv::line(img, cv::Point(205, 180), cv::Point(275, 180), cv::Scalar(40, 30, 20), 2);
    cv::line(img, cv::Point(240, 145), cv::Point(240, 215), cv::Scalar(40, 30, 20), 2);

    // 验证 YOLO-Seg 前向推理可正常运行不崩溃
    const auto segs = YoloSegmenter::instance().segment(img, 0.25f);
    Q_UNUSED(segs);

    MultiPointTracker tracker;
    RoiDetectSummary summary;
    const QVector<int> ids = tracker.addTargetsInRoi(img, QRect(140, 80, 200, 200),
                                                     TrackingAlgorithm::OpticalFlowHybrid, 5, &summary);
    QVERIFY(!ids.isEmpty());
    // 所有提取出的监测点都应落在中心前景区域内，而不是四角背景干扰上
    for (const auto &pt : tracker.measurements()) {
        QVERIFY2(fgRect.contains(cv::Point(int(std::round(pt.baselinePosPx.x())),
                                           int(std::round(pt.baselinePosPx.y())))),
                 qPrintable(QString("Point landed outside foreground: (%1, %2)")
                                .arg(pt.baselinePosPx.x()).arg(pt.baselinePosPx.y())));
    }
}

void DisplacementTest::segmentedMotionDistanceAndDirection()
{
    TargetMotionRecorder rec(1); // CAM2
    auto makeFrame = [](double xPx, double yPx, double mmPerPx) {
        QVector<PointMeasurement> pts;
        for (int id = 1; id <= 3; ++id) {
            PointMeasurement pt;
            pt.id = id;
            pt.label = QStringLiteral("P%1").arg(id);
            pt.valid = true;
            pt.isReference = false;
            pt.unitIsMm = true;
            pt.compensatedPosPx = QPointF(xPx + id * 5.0, yPx);
            pt.deltaX = (xPx - 300.0) * mmPerPx;
            pt.deltaY = (yPx - 200.0) * mmPerPx;
            pts.append(pt);
        }
        return pts;
    };

    // 标定比例：1 px = 2.0 mm（所以向左移动 100 px = 200 mm = 20.0 cm，向右移动 50 px = 100 mm = 10.0 cm）
    constexpr double kMmPerPx = 2.0;
    qint64 ts = 0;
    rec.update(makeFrame(300.0, 200.0, kMmPerPx), true, ts, QStringLiteral("21:00:00"));

    // 1. 模拟静止微抖（±0.3 px），不应产生任何分段或虚假路程
    for (int i = 1; i <= 20; ++i) {
        ts += 50;
        const double jitter = (i % 2 == 0) ? 0.3 : -0.3;
        rec.update(makeFrame(300.0 + jitter, 200.0 - jitter, kMmPerPx), true, ts, QStringLiteral("21:00:01"));
    }
    QCOMPARE(rec.allDisplaySegments().size(), 0);
    QVERIFY(rec.totalDistanceOut() < 1e-6);

    // 2. 向左连续移动 100 px (= 200 mm = 20.0 cm)
    for (int i = 1; i <= 25; ++i) {
        ts += 50;
        rec.update(makeFrame(300.0 - i * 4.0, 200.0, kMmPerPx), true, ts, QStringLiteral("21:00:02"));
    }

    // 3. 紧接着直接折返向右移动 50 px (= 100 mm = 10.0 cm)
    for (int i = 1; i <= 25; ++i) {
        ts += 50;
        rec.update(makeFrame(200.0 + i * 2.0, 200.0, kMmPerPx), true, ts, QStringLiteral("21:00:04"));
    }

    // 4. 静止停顿 1 秒，自动封段
    for (int i = 1; i <= 20; ++i) {
        ts += 50;
        rec.update(makeFrame(250.0, 200.0, kMmPerPx), true, ts, QStringLiteral("21:00:05"));
    }

    const auto segs = rec.completedSegments();
    QCOMPARE(segs.size(), 2);
    QCOMPARE(segs[0].sector, 4); // ← 向左
    QCOMPARE(TargetMotionRecorder::directionVerb(segs[0].sector), QStringLiteral("← 向左"));
    QVERIFY2(std::abs(segs[0].distanceOut - 200.0) < 3.0,
             qPrintable(QString("seg0=%1").arg(segs[0].distanceOut)));
    QCOMPARE(TargetMotionRecorder::formatDistance(segs[0].distanceOut, true), QStringLiteral("20.0 cm"));

    QCOMPARE(segs[1].sector, 0); // → 向右
    QCOMPARE(TargetMotionRecorder::directionVerb(segs[1].sector), QStringLiteral("→ 向右"));
    QVERIFY2(std::abs(segs[1].distanceOut - 100.0) < 3.0,
             qPrintable(QString("seg1=%1").arg(segs[1].distanceOut)));
    QCOMPARE(TargetMotionRecorder::formatDistance(segs[1].distanceOut, true), QStringLiteral("10.0 cm"));

    QVERIFY(std::abs(rec.totalDistanceOut() - 300.0) < 3.0);
    QVERIFY(std::abs(rec.netDisplacementOut() - 100.0) < 3.0);

    // 验证平面视角（默认）：画面下方 (ΔY>0, 270°) 显示“↓ 向前”，上方 (ΔY<0, 90°) 显示“↑ 向后”
    QCOMPARE(TargetMotionRecorder::directionVerb(6, DirectionPlaneMode::HorizontalPlane), QStringLiteral("↓ 向前"));
    QCOMPARE(TargetMotionRecorder::directionVerb(2, DirectionPlaneMode::HorizontalPlane), QStringLiteral("↑ 向后"));
    QCOMPARE(TargetMotionRecorder::directionVerb(6, DirectionPlaneMode::VerticalElevation), QStringLiteral("↓ 向下"));

    // 验证单通道监测点上限保护（防止乱标过多点位导致界面卡死）
    MultiPointTracker capTracker;
    const cv::Mat blank(360, 480, CV_8UC3, cv::Scalar(180, 180, 180));
    for (int i = 0; i < MultiPointTracker::kMaxPointsPerChannel + 10; ++i) {
        const int id = capTracker.addPoint(QPointF(20 + (i % 10) * 30, 20 + (i / 10) * 30),
                                           TrackingAlgorithm::OpticalFlowHybrid, false, blank);
        if (i < MultiPointTracker::kMaxPointsPerChannel)
            QVERIFY(id > 0);
        else
            QCOMPARE(id, -1);
    }
    QCOMPARE(capTracker.pointCount(), MultiPointTracker::kMaxPointsPerChannel);
}

void DisplacementTest::fastMotionAndOcclusionRecovery()
{
    // 1. 验证快速大步长移动（每帧 18 px）下 4 层 25×25 LK 光流依然稳固不丢跟
    MultiPointTracker tracker;
    TrackerConfig cfg;
    cfg.deadzonePx = 0.0;
    cfg.emaAlpha = 1.0;
    tracker.setConfig(cfg);

    const cv::Mat f0 = renderTexturedScene(480, 360, 0.0, 0.0);
    const int p1 = tracker.addPoint(QPointF(120.0, 120.0), TrackingAlgorithm::OpticalFlowHybrid, false, f0);
    QVERIFY(p1 > 0);
    tracker.processFrame(f0, 0);

    for (int step = 1; step <= 4; ++step) {
        const cv::Mat fi = renderTexturedScene(480, 360, step * 18.0, step * -6.0);
        const auto m = tracker.processFrame(fi, step * 50);
        QCOMPARE(m.size(), 1);
        QVERIFY2(m[0].valid, qPrintable(QString("Lost on fast step %1").arg(step)));
        QVERIFY(std::abs(m[0].deltaX - step * 18.0) < 1.5);
        QVERIFY(std::abs(m[0].deltaY - step * (-6.0)) < 1.5);
    }

    // 2. 验证同刚体组局部遮挡后，存活同伴帮助丢失点快速重锁
    MultiPointTracker groupTracker;
    groupTracker.setConfig(cfg);
    auto makeRichObj = [](double shiftX, double shiftY, bool occludeTop) {
        cv::Mat img(360, 480, CV_8UC3, cv::Scalar(235, 235, 235));
        const int ox = int(std::round(160.0 + shiftX));
        const int oy = int(std::round(110.0 + shiftY));
        cv::rectangle(img, cv::Rect(ox, oy, 110, 120), cv::Scalar(160, 70, 30), cv::FILLED);
        // 上下两个高对比内部纹理块
        cv::rectangle(img, cv::Rect(ox + 20, oy + 18, 70, 28), cv::Scalar(240, 240, 240), 2);
        cv::line(img, cv::Point(ox + 55, oy + 14), cv::Point(ox + 55, oy + 50), cv::Scalar(20, 20, 20), 2);
        cv::rectangle(img, cv::Rect(ox + 20, oy + 72, 70, 28), cv::Scalar(240, 240, 240), 2);
        cv::line(img, cv::Point(ox + 55, oy + 68), cv::Point(ox + 55, oy + 104), cv::Scalar(20, 20, 20), 2);
        if (occludeTop)
            cv::rectangle(img, cv::Rect(ox - 5, oy, 120, 56), cv::Scalar(120, 140, 160), cv::FILLED);
        return img;
    };

    const cv::Mat g0 = makeRichObj(0.0, 0.0, false);
    const auto gIds = groupTracker.addTargetsInRoi(g0, QRect(150, 100, 130, 140),
                                                   TrackingAlgorithm::OpticalFlowHybrid, 5);
    QVERIFY(gIds.size() >= 2);
    groupTracker.processFrame(g0, 0);

    // 上半部被遮挡 2 帧同时物体整体右移 36 px
    groupTracker.processFrame(makeRichObj(18.0, 0.0, true), 50);
    groupTracker.processFrame(makeRichObj(36.0, 0.0, true), 100);
    // 遮挡移开，同伴刚体预测 + 模板匹配应把丢失点重新锁回
    const auto recovered = groupTracker.processFrame(makeRichObj(36.0, 0.0, false), 150);
    int validAfter = 0;
    for (const auto &pt : recovered)
        if (pt.valid) ++validAfter;
    QVERIFY2(validAfter == recovered.size(),
             qPrintable(QString("Recovered %1 / %2 points").arg(validAfter).arg(recovered.size())));

    // 3. 验证 TargetMotionRecorder 在短暂全遮挡后重新锁回时能无缝续接路程
    TargetMotionRecorder rec(1);
    auto ptAt = [](double xPx, bool valid) {
        PointMeasurement p;
        p.id = 1;
        p.label = QStringLiteral("P1");
        p.valid = valid;
        p.unitIsMm = true;
        p.compensatedPosPx = QPointF(xPx, 200.0);
        p.deltaX = (xPx - 200.0) * 1.0;
        p.deltaY = 0.0;
        return QVector<PointMeasurement>{p};
    };
    rec.update(ptAt(200.0, true), true, 0);
    rec.update(ptAt(200.0, false), true, 100); // 手挡住 0.5 秒
    rec.update(ptAt(200.0, false), true, 400);
    rec.update(ptAt(280.0, true), true, 500);  // YOLO 在向右 80 mm (8.0 cm) 处重锁
    rec.flushActive();
    QVERIFY2(std::abs(rec.totalDistanceOut() - 80.0) < 2.0,
             qPrintable(QString("totalDist=%1").arg(rec.totalDistanceOut())));
}

void DisplacementTest::singleAndDualCameraModesSeparated()
{
    // 1. 验证单摄像头独立模式（SingleCameraMode）：仅针对所选活动通道做 2D 汇总与报警
    SingleCameraMode single;
    single.setActiveChannel(1); // CAM2
    single.setAlarmThreshold(25.0);

    auto makeChannelRes = [](int pointCount, double dxPx, double dyPx, double mmPerPx,
                             bool unitIsMm, quint64 seq, qint64 tsMs) {
        ChannelResult r;
        r.unitIsMm = unitIsMm;
        r.seq = seq;
        r.observedAtMs = tsMs;
        for (int i = 1; i <= pointCount; ++i) {
            PointMeasurement p;
            p.id = i;
            p.label = QStringLiteral("P%1").arg(i);
            p.valid = true;
            p.isReference = false;
            p.unitIsMm = unitIsMm;
            p.baselinePosPx = QPointF(200.0 + i * 6.0, 200.0);
            p.compensatedPosPx = QPointF(200.0 + i * 6.0 + dxPx, 200.0 + dyPx);
            p.deltaX = unitIsMm ? (dxPx * mmPerPx) : dxPx;
            p.deltaY = unitIsMm ? (dyPx * mmPerPx) : dyPx;
            p.displacement = std::hypot(p.deltaX, p.deltaY);
            r.points.append(p);
        }
        return r;
    };

    const ChannelResult s0 = makeChannelRes(2, 0.0, 0.0, 2.0, true, 1, 100);
    const ChannelResult s1 = makeChannelRes(2, 20.0, 0.0, 2.0, true, 2, 200); // 40 mm > 25 mm
    single.processChannelResult(1, s0, 100, QStringLiteral("22:00:00"));
    single.processChannelResult(1, s1, 200, QStringLiteral("22:00:01"));
    const auto sum = single.summarize(s1);
    QCOMPARE(sum.activeChannel, 1);
    QCOMPARE(sum.validPoints, 2);
    QVERIFY(sum.hasAlarm);
    QVERIFY(std::abs(sum.alarmMaxVal - 40.0) < 1e-6);

    // 2. 验证双摄像头独立融合模式（DualCameraMode）：支持任意两路配对（例如 CAM2 正视 + CAM3 侧视）
    DualCameraMode dual;
    DualCameraConfig dcfg;
    dcfg.primaryChannel = 1;   // CAM2 (正视)
    dcfg.secondaryChannel = 2; // CAM3 (侧视)
    dcfg.invertDepthAxis = false;
    dcfg.maxSyncSkewMs = 300;
    dcfg.strategy = DualFusionStrategy::RigidMedian;
    dcfg.planeMode = DirectionPlaneMode::HorizontalPlane;
    dcfg.alarmThreshold = 150.0;
    dual.setConfig(dcfg);

    // 单位不一致应拒绝融合并给出中文提示
    const ChannelResult mmRes = makeChannelRes(3, 10.0, 0.0, 2.0, true, 1, 1000);
    const ChannelResult pxRes = makeChannelRes(2, 5.0, 0.0, 2.0, false, 1, 1020);
    dual.update(mmRes, 1000, pxRes, 1020, 1020);
    QVERIFY(!dual.lastResult().valid);
    QVERIFY(dual.lastResult().statusText.contains(QStringLiteral("单位不一致")));

    // 时间戳超差应拒绝融合
    const ChannelResult lateSide = makeChannelRes(2, 5.0, 0.0, 2.0, true, 2, 1600);
    dual.update(mmRes, 1000, lateSide, 1600, 1600);
    QVERIFY(!dual.lastResult().valid);
    QVERIFY(dual.lastResult().statusText.contains(QStringLiteral("未同步")));

    // 刚体中值融合：正视 CAM2 有 3 个点、侧视 CAM3 有 2 个点（点数不同仍可稳定融合）
    // 第一段：正视向右走 60 px = 120 mm（侧视不动）
    // 第二段：侧视向右走 80 px = 160 mm（代表地面“向前” 160 mm，正视不动）
    dual.resetMotion();
    qint64 ts = 2000;
    quint64 seq = 10;
    auto pushDualStep = [&](double frontDxPx, double sideDxPx, double dyPx = 0.0) {
        ts += 100;
        ++seq;
        const auto p = makeChannelRes(3, frontDxPx, dyPx, 2.0, true, seq, ts);
        const auto s = makeChannelRes(2, sideDxPx, dyPx, 2.0, true, seq, ts + 20);
        dual.update(p, ts, s, ts + 20, ts + 20, QStringLiteral("22:01:00"));
    };

    pushDualStep(0.0, 0.0);
    for (int i = 1; i <= 15; ++i)
        pushDualStep(i * 4.0, 0.0); // ΔX -> +120 mm (→ 向右)
    for (int i = 1; i <= 20; ++i)
        pushDualStep(60.0, i * 4.0); // ΔZ -> +160 mm (↓ 向前)
    // 停顿 1 秒封段
    for (int i = 1; i <= 12; ++i)
        pushDualStep(60.0, 80.0);

    const auto &res = dual.lastResult();
    QVERIFY(res.valid);
    QVERIFY(res.unitIsMm);
    QVERIFY(std::abs(res.deltaX - 120.0) < 1e-4);
    QVERIFY(std::abs(res.deltaZ - 160.0) < 1e-4);
    QVERIFY(std::abs(res.magnitude3D - 200.0) < 1e-4); // sqrt(120^2 + 160^2) = 200 mm
    QVERIFY(res.alarmed); // 200 mm >= 150 mm

    const auto dualSegs = dual.motionRecorder().completedSegments();
    QCOMPARE(dualSegs.size(), 2);
    QCOMPARE(dualSegs[0].sector, 0); // → 向右
    QCOMPARE(TargetMotionRecorder::directionVerb(dualSegs[0].sector, DirectionPlaneMode::HorizontalPlane),
             QStringLiteral("→ 向右"));
    QVERIFY2(std::abs(dualSegs[0].distanceOut - 120.0) < 4.0,
             qPrintable(QString("dualSeg0=%1").arg(dualSegs[0].distanceOut)));

    QCOMPARE(dualSegs[1].sector, 6); // ↓ 向前
    QCOMPARE(TargetMotionRecorder::directionVerb(dualSegs[1].sector, DirectionPlaneMode::HorizontalPlane),
             QStringLiteral("↓ 向前"));
    QVERIFY2(std::abs(dualSegs[1].distanceOut - 160.0) < 4.0,
             qPrintable(QString("dualSeg1=%1").arg(dualSegs[1].distanceOut)));

    // 3. 验证侧视深度轴反转 (±Z) 立即翻转 ΔZ 符号
    dual.setInvertDepthAxis(true);
    pushDualStep(60.0, 80.0);
    QVERIFY(dual.lastResult().valid);
    QVERIFY(std::abs(dual.lastResult().deltaZ - (-160.0)) < 1e-4);

    // 4. 验证模式键序列化/反序列化
    QCOMPARE(cameraWorkModeKey(CameraWorkMode::SingleCamera), QStringLiteral("single"));
    QCOMPARE(cameraWorkModeKey(CameraWorkMode::DualCamera), QStringLiteral("dual"));
    QCOMPARE(cameraWorkModeFromKey(QStringLiteral("dual")), CameraWorkMode::DualCamera);
    QCOMPARE(cameraWorkModeFromKey(QStringLiteral("single")), CameraWorkMode::SingleCamera);
}

void DisplacementTest::antiJitterLandmarksAndCrossCameraLock()
{
    // 1. 验证亚像素模板精化彻底消除静止 ±0.5 px 阶跃跳变（即使 deadzonePx = 0）
    MultiPointTracker stillTracker;
    TrackerConfig cfg;
    cfg.deadzonePx = 0.0;
    cfg.emaAlpha = 1.0;
    stillTracker.setConfig(cfg);

    const cv::Mat f0 = renderTexturedScene(480, 360, 0.37, -0.42);
    const int pId = stillTracker.addPoint(QPointF(120.37, 119.58), TrackingAlgorithm::OpticalFlowHybrid, false, f0);
    QVERIFY(pId > 0);
    for (int i = 0; i < 10; ++i) {
        const auto m = stillTracker.processFrame(f0, i * 50);
        QCOMPARE(m.size(), 1);
        QVERIFY(m[0].valid);
        QVERIFY2(m[0].displacement < 0.08,
                 qPrintable(QString("Unexpected stationary drift: %1 px on frame %2").arg(m[0].displacement).arg(i)));
    }

    // 2. 验证智能关键点提取（瓶盖 + 中间彩色商标，默认 <= 3 点）与跨摄像头外观指纹联动锁定（区分紫瓶 vs 黄瓶）
    auto drawBottle = [](cv::Mat &img, int cx, int topY, const cv::Scalar &capBgr, const cv::Scalar &labelBgr) {
        // 瓶盖（顶部）
        cv::rectangle(img, cv::Rect(cx - 12, topY, 24, 16), capBgr, cv::FILLED);
        cv::rectangle(img, cv::Rect(cx - 12, topY, 24, 16), cv::Scalar(20, 20, 20), 1);
        // 透明瓶肩
        cv::rectangle(img, cv::Rect(cx - 26, topY + 16, 52, 24), cv::Scalar(215, 220, 225), cv::FILLED);
        // 中部高饱和商标（带高对比文字/边框纹理）
        const cv::Rect lbl(cx - 26, topY + 40, 52, 56);
        cv::rectangle(img, lbl, labelBgr, cv::FILLED);
        cv::rectangle(img, cv::Rect(lbl.x + 8, lbl.y + 10, 36, 16), cv::Scalar(245, 245, 245), 2);
        cv::line(img, cv::Point(lbl.x + 12, lbl.y + 38), cv::Point(lbl.x + 40, lbl.y + 38), cv::Scalar(245, 245, 245), 2);
        cv::line(img, cv::Point(lbl.x + 26, lbl.y + 28), cv::Point(lbl.x + 26, lbl.y + 48), cv::Scalar(245, 245, 245), 2);
        // 底部反光透明水体
        cv::rectangle(img, cv::Rect(cx - 26, topY + 96, 52, 44), cv::Scalar(230, 232, 234), cv::FILLED);
    };

    // 相机 A 画面：左侧有一个紫标蓝盖水瓶
    cv::Mat camA(360, 480, CV_8UC3, cv::Scalar(235, 235, 235));
    drawBottle(camA, 150, 90, cv::Scalar(200, 90, 30), cv::Scalar(180, 60, 120));

    MultiPointTracker trackerA;
    TrackerConfig cfgA;
    cfgA.maxKeyPointsPerObject = 3;
    trackerA.setConfig(cfgA);

    RoiDetectSummary sumA;
    const QVector<int> idsA = trackerA.addTargetsInRoi(camA, QRect(118, 84, 64, 152),
                                                       TrackingAlgorithm::OpticalFlowHybrid, -1, &sumA);
    QVERIFY(!idsA.isEmpty());
    QVERIFY(idsA.size() <= 3);
    QVERIFY(sumA.signature.valid);
    QVERIFY(!sumA.signature.colorHist.empty());
    // 确认至少有测点落在中部商标或顶部瓶盖（而非底部透明水体 y > 186）
    int goodZoneCount = 0;
    for (const auto &pt : trackerA.measurements()) {
        if (pt.baselinePosPx.y() <= 192.0)
            ++goodZoneCount;
    }
    QVERIFY2(goodZoneCount >= 1, "Expected landmarks on cap/label region");

    // 相机 B 画面：左侧放干扰黄瓶（x=120），右侧放真正的紫标蓝盖水瓶（x=340）
    cv::Mat camB(360, 480, CV_8UC3, cv::Scalar(235, 235, 235));
    drawBottle(camB, 120, 90, cv::Scalar(20, 200, 230), cv::Scalar(30, 210, 235)); // 黄色干扰瓶
    drawBottle(camB, 340, 90, cv::Scalar(200, 90, 30), cv::Scalar(180, 60, 120)); // 目标紫标瓶

    MultiPointTracker trackerB;
    trackerB.setConfig(cfgA);
    const RoiDetectSummary sumB = trackerB.lockTargetBySignature(
        camB, sumA.signature, TrackingAlgorithm::OpticalFlowHybrid, -1, true);
    QVERIFY2(!sumB.addedIds.isEmpty(), "Expected cross-camera signature lock to find target in camB");
    QVERIFY(sumB.addedIds.size() <= 3);
    // 所有联动锁定的测点都应落在右侧紫标瓶（x 约 310..370），而不是左侧黄瓶（x 约 90..150）
    for (const auto &pt : trackerB.measurements()) {
        QVERIFY2(pt.baselinePosPx.x() >= 290.0 && pt.baselinePosPx.x() <= 390.0,
                 qPrintable(QString("Cross-camera lock landed at wrong x=%1").arg(pt.baselinePosPx.x())));
    }

    // 3. 关键漏洞回归测试 A：紫色瓶子故意移出画面，只剩干扰黄瓶 + 纹理纸箱背景时：
    //    (1) 原有跟踪器中的测点必须立即判“丢失”(valid=false)，不得粘在纸箱或跳到黄瓶上！
    //    (2) 跨摄像头指纹锁定也必须拒绝黄瓶（返回空），绝不误锁黄瓶！
    cv::Mat onlyYellowAndBox(360, 480, CV_8UC3, cv::Scalar(235, 235, 235));
    // 在紫瓶原来位置 (x=150) 画一个带纹理的棕色纸箱背景（模拟用户截图中 CAM3 纸箱）
    cv::rectangle(onlyYellowAndBox, cv::Rect(110, 75, 110, 175), cv::Scalar(115, 145, 175), cv::FILLED);
    cv::rectangle(onlyYellowAndBox, cv::Rect(128, 110, 60, 60), cv::Scalar(80, 105, 130), 2);
    cv::line(onlyYellowAndBox, cv::Point(128, 140), cv::Point(188, 140), cv::Scalar(75, 95, 120), 2);
    // 画面右侧仅保留黄色干扰瓶
    drawBottle(onlyYellowAndBox, 300, 90, cv::Scalar(20, 200, 230), cv::Scalar(30, 210, 235));

    trackerA.processFrame(camA, 0);
    QVector<PointMeasurement> afterExit;
    for (int f = 1; f <= 5; ++f)
        afterExit = trackerA.processFrame(onlyYellowAndBox, f * 200);
    int stillValidAfterExit = 0;
    for (const auto &pt : afterExit)
        if (!pt.isReference && pt.valid) ++stillValidAfterExit;
    QVERIFY2(stillValidAfterExit == 0,
             qPrintable(QString("Points remained stuck after target left view: %1 valid").arg(stillValidAfterExit)));

    MultiPointTracker trackerRejectYellow;
    trackerRejectYellow.setConfig(cfgA);
    const RoiDetectSummary rejectSum = trackerRejectYellow.lockTargetBySignature(
        onlyYellowAndBox, sumA.signature, TrackingAlgorithm::OpticalFlowHybrid, -1, true);
    QVERIFY2(rejectSum.addedIds.isEmpty(),
             qPrintable(QString("Incorrectly locked distractor yellow bottle with %1 points").arg(rejectSum.addedIds.size())));
}

void DisplacementTest::dualCameraCircularTrajectoryAndGapBreak()
{
    // 1. 模拟双摄像头异步交替到达（正视与侧视相位错开半帧 40ms）下的完整圆周运动：
    //    验证帧对同步门控 + 时间戳线性对齐彻底消除横竖阶梯锯齿、准确还原圆弧与 2πR 路程。
    DualCameraMode dual;
    DualCameraConfig dcfg;
    dcfg.primaryChannel = 1;
    dcfg.secondaryChannel = 2;
    dcfg.invertDepthAxis = false;
    dcfg.maxSyncSkewMs = 300;
    dcfg.strategy = DualFusionStrategy::RigidMedian;
    dcfg.planeMode = DirectionPlaneMode::HorizontalPlane;
    dcfg.stationaryDeadzonePx = 0.0;
    dcfg.alarmEnabled = false;
    dual.setConfig(dcfg);

    auto makeCamFrame = [](double dispMm, double mmPerPx, quint64 seq, qint64 tsMs) {
        ChannelResult r;
        r.unitIsMm = true;
        r.seq = seq;
        r.observedAtMs = tsMs;
        PointMeasurement p;
        p.id = 1;
        p.label = QStringLiteral("P1");
        p.valid = true;
        p.isReference = false;
        p.unitIsMm = true;
        p.baselinePosPx = QPointF(200.0, 200.0);
        p.compensatedPosPx = QPointF(200.0 + dispMm / mmPerPx, 200.0);
        p.deltaX = dispMm;
        p.deltaY = 0.0;
        p.displacement = std::abs(dispMm);
        r.points.append(p);
        return r;
    };

    constexpr double kPi = 3.14159265358979323846;
    constexpr double kRadiusMm = 100.0;
    constexpr double kPeriodMs = 3200.0;
    constexpr qint64 kFrameDtMs = 80; // 12.5 fps
    constexpr int kSteps = 40;        // 完整绕行一圈（3200 ms）

    auto trueX = [&](double tMs) { return kRadiusMm * std::sin(2.0 * kPi * tMs / kPeriodMs); };
    auto trueZ = [&](double tMs) { return kRadiusMm * (1.0 - std::cos(2.0 * kPi * tMs / kPeriodMs)); };

    TrajectoryCanvasWidget canvas;
    canvas.setContextInfo(QStringLiteral("双摄圆周测试"), true, DirectionPlaneMode::HorizontalPlane, true);
    canvas.resize(480, 320);

    ChannelResult latestP = makeCamFrame(trueX(0.0), 1.0, 1, 0);
    ChannelResult latestS;
    int syncedCount = 0;
    int timeAlignedCount = 0;
    int staircaseCount = 0;
    double maxRadialErrMm = 0.0;

    // 按真实时间顺序交替触发 CAM1 (0, 80, 160...) 与 CAM2 (40, 120, 200...) 到达
    for (int i = 0; i <= kSteps; ++i) {
        if (i > 0) {
            const qint64 t1 = qint64(i) * kFrameDtMs;
            latestP = makeCamFrame(trueX(double(t1)), 1.0, quint64(i + 1), t1);
            dual.update(latestP, latestP.observedAtMs, latestS, latestS.observedAtMs, t1);
            // 仅正视单路更新时，不得触发 framePairUpdated（防止横竖半帧阶梯）
            QVERIFY2(!dual.lastResult().framePairUpdated,
                     qPrintable(QString("Unexpected half-pair advance on primary-only step %1").arg(i)));
        }

        const qint64 t2 = qint64(i) * kFrameDtMs + (kFrameDtMs / 2); // 错开 40 ms
        latestS = makeCamFrame(trueZ(double(t2)), 1.0, quint64(i + 1), t2);
        dual.update(latestP, latestP.observedAtMs, latestS, latestS.observedAtMs, t2);
        const auto &fused = dual.lastResult();
        QVERIFY(fused.valid);
        QVERIFY2(fused.framePairUpdated,
                 qPrintable(QString("Expected synced pair advance on step %1").arg(i)));
        ++syncedCount;
        if (fused.timeAligned)
            ++timeAlignedCount;

        const qint64 fusedTs = (fused.alignedTimestampMs >= 0) ? fused.alignedTimestampMs : t2;
        canvas.appendPosition(fusedTs, fused.deltaX, fused.deltaZ, true, false, true, fused.deltaY);

        // 第 1 帧后已有历史括号样本，检查时间戳对齐后的点是否精确落在半径 100mm 圆周上
        if (i >= 1) {
            const double rad = std::hypot(fused.deltaX, fused.deltaZ - kRadiusMm);
            maxRadialErrMm = std::max(maxRadialErrMm, std::abs(rad - kRadiusMm));
        }
    }

    QCOMPARE(syncedCount, kSteps + 1);
    QVERIFY2(timeAlignedCount >= kSteps - 1,
             qPrintable(QString("Expected timestamp alignment on almost all pairs, got %1").arg(timeAlignedCount)));
    QVERIFY2(maxRadialErrMm < 1.5,
             qPrintable(QString("Circular radial distortion too large: %1 mm").arg(maxRadialErrMm)));

    // 验证画布上的采样点无“纯横->纯竖”阶梯锯齿，且绕圈总弧长接近 2πR ≈ 628.3 mm（而非锯齿化的 800 mm）
    const auto &pts = canvas.points();
    QVERIFY(pts.size() >= kSteps);
    for (int i = 2; i < pts.size(); ++i) {
        const double dx1 = std::abs(pts[i - 1].x - pts[i - 2].x);
        const double dy1 = std::abs(pts[i - 1].y - pts[i - 2].y);
        const double dx2 = std::abs(pts[i].x - pts[i - 1].x);
        const double dy2 = std::abs(pts[i].y - pts[i - 1].y);
        const bool pureHoriz1 = (dx1 > 2.0 && dy1 < 0.05);
        const bool pureVert1 = (dy1 > 2.0 && dx1 < 0.05);
        const bool pureHoriz2 = (dx2 > 2.0 && dy2 < 0.05);
        const bool pureVert2 = (dy2 > 2.0 && dx2 < 0.05);
        if ((pureHoriz1 && pureVert2) || (pureVert1 && pureHoriz2))
            ++staircaseCount;
    }
    QCOMPARE(staircaseCount, 0);

    const double expectedCircumference = 2.0 * kPi * kRadiusMm; // ~628.32 mm
    QVERIFY2(std::abs(canvas.totalPathLength() - expectedCircumference) < 25.0,
             qPrintable(QString("Canvas circle path=%1 mm, expected ~%2 mm")
                            .arg(canvas.totalPathLength()).arg(expectedCircumference)));
    QVERIFY2(std::abs(dual.lastResult().pathLength3D - expectedCircumference) < 25.0,
             qPrintable(QString("Dual 3D circle path=%1 mm, expected ~%2 mm")
                            .arg(dual.lastResult().pathLength3D).arg(expectedCircumference)));
    // 绕行完整一圈后回到起点附近
    QVERIFY2(std::hypot(canvas.latestPosition().x(), canvas.latestPosition().y()) < 6.0,
             qPrintable(QString("Circle did not close: end=(%1, %2)")
                            .arg(canvas.latestPosition().x()).arg(canvas.latestPosition().y())));

    // 验证平滑曲线与原始折线两种渲染模式均能正常绘制不崩溃
    QImage imgSmooth(480, 320, QImage::Format_ARGB32);
    canvas.setSmoothCurve(true);
    canvas.render(&imgSmooth);
    QVERIFY(!imgSmooth.isNull());

    QImage imgRaw(480, 320, QImage::Format_ARGB32);
    canvas.setSmoothCurve(false);
    canvas.render(&imgRaw);
    QVERIFY(!imgRaw.isNull());

    // 2. 验证丢跟断档保护与持续静止不断线：
    //    (0,0)->(30,0)->(60,0) [60mm]，丢跟 1.5s 后在 (60,120) 重锁 [不计入 120mm 跳变]，
    //    再走到 (90,120) [+30mm]，原地稳定跟踪静止 2s 后走到 (110,120) [+20mm，不断线]。
    TrajectoryCanvasWidget gapCanvas;
    gapCanvas.appendPosition(0, 0.0, 0.0, true);
    gapCanvas.appendPosition(100, 30.0, 0.0, true);
    gapCanvas.appendPosition(200, 60.0, 0.0, true);
    gapCanvas.markGap();
    gapCanvas.appendPosition(1700, 60.0, 120.0, true); // 丢跟重锁跳变 120 mm
    gapCanvas.appendPosition(1800, 90.0, 120.0, true);
    for (int k = 1; k <= 20; ++k)
        gapCanvas.appendPosition(1800 + k * 100, 90.0, 120.0, true); // 持续跟踪静止 2 秒
    gapCanvas.appendPosition(3900, 110.0, 120.0, true);

    const auto &gPts = gapCanvas.points();
    int breakCount = 0;
    bool relockMarkedBreak = false;
    bool afterPauseMarkedBreak = false;
    for (const auto &pt : gPts) {
        if (pt.breakBefore)
            ++breakCount;
        if (std::hypot(pt.x - 60.0, pt.y - 120.0) < 0.5)
            relockMarkedBreak = pt.breakBefore;
        if (std::hypot(pt.x - 110.0, pt.y - 120.0) < 0.5)
            afterPauseMarkedBreak = pt.breakBefore;
    }
    QCOMPARE(breakCount, 1);
    QVERIFY(relockMarkedBreak);
    QVERIFY(!afterPauseMarkedBreak);
    QVERIFY2(std::abs(gapCanvas.totalPathLength() - 110.0) < 1.0,
             qPrintable(QString("Gap path expected 110.0 mm, got %1 mm").arg(gapCanvas.totalPathLength())));
}

QTEST_MAIN(DisplacementTest)
#include "displacement_test.moc"
