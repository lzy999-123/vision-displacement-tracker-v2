#include <QtTest>
#include <opencv2/imgproc.hpp>

#include "fusion3d.h"
#include "multipointtracker.h"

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

QTEST_MAIN(DisplacementTest)
#include "displacement_test.moc"
