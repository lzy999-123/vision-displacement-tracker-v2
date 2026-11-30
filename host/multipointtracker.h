#pragma once

#include <QColor>
#include <QMetaType>
#include <QPointF>
#include <QRect>
#include <QString>
#include <QVector>

#include <opencv2/core.hpp>

#include <deque>
#include <vector>

enum class TrackingAlgorithm {
    OpticalFlowHybrid = 0, // 亚像素角点 + 双向 LK 光流 + 局部模板重锚（任意纹理通用）
    DarkCircleCentroid = 1, // 深色圆点靶标 + 灰度加权亚像素质心（抗 JPEG 压缩抖动，高精度）
    BrightLedCentroid = 2   // 亮斑 / LED 发光点 + 灰度加权亚像素质心
};
Q_DECLARE_METATYPE(TrackingAlgorithm)

enum class CalibrationMode {
    None = 0,
    TwoPointScale = 1,   // 两点比例尺（mm/px）
    PlanarHomography = 2 // 四点平面透视单应性标定（消除斜拍视角畸变）
};
Q_DECLARE_METATYPE(CalibrationMode)

struct ScaleCalibration {
    CalibrationMode mode = CalibrationMode::None;
    double mmPerPx = 0.0;
    QVector<QPointF> imagePoints;
    double widthMm = 0.0;
    double heightMm = 0.0;
    cv::Mat homography; // 3x3 CV_64F: image (u,v) -> planar (X_mm, Y_mm)

    bool isCalibrated() const;
    void reset();
    bool setTwoPointScale(const QPointF &p1, const QPointF &p2, double realDistanceMm);
    bool setPlanarHomography(const QVector<QPointF> &imgQuad, double realWidthMm, double realHeightMm);
    QPointF imageToPhysical(const QPointF &imgPt) const;
    QPointF deltaToOutputUnits(const QPointF &baseImg, const QPointF &currImg, bool *inMm = nullptr) const;
};
Q_DECLARE_METATYPE(ScaleCalibration)

struct PointMeasurement {
    int id = 0;
    QString label;             // e.g. "P1", "P2", "REF"
    QColor color;
    TrackingAlgorithm algorithm = TrackingAlgorithm::OpticalFlowHybrid;
    bool isReference = false;  // 静态参考点：用于消除相机自身晃动/温漂
    bool valid = false;        // 当前帧是否成功定位
    bool alarmed = false;      // 是否超过位移报警门限
    int lostFrames = 0;

    QPointF baselinePosPx;     // 基准像素坐标
    QPointF rawPosPx;          // 当前原始像素坐标
    QPointF compensatedPosPx;  // 扣除参考点漂移后的像素坐标

    double deltaX = 0.0;       // 水平位移（校准后为 mm，否则为 px；右为正）
    double deltaY = 0.0;       // 垂直位移（校准后为 mm，否则为 px；下为正）
    double displacement = 0.0; // 总欧氏位移（mm 或 px）
    double maxDisplacement = 0.0; // 历史峰值位移（mm 或 px）
    double speed = 0.0;        // 瞬时移动速率（mm/s 或 px/s）
    bool unitIsMm = false;
    double quality = 0.0;      // 置信度 0..1

    QVector<QPointF> trajectoryPx; // 最近像素轨迹（用于叠加绘制）
};
Q_DECLARE_METATYPE(PointMeasurement)

struct TrackerConfig {
    TrackingAlgorithm defaultAlgorithm = TrackingAlgorithm::OpticalFlowHybrid;
    bool refCompensationEnabled = true;
    double alarmThreshold = 5.0; // 位移报警门限（校准后单位 mm，未校准时单位 px）
    double deadzonePx = 0.15;    // 亚像素静止死区（px），小于该值视作 0 以抑制压缩噪声
    double emaAlpha = 0.65;      // 坐标轻度平滑系数 (0..1]，1.0 表示完全不平滑
    int maxTrajectoryLength = 120;
};
Q_DECLARE_METATYPE(TrackerConfig)

class MultiPointTracker
{
public:
    MultiPointTracker() = default;

    void setConfig(const TrackerConfig &cfg);
    TrackerConfig config() const { return m_config; }

    void setCalibration(const ScaleCalibration &cal);
    ScaleCalibration calibration() const { return m_calibration; }

    // 在当前图像上添加一个监测点；若当前还没有缓存帧，会在下一帧首帧到达时初始化模板
    int addPoint(const QPointF &posPx, TrackingAlgorithm algo, bool isReference = false,
                 const cv::Mat &currentBgr = cv::Mat());
    // 在框选 ROI 内自动检测多个靶标点并批量添加
    QVector<int> addTargetsInRoi(const cv::Mat &bgr, const QRect &roi,
                                 TrackingAlgorithm algo, int maxCount = 8);

    bool removePoint(int id);
    bool toggleReference(int id);
    void clearPoints();
    void zeroAllBaselines(); // 将所有当前有效点位置设为新的 (0, 0) 基准并清空峰值/轨迹

    int pointCount() const { return m_points.size(); }
    QVector<PointMeasurement> measurements() const;

    // 处理新的一帧图像并更新全部监测点状态
    QVector<PointMeasurement> processFrame(const cv::Mat &bgr, qint64 timestampMs);

private:
    struct InternalPoint {
        PointMeasurement pub;
        cv::Mat refPatch;          // 21x21 grayscale patch at baseline (for LK re-anchor)
        double expectedArea = 0.0; // for circle/LED centroid modes
        double expectedRadius = 8.0;
        QPointF lastValidPx;
        QPointF smoothedPx;
        bool initializedInImage = false;
        std::deque<std::pair<qint64, QPointF>> history; // (tsMs, outputUnitsPos) for speed
    };

    void initializePointInGray(InternalPoint &pt, const cv::Mat &gray);
    bool locateCircleBlob(const cv::Mat &gray, const QPointF &hintPx, double expectedArea,
                          double searchRadius, bool brightMode,
                          QPointF *outPos, double *outArea, double *outQuality) const;
    bool recoverByTemplate(const cv::Mat &gray, const InternalPoint &pt,
                           const QPointF &centerHint, double searchRadius,
                           QPointF *outPos, double *outQuality) const;
    void recomputeMetrics(qint64 timestampMs);
    static QColor colorForId(int id, bool isRef);

    TrackerConfig m_config;
    ScaleCalibration m_calibration;
    cv::Mat m_prevGray;
    qint64 m_lastTimestampMs = -1;
    int m_nextId = 1;
    QVector<InternalPoint> m_points;
};
