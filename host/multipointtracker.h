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
    double displacement = 0.0; // 净欧氏位移（mm 或 px）
    double pathLength = 0.0;   // 累计运动路程（mm 或 px，含静止抗抖死区）
    double maxDisplacement = 0.0; // 历史峰值位移（mm 或 px）
    double speed = 0.0;        // 瞬时移动速率（mm/s 或 px/s）
    double motionAngleDeg = 0.0;  // 运动方向角 [0, 360)：0°右、90°上、180°左、270°下
    bool hasMotionDirection = false; // 是否已有有效运动方向
    bool isMoving = false;     // 当前是否正在移动
    bool unitIsMm = false;
    double quality = 0.0;      // 置信度 0..1

    QVector<QPointF> trajectoryPx; // 最近像素轨迹（用于叠加绘制）
    QVector<qint64> trajectoryTsMs; // 与 trajectoryPx 一一对应的时间戳（ms），用于静止后自动淡出消失
};
Q_DECLARE_METATYPE(PointMeasurement)

struct TrackerConfig {
    TrackingAlgorithm defaultAlgorithm = TrackingAlgorithm::OpticalFlowHybrid;
    bool refCompensationEnabled = true;
    bool alarmEnabled = true;    // 是否启用位移超限报警（UI 默认关闭，按需勾选开启）
    double alarmThreshold = 200.0; // 位移报警门限（校准后单位 mm，未校准时单位 px）
    double deadzonePx = 0.45;    // 亚像素静止死区（px），抑制 ESP32-CAM JPEG 压缩抖动
    double emaAlpha = 0.50;      // 运动坐标滤波系数 (0..1]，静止时自动降权防抖，1.0 表示完全不平滑
    int maxKeyPointsPerObject = 3; // 单次框选/自动识物提取的关键特征点数（默认 3：如瓶盖+中间商标）
    int maxTrajectoryLength = 25;
    int trajectoryLifetimeMs = 1500; // 轨迹尾迹留存时长（ms），目标静止超过该时间后轨迹完全消失
};
Q_DECLARE_METATYPE(TrackerConfig)

// 跨摄像头目标外观指纹：用于“单侧框选一次，双摄像头同步锁定同一目标”及防串台校验
struct TargetSignature {
    bool valid = false;
    int yoloClassId = -1;       // YOLO 类别 ID（如 39=水瓶），<0 表示非 COCO 物体
    QString yoloLabel;          // 中文类别名
    cv::Mat colorHist;          // 高饱和区域 HSV 24×8 直方图（L1 归一化）
    cv::Mat hueHist;            // 高饱和区域 1D Hue 24-bin 直方图（抗明暗变化，强区分紫/黄等色相）
    bool hasChromaticColor = false; // 目标是否具有显著彩色特征（非纯黑白灰）
    double dominantHue = -1.0;  // 主色相 [0..180)（OpenCV HSV 刻度）
    double aspectRatio = 1.0;   // 外接框高宽比 (height / width)
};
Q_DECLARE_METATYPE(TargetSignature)

struct RoiDetectSummary {
    QVector<int> addedIds;
    bool usedYoloSeg = false;
    bool usedGrabCut = false;
    QString detectedLabel;
    QVector<QPointF> contourPx;
    TargetSignature signature;
    double matchConfidence = 0.0;
};

enum class DirectionPlaneMode {
    HorizontalPlane = 0, // 地面/桌面水平视角：画面下方=向前，上方=向后，左=向左，右=向右
    VerticalElevation = 1 // 墙面/立面垂直视角：画面上方=向上，下方=向下，左=向左，右=向右
};

class MultiPointTracker
{
public:
    static constexpr int kMaxPointsPerChannel = 24;

    MultiPointTracker() = default;

    void setConfig(const TrackerConfig &cfg);
    TrackerConfig config() const { return m_config; }

    void setCalibration(const ScaleCalibration &cal);
    ScaleCalibration calibration() const { return m_calibration; }

    // 在当前图像上添加一个监测点；若当前还没有缓存帧，会在下一帧首帧到达时初始化模板
    int addPoint(const QPointF &posPx, TrackingAlgorithm algo, bool isReference = false,
                 const cv::Mat &currentBgr = cv::Mat());
    // 在框选 ROI 内结合 YOLO-Seg / 前景抠图掩膜自动检测必要关键特征点并批量添加
    QVector<int> addTargetsInRoi(const cv::Mat &bgr, const QRect &roi,
                                 TrackingAlgorithm algo, int maxCount = -1,
                                 RoiDetectSummary *summaryOut = nullptr);
    // 全图自动识别前景目标（YOLO-Seg）并在前景内部精准布点
    RoiDetectSummary autoDetectPrimaryObject(const cv::Mat &bgr,
                                             TrackingAlgorithm algo, int maxCount = -1);
    // 根据另一台摄像头提取的 TargetSignature 自动匹配并锁定本画面中的同一目标
    RoiDetectSummary lockTargetBySignature(const cv::Mat &bgr, const TargetSignature &sig,
                                           TrackingAlgorithm algo, int maxCount = -1,
                                           bool clearExistingTargets = true);

    bool removePoint(int id);
    QVector<int> removeLostPoints();
    bool toggleReference(int id);
    void clearPoints();
    void clearTargetPointsKeepRef(); // 清空非参考点，保留静态参考点 REF
    void zeroAllBaselines(); // 将所有当前有效点位置设为新的 (0, 0) 基准并清空峰值/轨迹

    int pointCount() const { return m_points.size(); }
    QVector<PointMeasurement> measurements() const;

    // 处理新的一帧图像并更新全部监测点状态
    QVector<PointMeasurement> processFrame(const cv::Mat &bgr, qint64 timestampMs);

    static QString formatDirectionLabel(double angleDeg, bool hasDirection, bool withAngle = true,
                                        DirectionPlaneMode planeMode = DirectionPlaneMode::HorizontalPlane);

private:
    struct TrackedObjectGroup {
        int groupId = 0;
        int yoloClassId = -1;       // >= 0 表示来自 YOLO-Seg 实例分割（如 39=bottle）
        QString yoloLabel;
        cv::Rect lastBox;           // 最近确认的物体像素外接框
        TargetSignature refSignature; // 完整目标外观指纹（用于防串台到异色同类物体，如紫瓶→黄瓶）
        qint64 lastYoloCheckMs = -1;
        int missedYoloCount = 0;    // 连续 YOLO 校验未找到匹配目标的次数
    };

    struct InternalPoint {
        PointMeasurement pub;
        cv::Mat refPatch;          // 21x21 初始基准模板（防漂移）
        QPointF refPatchBias;      // 基准模板自匹配亚像素零偏校正量（消除抛物线精化固有微偏）
        cv::Mat livePatch;         // 21x21 自适应外观模板（仅在高置信度时更新，防止学习背景）
        bool refPatchChromatic = false; // 测点局部初始是否具有显著颜色（如紫标/蓝盖）
        double refPatchHue = -1.0;      // 测点局部初始主色相 [0..180)
        double lastRefCorr = 1.0;       // 最近一次与初始基准模板的 ZNCC 相关度
        int objectGroupId = 0;     // 所属刚体/YOLO目标组 ID
        QPointF groupRelOffsetPx;  // 相对组质心的初始像素偏移
        QPointF boxNormPos;        // 在 YOLO 外接框内的归一化位置 [0..1]x[0..1]
        bool hasBoxNormPos = false;
        double expectedArea = 0.0; // for circle/LED centroid modes
        double expectedRadius = 8.0;
        QPointF lastValidPx;
        QPointF smoothedPx;
        QPointF lastPathAnchorPx;
        double dirCos = 1.0;
        double dirSin = 0.0;
        bool initializedInImage = false;
        std::deque<std::pair<qint64, QPointF>> history;   // (tsMs, outputUnitsPos) for speed
        std::deque<std::pair<qint64, QPointF>> historyPx; // (tsMs, compensatedPx) for motion direction
    };

    void initializePointInGray(InternalPoint &pt, const cv::Mat &gray, const cv::Mat &bgr = cv::Mat());
    void updateLivePatch(InternalPoint &pt, const cv::Mat &gray, bool forceReplace = false);
    void registerObjectGroup(const QVector<int> &pointIds, const cv::Mat &bgr,
                             int yoloClassId, const QString &yoloLabel,
                             const cv::Rect &objBox, const cv::Mat &fullMask);
    void runYoloRelockIfNeeded(const cv::Mat &bgr, const cv::Mat &gray, qint64 timestampMs);
    QVector<int> addTargetsWithinMask(const cv::Mat &bgr, const cv::Mat &gray,
                                      const cv::Rect &rect, const cv::Mat &fgMask,
                                      TrackingAlgorithm algo, int maxCount);
    bool locateCircleBlob(const cv::Mat &gray, const QPointF &hintPx, double expectedArea,
                          double searchRadius, bool brightMode,
                          QPointF *outPos, double *outArea, double *outQuality) const;
    bool recoverByPatch(const cv::Mat &gray, const cv::Mat &patch,
                        const QPointF &centerHint, double searchRadius, double minCorr,
                        QPointF *outPos, double *outQuality) const;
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
    int m_nextGroupId = 1;
    QVector<TrackedObjectGroup> m_groups;
    QVector<InternalPoint> m_points;
};
