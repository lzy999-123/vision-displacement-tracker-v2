#pragma once

#include <QMutex>
#include <QPointF>
#include <QRect>
#include <QString>
#include <QVector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

struct SegmentedInstance {
    int classId = -1;
    QString className;
    QString classNameZh;
    float confidence = 0.0f;
    cv::Rect box;               // 原图坐标下的外接矩形
    cv::Mat mask;               // 原图尺寸 CV_8UC1 (0 / 255)
    QVector<QPointF> contour;   // 简化后的前景轮廓多边形（原图坐标）
    bool isBackgroundFurniture = false;
};

class YoloSegmenter
{
public:
    static YoloSegmenter &instance();

    bool ensureLoaded(QString *errorOut = nullptr);
    bool isAvailable() const;
    QString modelPath() const;

    // 对整帧 BGR 图像执行一次 YOLOv8-Seg 实例分割（线程安全，按需调用）
    QVector<SegmentedInstance> segment(const cv::Mat &bgr,
                                       float confThreshold = 0.25f,
                                       float iouThreshold = 0.45f);
    // 非阻塞版本：若另一通道正在推理则立刻跳过并返回 ranOut=false，避免阻塞视频帧处理线程
    QVector<SegmentedInstance> trySegment(const cv::Mat &bgr,
                                          bool *ranOut = nullptr,
                                          float confThreshold = 0.25f,
                                          float iouThreshold = 0.45f);

    // 从分割结果中选择与用户框选 ROI 匹配度最高的前景物体
    static int matchBestForRoi(const QVector<SegmentedInstance> &instances, const cv::Rect &roi);

    // 自动识物：优先选择桌面可移动前景物体（如瓶子/杯子等），跳过椅子/桌子等静态背景家具
    static int pickPrimaryTarget(const QVector<SegmentedInstance> &instances, const cv::Size &imgSize);

    static QString classNameEn(int classId);
    static QString classNameZh(int classId);
    static bool isStaticFurnitureClass(int classId);

private:
    YoloSegmenter() = default;
    QVector<SegmentedInstance> segmentLocked(const cv::Mat &bgr, float confThreshold, float iouThreshold);
    static QString locateModelFile();

    mutable QMutex m_mutex;
    cv::dnn::Net m_net;
    bool m_loadAttempted = false;
    bool m_loaded = false;
    QString m_modelPath;
    QString m_lastError;
};
