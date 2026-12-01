#include "yolosegmenter.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace {
constexpr int kInputSize = 640;

const char *kCocoNamesEn[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
};

QString lookupZhName(int classId)
{
    switch (classId) {
    case 0: return QStringLiteral("人");
    case 24: return QStringLiteral("背包");
    case 26: return QStringLiteral("手提包");
    case 28: return QStringLiteral("行李箱");
    case 32: return QStringLiteral("球类");
    case 39: return QStringLiteral("瓶子");
    case 40: return QStringLiteral("高脚杯");
    case 41: return QStringLiteral("杯子");
    case 45: return QStringLiteral("碗");
    case 46: return QStringLiteral("香蕉");
    case 47: return QStringLiteral("苹果");
    case 56: return QStringLiteral("椅子");
    case 57: return QStringLiteral("沙发");
    case 58: return QStringLiteral("盆栽");
    case 59: return QStringLiteral("床");
    case 60: return QStringLiteral("餐桌");
    case 62: return QStringLiteral("显示器");
    case 63: return QStringLiteral("笔记本");
    case 64: return QStringLiteral("鼠标");
    case 65: return QStringLiteral("遥控器");
    case 66: return QStringLiteral("键盘");
    case 67: return QStringLiteral("手机");
    case 73: return QStringLiteral("书本");
    case 74: return QStringLiteral("时钟");
    case 75: return QStringLiteral("花瓶");
    case 76: return QStringLiteral("剪刀");
    case 77: return QStringLiteral("玩偶");
    default: return YoloSegmenter::classNameEn(classId);
    }
}

QVector<QPointF> extractMainContour(const cv::Mat &mask)
{
    QVector<QPointF> out;
    if (mask.empty())
        return out;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty())
        return out;

    size_t bestIdx = 0;
    double bestArea = 0.0;
    for (size_t i = 0; i < contours.size(); ++i) {
        const double a = cv::contourArea(contours[i]);
        if (a > bestArea) {
            bestArea = a;
            bestIdx = i;
        }
    }
    if (bestArea < 16.0)
        return out;

    std::vector<cv::Point> approx;
    const double eps = std::max(1.5, 0.008 * cv::arcLength(contours[bestIdx], true));
    cv::approxPolyDP(contours[bestIdx], approx, eps, true);
    out.reserve(int(approx.size()));
    for (const auto &pt : approx)
        out.append(QPointF(pt.x, pt.y));
    return out;
}
} // namespace

YoloSegmenter &YoloSegmenter::instance()
{
    static YoloSegmenter s_instance;
    return s_instance;
}

QString YoloSegmenter::classNameEn(int classId)
{
    if (classId >= 0 && classId < 80)
        return QString::fromLatin1(kCocoNamesEn[classId]);
    return QStringLiteral("object");
}

QString YoloSegmenter::classNameZh(int classId)
{
    return lookupZhName(classId);
}

bool YoloSegmenter::isStaticFurnitureClass(int classId)
{
    // 静态背景家具/大型设施（自动识物时降权，避免自动选中椅子/桌子/显示器）
    switch (classId) {
    case 13: // bench
    case 56: // chair
    case 57: // couch
    case 58: // potted plant
    case 59: // bed
    case 60: // dining table
    case 61: // toilet
    case 62: // tv
    case 68: // microwave
    case 69: // oven
    case 71: // sink
    case 72: // refrigerator
        return true;
    default:
        return false;
    }
}

QString YoloSegmenter::locateModelFile()
{
    QStringList searchRoots;
    if (QCoreApplication::instance())
        searchRoots << QCoreApplication::applicationDirPath();
    searchRoots << QDir::currentPath();

    const QStringList relPaths = {
        QStringLiteral("models/yolov8n-seg.onnx"),
        QStringLiteral("yolov8n-seg.onnx"),
        QStringLiteral("host/models/yolov8n-seg.onnx")
    };

    for (const QString &root : searchRoots) {
        QDir dir(root);
        for (int depth = 0; depth < 5; ++depth) {
            for (const QString &rel : relPaths) {
                const QString cand = dir.absoluteFilePath(rel);
                if (QFileInfo::exists(cand) && QFileInfo(cand).isFile())
                    return cand;
            }
            if (!dir.cdUp())
                break;
        }
    }
    return QString();
}

bool YoloSegmenter::ensureLoaded(QString *errorOut)
{
    QMutexLocker locker(&m_mutex);
    if (m_loaded)
        return true;
    if (m_loadAttempted && !m_loaded) {
        if (errorOut) *errorOut = m_lastError;
        return false;
    }

    m_loadAttempted = true;
    m_modelPath = locateModelFile();
    if (m_modelPath.isEmpty()) {
        m_lastError = QStringLiteral("未找到模型文件 models/yolov8n-seg.onnx");
        if (errorOut) *errorOut = m_lastError;
        return false;
    }

    // 通过 QFile 读入内存缓冲再传给 OpenCV，彻底规避 Windows 中文路径编码问题
    QFile file(m_modelPath);
    if (!file.open(QIODevice::ReadOnly)) {
        m_lastError = QStringLiteral("无法读取模型文件：%1").arg(m_modelPath);
        if (errorOut) *errorOut = m_lastError;
        return false;
    }
    const QByteArray bytes = file.readAll();
    file.close();
    if (bytes.isEmpty()) {
        m_lastError = QStringLiteral("模型文件为空：%1").arg(m_modelPath);
        if (errorOut) *errorOut = m_lastError;
        return false;
    }

    try {
        m_net = cv::dnn::readNetFromONNX(bytes.constData(), size_t(bytes.size()));
        m_net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        m_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        m_loaded = !m_net.empty();
        if (!m_loaded)
            m_lastError = QStringLiteral("OpenCV DNN 加载 ONNX 模型失败");
    } catch (const cv::Exception &e) {
        m_loaded = false;
        m_lastError = QString::fromStdString(e.what());
    }

    if (!m_loaded && errorOut)
        *errorOut = m_lastError;
    return m_loaded;
}

bool YoloSegmenter::isAvailable() const
{
    QMutexLocker locker(&m_mutex);
    if (m_loaded) return true;
    return !locateModelFile().isEmpty();
}

QString YoloSegmenter::modelPath() const
{
    QMutexLocker locker(&m_mutex);
    return m_modelPath.isEmpty() ? locateModelFile() : m_modelPath;
}

QVector<SegmentedInstance> YoloSegmenter::segment(const cv::Mat &bgr,
                                                  float confThreshold,
                                                  float iouThreshold)
{
    if (bgr.empty() || bgr.channels() != 3)
        return {};
    if (!ensureLoaded())
        return {};
    QMutexLocker locker(&m_mutex);
    return segmentLocked(bgr, confThreshold, iouThreshold);
}

QVector<SegmentedInstance> YoloSegmenter::trySegment(const cv::Mat &bgr,
                                                     bool *ranOut,
                                                     float confThreshold,
                                                     float iouThreshold)
{
    if (ranOut) *ranOut = false;
    if (bgr.empty() || bgr.channels() != 3)
        return {};
    if (!m_loaded) {
        if (!m_mutex.tryLock())
            return {};
        m_mutex.unlock();
        if (!ensureLoaded())
            return {};
    }
    if (!m_mutex.tryLock())
        return {};
    struct UnlockGuard {
        QMutex *m = nullptr;
        ~UnlockGuard() { if (m) m->unlock(); }
    } guard{&m_mutex};
    if (ranOut) *ranOut = true;
    return segmentLocked(bgr, confThreshold, iouThreshold);
}

QVector<SegmentedInstance> YoloSegmenter::segmentLocked(const cv::Mat &bgr,
                                                        float confThreshold,
                                                        float iouThreshold)
{
    QVector<SegmentedInstance> results;

    const int imgW = bgr.cols;
    const int imgH = bgr.rows;
    const float scale = std::min(float(kInputSize) / float(imgW), float(kInputSize) / float(imgH));
    const int newW = std::max(1, int(std::round(imgW * scale)));
    const int newH = std::max(1, int(std::round(imgH * scale)));
    const int padLeft = (kInputSize - newW) / 2;
    const int padTop = (kInputSize - newH) / 2;
    const int padRight = kInputSize - newW - padLeft;
    const int padBottom = kInputSize - newH - padTop;

    cv::Mat resized, padded;
    cv::resize(bgr, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
    cv::copyMakeBorder(resized, padded, padTop, padBottom, padLeft, padRight,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    cv::Mat blob;
    cv::dnn::blobFromImage(padded, blob, 1.0 / 255.0, cv::Size(kInputSize, kInputSize),
                           cv::Scalar(), true, false, CV_32F);

    std::vector<cv::Mat> outs;
    try {
        m_net.setInput(blob);
        m_net.forward(outs, m_net.getUnconnectedOutLayersNames());
    } catch (const cv::Exception &) {
        return results;
    }

    if (outs.size() < 2)
        return results;

    // 区分检测头输出 [1, 116, 8400] 与原型掩膜输出 [1, 32, 160, 160]
    cv::Mat detRaw, protoRaw;
    for (const auto &o : outs) {
        if (o.dims == 4)
            protoRaw = o;
        else if (o.dims == 3)
            detRaw = o;
    }
    if (detRaw.empty() || protoRaw.empty())
        return results;

    const int numMasks = protoRaw.size[1];
    const int protoH = protoRaw.size[2];
    const int protoW = protoRaw.size[3];
    if (numMasks <= 0 || protoH <= 0 || protoW <= 0)
        return results;

    // 将 detRaw 统一转为 (numAnchors x channels) 的 CV_32F 矩阵
    const int d1 = detRaw.size[1];
    const int d2 = detRaw.size[2];
    cv::Mat detMat;
    if (d1 < d2) {
        cv::Mat m(d1, d2, CV_32F, detRaw.ptr<float>());
        cv::transpose(m, detMat); // (8400, 116)
    } else {
        detMat = cv::Mat(d1, d2, CV_32F, detRaw.ptr<float>()).clone();
    }

    const int cols = detMat.cols;
    const int numClasses = cols - 4 - numMasks;
    if (numClasses <= 0)
        return results;

    std::vector<cv::Rect> nmsBoxes;
    std::vector<cv::Rect> origBoxes;
    std::vector<float> scores;
    std::vector<int> classIds;
    std::vector<cv::Mat> maskCoeffs;

    for (int i = 0; i < detMat.rows; ++i) {
        const float *row = detMat.ptr<float>(i);
        const float *clsPtr = row + 4;
        int bestCls = 0;
        float bestScore = clsPtr[0];
        for (int c = 1; c < numClasses; ++c) {
            if (clsPtr[c] > bestScore) {
                bestScore = clsPtr[c];
                bestCls = c;
            }
        }
        if (bestScore < confThreshold)
            continue;

        const float cx = row[0];
        const float cy = row[1];
        const float bw = row[2];
        const float bh = row[3];

        const int x1 = std::clamp(int(std::floor((cx - 0.5f * bw - padLeft) / scale)), 0, imgW - 1);
        const int y1 = std::clamp(int(std::floor((cy - 0.5f * bh - padTop) / scale)), 0, imgH - 1);
        const int x2 = std::clamp(int(std::ceil((cx + 0.5f * bw - padLeft) / scale)), 1, imgW);
        const int y2 = std::clamp(int(std::ceil((cy + 0.5f * bh - padTop) / scale)), 1, imgH);
        const int w = x2 - x1;
        const int h = y2 - y1;
        if (w < 6 || h < 6)
            continue;

        const cv::Rect box(x1, y1, w, h);
        // 分类别偏移 NMS，避免背景椅子框与前景水瓶框互相抑制
        const int clsOffset = bestCls * 4096;
        nmsBoxes.emplace_back(x1 + clsOffset, y1 + clsOffset, w, h);
        origBoxes.push_back(box);
        scores.push_back(bestScore);
        classIds.push_back(bestCls);

        cv::Mat coeff(1, numMasks, CV_32F);
        std::memcpy(coeff.ptr<float>(), row + 4 + numClasses, size_t(numMasks) * sizeof(float));
        maskCoeffs.push_back(std::move(coeff));
    }

    if (nmsBoxes.empty())
        return results;

    std::vector<int> kept;
    cv::dnn::NMSBoxes(nmsBoxes, scores, confThreshold, iouThreshold, kept);
    if (kept.empty())
        return results;

    // proto2D: (numMasks, protoH * protoW)
    cv::Mat proto2D(numMasks, protoH * protoW, CV_32F, protoRaw.ptr<float>());
    const float protoScaleX = float(protoW) / float(kInputSize);
    const float protoScaleY = float(protoH) / float(kInputSize);
    const int cropPx = std::clamp(int(std::round(padLeft * protoScaleX)), 0, protoW - 1);
    const int cropPy = std::clamp(int(std::round(padTop * protoScaleY)), 0, protoH - 1);
    const int cropPw = std::clamp(int(std::round(newW * protoScaleX)), 1, protoW - cropPx);
    const int cropPh = std::clamp(int(std::round(newH * protoScaleY)), 1, protoH - cropPy);
    const cv::Rect validProtoRect(cropPx, cropPy, cropPw, cropPh);

    for (int idx : kept) {
        cv::Mat rawMask = maskCoeffs[idx] * proto2D; // (1, protoH*protoW)
        rawMask = rawMask.reshape(1, protoH);        // (protoH, protoW)

        // 裁剪去掉 letterbox 黑边区域，再缩放到原图目标框尺寸
        const cv::Mat unpadded = rawMask(validProtoRect);
        const cv::Rect &box = origBoxes[idx];

        const int mx1 = std::clamp(int(std::floor(float(box.x) * cropPw / float(imgW))), 0, cropPw - 1);
        const int my1 = std::clamp(int(std::floor(float(box.y) * cropPh / float(imgH))), 0, cropPh - 1);
        const int mx2 = std::clamp(int(std::ceil(float(box.x + box.width) * cropPw / float(imgW))), mx1 + 1, cropPw);
        const int my2 = std::clamp(int(std::ceil(float(box.y + box.height) * cropPh / float(imgH))), my1 + 1, cropPh);

        cv::Mat boxProto = unpadded(cv::Rect(mx1, my1, mx2 - mx1, my2 - my1)).clone();
        // Sigmoid: 1 / (1 + exp(-x))
        cv::exp(-boxProto, boxProto);
        boxProto = 1.0f / (1.0f + boxProto);

        cv::Mat resizedProb;
        cv::resize(boxProto, resizedProb, box.size(), 0, 0, cv::INTER_LINEAR);

        cv::Mat binBox;
        cv::threshold(resizedProb, binBox, 0.5, 255.0, cv::THRESH_BINARY);
        binBox.convertTo(binBox, CV_8UC1);

        cv::Mat fullMask = cv::Mat::zeros(imgH, imgW, CV_8UC1);
        binBox.copyTo(fullMask(box));

        if (cv::countNonZero(fullMask) < 25)
            continue;

        SegmentedInstance inst;
        inst.classId = classIds[idx];
        inst.className = classNameEn(inst.classId);
        inst.classNameZh = classNameZh(inst.classId);
        inst.confidence = scores[idx];
        inst.box = box;
        inst.mask = std::move(fullMask);
        inst.contour = extractMainContour(inst.mask);
        inst.isBackgroundFurniture = isStaticFurnitureClass(inst.classId);
        results.append(std::move(inst));
    }

    return results;
}

int YoloSegmenter::matchBestForRoi(const QVector<SegmentedInstance> &instances, const cv::Rect &roi)
{
    if (instances.isEmpty() || roi.area() <= 0)
        return -1;

    int bestIdx = -1;
    double bestScore = 0.0;

    for (int i = 0; i < instances.size(); ++i) {
        const auto &inst = instances[i];
        const cv::Rect interBox = inst.box & roi;
        if (interBox.area() <= 0)
            continue;

        const double totalMaskPx = double(cv::countNonZero(inst.mask));
        if (totalMaskPx < 25.0)
            continue;

        const cv::Rect clampedRoi = roi & cv::Rect(0, 0, inst.mask.cols, inst.mask.rows);
        if (clampedRoi.area() <= 0)
            continue;
        const double maskInRoiPx = double(cv::countNonZero(inst.mask(clampedRoi)));
        if (maskInRoiPx < 20.0)
            continue;

        const double instContainment = maskInRoiPx / totalMaskPx;        // 物体有多少比例落在用户框内
        const double roiFill = maskInRoiPx / double(clampedRoi.area());  // 用户框内有多少面积属于该物体
        const double boxUnion = double(inst.box.area() + clampedRoi.area() - interBox.area());
        const double boxIou = (boxUnion > 0.0) ? (double(interBox.area()) / boxUnion) : 0.0;

        // 过滤掉远大于用户框的背景物体（例如用户框住水瓶，背后整把椅子只有一小角落在框里）
        if (instContainment < 0.32 && boxIou < 0.25)
            continue;
        if (roiFill < 0.05)
            continue;

        // 非家具前景物体略微加权，避免同框内背景椅子盖过前景瓶子
        const double fgBonus = inst.isBackgroundFurniture ? 0.72 : 1.08;
        const double score = (0.45 * boxIou + 0.35 * instContainment + 0.12 * roiFill + 0.08 * inst.confidence) * fgBonus;
        if (score > bestScore) {
            bestScore = score;
            bestIdx = i;
        }
    }

    return (bestScore >= 0.22) ? bestIdx : -1;
}

int YoloSegmenter::pickPrimaryTarget(const QVector<SegmentedInstance> &instances, const cv::Size &imgSize)
{
    if (instances.isEmpty() || imgSize.area() <= 0)
        return -1;

    const double imgArea = double(imgSize.area());
    const cv::Point2d imgCenter(imgSize.width * 0.5, imgSize.height * 0.5);
    const double maxDist = std::hypot(imgCenter.x, imgCenter.y);

    auto scoreCandidate = [&](const SegmentedInstance &inst) {
        const double areaFrac = double(cv::countNonZero(inst.mask)) / imgArea;
        if (areaFrac < 0.002 || areaFrac > 0.75)
            return -1.0;
        const cv::Point2d c(inst.box.x + inst.box.width * 0.5, inst.box.y + inst.box.height * 0.5);
        const double centerWeight = 1.0 - 0.35 * (std::hypot(c.x - imgCenter.x, c.y - imgCenter.y) / std::max(1.0, maxDist));
        // 偏好桌面可移动物体（瓶子、杯子、手机等）
        double classPrior = 1.0;
        if (inst.classId == 39 || inst.classId == 41 || inst.classId == 40 || inst.classId == 67)
            classPrior = 1.25;
        else if (inst.classId == 0) // person
            classPrior = 0.65;
        return double(inst.confidence) * centerWeight * classPrior * std::sqrt(std::min(areaFrac, 0.25));
    };

    int bestFgIdx = -1;
    double bestFgScore = -1.0;
    int bestAnyIdx = -1;
    double bestAnyScore = -1.0;

    for (int i = 0; i < instances.size(); ++i) {
        const double s = scoreCandidate(instances[i]);
        if (s > bestAnyScore) {
            bestAnyScore = s;
            bestAnyIdx = i;
        }
        if (!instances[i].isBackgroundFurniture && s > bestFgScore) {
            bestFgScore = s;
            bestFgIdx = i;
        }
    }

    return (bestFgIdx >= 0) ? bestFgIdx : bestAnyIdx;
}
