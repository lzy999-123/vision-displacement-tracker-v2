#include "channel.h"

#include <QElapsedTimer>
#include <QMetaObject>
#include <opencv2/imgproc.hpp>

namespace {
constexpr int kMaxPendingResults = 2;

QImage toQImage(const cv::Mat &bgr)
{
    QImage image(bgr.cols, bgr.rows, QImage::Format_RGB888);
    cv::Mat rgb(bgr.rows, bgr.cols, CV_8UC3, image.bits(), size_t(image.bytesPerLine()));
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    return image;
}

cv::Mat enhanceForDisplay(const cv::Mat &bgr)
{
    if (bgr.empty() || bgr.type() != CV_8UC3) return bgr;
    cv::Mat blurred, sharp, contrasted, gray, gray3, out;
    cv::GaussianBlur(bgr, blurred, cv::Size(3, 3), 0.9);
    cv::addWeighted(bgr, 1.32, blurred, -0.32, 0.0, sharp);
    sharp.convertTo(contrasted, -1, 1.10, -10.0);
    cv::cvtColor(contrasted, gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(gray, gray3, cv::COLOR_GRAY2BGR);
    cv::addWeighted(contrasted, 1.22, gray3, -0.22, 0.0, out);
    return out;
}
} // namespace

ChannelWorker::ChannelWorker(std::shared_ptr<std::atomic<int>> pending,
                             std::shared_ptr<std::atomic<bool>> detectBusy)
    : m_pending(std::move(pending)), m_detectBusy(std::move(detectBusy))
{
}

void ChannelWorker::init()
{
    m_mjpegStream = new MjpegStream(this);
    connect(m_mjpegStream, &MjpegStream::frameDecoded, this, &ChannelWorker::onFrame);
    connect(m_mjpegStream, &MjpegStream::stateChanged, this, &ChannelWorker::stateChanged);

    m_udpStream = new UdpStream(this);
    connect(m_udpStream, &UdpStream::frameDecoded, this, &ChannelWorker::onFrame);
    connect(m_udpStream, &UdpStream::stateChanged, this, &ChannelWorker::stateChanged);
    connect(m_udpStream, &UdpStream::videoProfileApplied, this, &ChannelWorker::videoProfileApplied);
}

void ChannelWorker::open(const QUrl &url)
{
    close();
    m_fpsWindowStart = -1;
    m_fpsFrames = 0;
    m_fps = 0.0;
    if (url.scheme().toLower() == QStringLiteral("udp")) {
        if (m_udpStream) {
            emit activeStreamChanged(url);
            m_udpStream->open(url);
        }
    } else {
        if (m_mjpegStream) {
            emit activeStreamChanged(url);
            m_mjpegStream->open(url);
        }
    }
}

void ChannelWorker::close()
{
    if (m_udpStream) m_udpStream->close();
    if (m_mjpegStream) m_mjpegStream->close();
    m_lastBgr.release();
    m_lastFrameAtMs = -1;
    m_segContourPx.clear();
    m_segLabel.clear();
    m_segHighlightUntilMs = -1;
    m_tracker.clearPoints();
}

void ChannelWorker::setRotate180(bool rotate)
{
    if (m_rotate180 == rotate) return;
    m_rotate180 = rotate;
    m_tracker.clearPoints();
    m_lastBgr.release();
}

void ChannelWorker::setImageEnhance(bool enable)
{
    m_imageEnhance = enable;
}

void ChannelWorker::setTrackerConfig(const TrackerConfig &cfg)
{
    m_tracker.setConfig(cfg);
    if (!m_lastBgr.empty())
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::setCalibration(const ScaleCalibration &cal)
{
    m_tracker.setCalibration(cal);
    if (!m_lastBgr.empty())
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::resetCalibration()
{
    ScaleCalibration cal;
    m_tracker.setCalibration(cal);
    if (!m_lastBgr.empty())
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::addPoint(const QPointF &posPx, int algorithm, bool isReference)
{
    const int id = m_tracker.addPoint(posPx, static_cast<TrackingAlgorithm>(algorithm), isReference, m_lastBgr);
    if (id < 0) {
        emit infoMessage(QStringLiteral("本通道监测点已达上限（%1 个），请先清理旧点或丢失点")
                             .arg(MultiPointTracker::kMaxPointsPerChannel));
        return;
    }
    if (!m_lastBgr.empty())
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::addTargetsInRoi(const QRect &roi, int algorithm, bool clearExistingTargets)
{
    struct BusyReset {
        std::shared_ptr<std::atomic<bool>> flag;
        ~BusyReset() { if (flag) flag->store(false); }
    } resetGuard{m_detectBusy};

    if (m_lastBgr.empty()) return;
    if (clearExistingTargets)
        m_tracker.clearTargetPointsKeepRef();
    if (m_tracker.pointCount() >= MultiPointTracker::kMaxPointsPerChannel) {
        emit infoMessage(QStringLiteral("本通道监测点已达上限（%1 个），请先清理旧点")
                             .arg(MultiPointTracker::kMaxPointsPerChannel));
        return;
    }
    RoiDetectSummary summary;
    m_tracker.addTargetsInRoi(m_lastBgr, roi, static_cast<TrackingAlgorithm>(algorithm), -1, &summary);
    if (!summary.contourPx.isEmpty()) {
        m_segContourPx = summary.contourPx;
        m_segLabel = summary.usedYoloSeg ? (QStringLiteral("YOLO-Seg: ") + summary.detectedLabel) : summary.detectedLabel;
        m_segHighlightUntilMs = (m_lastFrameAtMs >= 0) ? (m_lastFrameAtMs + 2800) : -1;
    }
    if (summary.usedYoloSeg) {
        emit infoMessage(QStringLiteral("YOLO-Seg 识别到【%1】，提取关键特征点 %2 个")
                             .arg(summary.detectedLabel).arg(summary.addedIds.size()));
    } else if (summary.usedGrabCut) {
        emit infoMessage(QStringLiteral("未命中已知类别，已通过前景抠图提取关键特征点 %1 个")
                             .arg(summary.addedIds.size()));
    } else {
        emit infoMessage(QStringLiteral("框选区域 (%1×%2) 内提取关键特征点 %3 个")
                             .arg(roi.width()).arg(roi.height()).arg(summary.addedIds.size()));
    }
    if (!summary.addedIds.isEmpty() && summary.signature.valid)
        emit targetLockedSignature(summary.signature);
    emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::autoDetectTargets(int algorithm, bool clearExistingTargets)
{
    struct BusyReset {
        std::shared_ptr<std::atomic<bool>> flag;
        ~BusyReset() { if (flag) flag->store(false); }
    } resetGuard{m_detectBusy};

    if (m_lastBgr.empty()) {
        emit infoMessage(QStringLiteral("当前通道尚未收到图像，无法自动识物"));
        return;
    }
    if (clearExistingTargets)
        m_tracker.clearTargetPointsKeepRef();
    if (m_tracker.pointCount() >= MultiPointTracker::kMaxPointsPerChannel) {
        emit infoMessage(QStringLiteral("本通道监测点已达上限（%1 个），请先清理旧点")
                             .arg(MultiPointTracker::kMaxPointsPerChannel));
        return;
    }
    const RoiDetectSummary summary = m_tracker.autoDetectPrimaryObject(
        m_lastBgr, static_cast<TrackingAlgorithm>(algorithm), -1);
    if (summary.usedYoloSeg && !summary.contourPx.isEmpty()) {
        m_segContourPx = summary.contourPx;
        m_segLabel = QStringLiteral("YOLO-Seg: ") + summary.detectedLabel;
        m_segHighlightUntilMs = (m_lastFrameAtMs >= 0) ? (m_lastFrameAtMs + 2800) : -1;
        emit infoMessage(QStringLiteral("YOLO-Seg 自动识别【%1】，已提取关键特征点 %2 个")
                             .arg(summary.detectedLabel).arg(summary.addedIds.size()));
        if (!summary.addedIds.isEmpty() && summary.signature.valid)
            emit targetLockedSignature(summary.signature);
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
    } else {
        emit infoMessage(QStringLiteral("YOLO-Seg 未在当前画面识别到目标，请手动拖拽框选"));
    }
}

void ChannelWorker::lockMatchingTarget(const TargetSignature &sig, int algorithm, bool clearExistingTargets)
{
    struct BusyReset {
        std::shared_ptr<std::atomic<bool>> flag;
        ~BusyReset() { if (flag) flag->store(false); }
    } resetGuard{m_detectBusy};

    if (m_lastBgr.empty() || !sig.valid)
        return;
    const RoiDetectSummary summary = m_tracker.lockTargetBySignature(
        m_lastBgr, sig, static_cast<TrackingAlgorithm>(algorithm), -1, clearExistingTargets);
    if (!summary.addedIds.isEmpty()) {
        if (!summary.contourPx.isEmpty()) {
            m_segContourPx = summary.contourPx;
            m_segLabel = summary.usedYoloSeg
                ? (QStringLiteral("双摄联动: ") + summary.detectedLabel)
                : QStringLiteral("双摄联动: 颜色匹配");
            m_segHighlightUntilMs = (m_lastFrameAtMs >= 0) ? (m_lastFrameAtMs + 2800) : -1;
        }
        emit infoMessage(QStringLiteral("双摄联动自动锁定【%1】（外观匹配 %2%），提取关键特征点 %3 个")
                             .arg(summary.detectedLabel.isEmpty() ? sig.yoloLabel : summary.detectedLabel)
                             .arg(int(std::round(summary.matchConfidence * 100.0)))
                             .arg(summary.addedIds.size()));
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
    } else {
        emit infoMessage(QStringLiteral("双摄联动未在对侧画面找到匹配的【%1】，请确认目标在视野内或手动框选")
                             .arg(sig.yoloLabel.isEmpty() ? QStringLiteral("目标") : sig.yoloLabel));
    }
}

void ChannelWorker::removePoint(int id)
{
    m_tracker.removePoint(id);
    if (!m_lastBgr.empty())
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::removeLostPoints()
{
    const auto removed = m_tracker.removeLostPoints();
    if (!removed.isEmpty() && !m_lastBgr.empty())
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::toggleReference(int id)
{
    m_tracker.toggleReference(id);
    if (!m_lastBgr.empty())
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::clearPoints()
{
    m_tracker.clearPoints();
    m_segContourPx.clear();
    m_segLabel.clear();
    m_segHighlightUntilMs = -1;
    if (!m_lastBgr.empty())
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::zeroBaselines()
{
    m_tracker.zeroAllBaselines();
    if (!m_lastBgr.empty())
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::onFrame(const cv::Mat &bgr, quint64 seq, qint64 receivedMs)
{
    if (bgr.empty()) return;

    QElapsedTimer timer;
    timer.start();

    cv::Mat frame = bgr;
    if (m_rotate180)
        cv::rotate(bgr, frame, cv::ROTATE_180);

    if (m_fpsWindowStart < 0)
        m_fpsWindowStart = receivedMs;
    ++m_fpsFrames;
    const qint64 elapsed = receivedMs - m_fpsWindowStart;
    if (elapsed >= 1000) {
        m_fps = double(m_fpsFrames) * 1000.0 / double(elapsed);
        m_fpsWindowStart = receivedMs;
        m_fpsFrames = 0;
    }

    m_lastBgr = frame.clone();
    m_lastSeq = seq;
    m_lastFrameAtMs = receivedMs;

    m_tracker.processFrame(m_lastBgr, receivedMs);
    const double procMs = double(timer.nsecsElapsed()) / 1e6;

    emitSnapshot(seq, receivedMs, procMs);
}

void ChannelWorker::emitSnapshot(quint64 seq, qint64 timestampMs, double processMs)
{
    if (m_pending->load() >= kMaxPendingResults)
        return;

    ChannelResult result;
    result.seq = seq;
    result.revision = m_revision;
    result.observedAtMs = timestampMs;
    result.fps = m_fps;
    result.processMs = processMs;
    result.calibration = m_tracker.calibration();
    result.unitIsMm = result.calibration.isCalibrated();
    result.points = m_tracker.measurements();
    if (!m_segContourPx.isEmpty()) {
        if (m_segHighlightUntilMs < 0 || timestampMs <= m_segHighlightUntilMs) {
            result.segContourPx = m_segContourPx;
            result.segLabel = m_segLabel;
            result.segHighlightUntilMs = m_segHighlightUntilMs;
        } else {
            m_segContourPx.clear();
            m_segLabel.clear();
            m_segHighlightUntilMs = -1;
        }
    }

    for (const auto &pt : result.points) {
        if (pt.isReference && pt.valid)
            result.refActive = true;
        if (!pt.isReference && pt.valid) {
            result.maxDispOutput = std::max(result.maxDispOutput, pt.displacement);
            if (pt.alarmed)
                result.hasAlarm = true;
        }
    }

    const cv::Mat dispMat = m_imageEnhance ? enhanceForDisplay(m_lastBgr) : m_lastBgr;
    result.image = toQImage(dispMat);

    m_pending->fetch_add(1);
    emit resultReady(result);
}

// ---------------- Channel ----------------

Channel::Channel(QObject *parent)
    : QObject(parent),
      m_pending(std::make_shared<std::atomic<int>>(0)),
      m_detectBusy(std::make_shared<std::atomic<bool>>(false))
{
    qRegisterMetaType<ChannelResult>("ChannelResult");
    qRegisterMetaType<MjpegStream::State>("MjpegStream::State");
    qRegisterMetaType<TrackerConfig>("TrackerConfig");
    qRegisterMetaType<ScaleCalibration>("ScaleCalibration");
    qRegisterMetaType<PointMeasurement>("PointMeasurement");
    qRegisterMetaType<TargetSignature>("TargetSignature");

    m_worker = new ChannelWorker(m_pending, m_detectBusy);
    m_worker->moveToThread(&m_thread);
    connect(&m_thread, &QThread::started, m_worker, &ChannelWorker::init);
    connect(&m_thread, &QThread::finished, m_worker, &QObject::deleteLater);

    connect(m_worker, &ChannelWorker::resultReady, this, &Channel::resultReady);
    connect(m_worker, &ChannelWorker::stateChanged, this, &Channel::stateChanged);
    connect(m_worker, &ChannelWorker::activeStreamChanged, this, &Channel::activeStreamChanged);
    connect(m_worker, &ChannelWorker::videoProfileApplied, this, &Channel::videoProfileApplied);
    connect(m_worker, &ChannelWorker::infoMessage, this, &Channel::infoMessage);
    connect(m_worker, &ChannelWorker::targetLockedSignature, this, &Channel::targetLockedSignature);

    m_thread.start();
}

Channel::~Channel()
{
    m_thread.quit();
    m_thread.wait();
}

void Channel::open(const QUrl &url)
{
    const quint64 rev = ++m_revision;
    QMetaObject::invokeMethod(m_worker, "setRevision", Qt::QueuedConnection, Q_ARG(quint64, rev));
    QMetaObject::invokeMethod(m_worker, "open", Qt::QueuedConnection, Q_ARG(QUrl, url));
}

void Channel::close()
{
    ++m_revision;
    QMetaObject::invokeMethod(m_worker, "setRevision", Qt::QueuedConnection, Q_ARG(quint64, m_revision));
    QMetaObject::invokeMethod(m_worker, "close", Qt::QueuedConnection);
}

void Channel::setRotate180(bool rotate)
{
    QMetaObject::invokeMethod(m_worker, "setRotate180", Qt::QueuedConnection, Q_ARG(bool, rotate));
}

void Channel::setImageEnhance(bool enable)
{
    QMetaObject::invokeMethod(m_worker, "setImageEnhance", Qt::QueuedConnection, Q_ARG(bool, enable));
}

void Channel::setTrackerConfig(const TrackerConfig &cfg)
{
    QMetaObject::invokeMethod(m_worker, "setTrackerConfig", Qt::QueuedConnection, Q_ARG(TrackerConfig, cfg));
}

void Channel::setCalibration(const ScaleCalibration &cal)
{
    QMetaObject::invokeMethod(m_worker, "setCalibration", Qt::QueuedConnection, Q_ARG(ScaleCalibration, cal));
}

void Channel::resetCalibration()
{
    QMetaObject::invokeMethod(m_worker, "resetCalibration", Qt::QueuedConnection);
}

void Channel::addPoint(const QPointF &posPx, TrackingAlgorithm algo, bool isReference)
{
    QMetaObject::invokeMethod(m_worker, "addPoint", Qt::QueuedConnection,
                              Q_ARG(QPointF, posPx), Q_ARG(int, int(algo)), Q_ARG(bool, isReference));
}

void Channel::addTargetsInRoi(const QRect &roi, TrackingAlgorithm algo, bool clearExistingTargets)
{
    if (m_detectBusy->exchange(true))
        return; // 上一次识物/抠图尚未结束，丢弃重复排队请求防止线程积压卡死
    QMetaObject::invokeMethod(m_worker, "addTargetsInRoi", Qt::QueuedConnection,
                              Q_ARG(QRect, roi), Q_ARG(int, int(algo)),
                              Q_ARG(bool, clearExistingTargets));
}

void Channel::autoDetectTargets(TrackingAlgorithm algo, bool clearExistingTargets)
{
    if (m_detectBusy->exchange(true))
        return;
    QMetaObject::invokeMethod(m_worker, "autoDetectTargets", Qt::QueuedConnection,
                              Q_ARG(int, int(algo)), Q_ARG(bool, clearExistingTargets));
}

void Channel::lockMatchingTarget(const TargetSignature &sig, TrackingAlgorithm algo, bool clearExistingTargets)
{
    if (!sig.valid)
        return;
    if (m_detectBusy->exchange(true))
        return;
    QMetaObject::invokeMethod(m_worker, "lockMatchingTarget", Qt::QueuedConnection,
                              Q_ARG(TargetSignature, sig),
                              Q_ARG(int, int(algo)),
                              Q_ARG(bool, clearExistingTargets));
}

void Channel::removePoint(int id)
{
    QMetaObject::invokeMethod(m_worker, "removePoint", Qt::QueuedConnection, Q_ARG(int, id));
}

void Channel::removeLostPoints()
{
    QMetaObject::invokeMethod(m_worker, "removeLostPoints", Qt::QueuedConnection);
}

void Channel::toggleReference(int id)
{
    QMetaObject::invokeMethod(m_worker, "toggleReference", Qt::QueuedConnection, Q_ARG(int, id));
}

void Channel::clearPoints()
{
    QMetaObject::invokeMethod(m_worker, "clearPoints", Qt::QueuedConnection);
}

void Channel::zeroBaselines()
{
    QMetaObject::invokeMethod(m_worker, "zeroBaselines", Qt::QueuedConnection);
}
