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

ChannelWorker::ChannelWorker(std::shared_ptr<std::atomic<int>> pending)
    : m_pending(std::move(pending))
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
    m_tracker.addPoint(posPx, static_cast<TrackingAlgorithm>(algorithm), isReference, m_lastBgr);
    if (!m_lastBgr.empty())
        emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::addTargetsInRoi(const QRect &roi, int algorithm)
{
    if (m_lastBgr.empty()) return;
    m_tracker.addTargetsInRoi(m_lastBgr, roi, static_cast<TrackingAlgorithm>(algorithm), 8);
    emitSnapshot(m_lastSeq, m_lastFrameAtMs, 0.0);
}

void ChannelWorker::removePoint(int id)
{
    m_tracker.removePoint(id);
    if (!m_lastBgr.empty())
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
    : QObject(parent), m_pending(std::make_shared<std::atomic<int>>(0))
{
    qRegisterMetaType<ChannelResult>("ChannelResult");
    qRegisterMetaType<MjpegStream::State>("MjpegStream::State");
    qRegisterMetaType<TrackerConfig>("TrackerConfig");
    qRegisterMetaType<ScaleCalibration>("ScaleCalibration");
    qRegisterMetaType<PointMeasurement>("PointMeasurement");

    m_worker = new ChannelWorker(m_pending);
    m_worker->moveToThread(&m_thread);
    connect(&m_thread, &QThread::started, m_worker, &ChannelWorker::init);
    connect(&m_thread, &QThread::finished, m_worker, &QObject::deleteLater);

    connect(m_worker, &ChannelWorker::resultReady, this, &Channel::resultReady);
    connect(m_worker, &ChannelWorker::stateChanged, this, &Channel::stateChanged);
    connect(m_worker, &ChannelWorker::activeStreamChanged, this, &Channel::activeStreamChanged);
    connect(m_worker, &ChannelWorker::videoProfileApplied, this, &Channel::videoProfileApplied);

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

void Channel::addTargetsInRoi(const QRect &roi, TrackingAlgorithm algo)
{
    QMetaObject::invokeMethod(m_worker, "addTargetsInRoi", Qt::QueuedConnection,
                              Q_ARG(QRect, roi), Q_ARG(int, int(algo)));
}

void Channel::removePoint(int id)
{
    QMetaObject::invokeMethod(m_worker, "removePoint", Qt::QueuedConnection, Q_ARG(int, id));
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
