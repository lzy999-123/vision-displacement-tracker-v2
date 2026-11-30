#pragma once

#include <QImage>
#include <QObject>
#include <QPointF>
#include <QRect>
#include <QThread>
#include <QUrl>
#include <QVector>

#include <atomic>
#include <memory>

#include "mjpegstream.h"
#include "multipointtracker.h"
#include "udpstream.h"

struct ChannelResult {
    QImage image;               // RGB888 显示画面
    QVector<PointMeasurement> points;
    ScaleCalibration calibration;
    bool refActive = false;
    bool hasAlarm = false;
    double maxDispOutput = 0.0; // 当前最大测点位移（mm 或 px）
    bool unitIsMm = false;
    quint64 seq = 0;
    quint64 revision = 0;
    qint64 observedAtMs = -1;
    double fps = 0.0;
    double processMs = 0.0;
};
Q_DECLARE_METATYPE(ChannelResult)

class ChannelWorker : public QObject
{
    Q_OBJECT
public:
    explicit ChannelWorker(std::shared_ptr<std::atomic<int>> pending);

public slots:
    void init();
    void setRevision(quint64 revision) { m_revision = revision; }
    void open(const QUrl &url);
    void close();
    void setRotate180(bool rotate);
    void setImageEnhance(bool enable);
    void setTrackerConfig(const TrackerConfig &cfg);
    void setCalibration(const ScaleCalibration &cal);
    void resetCalibration();

    void addPoint(const QPointF &posPx, int algorithm, bool isReference);
    void addTargetsInRoi(const QRect &roi, int algorithm);
    void removePoint(int id);
    void toggleReference(int id);
    void clearPoints();
    void zeroBaselines();

signals:
    void resultReady(const ChannelResult &result);
    void stateChanged(MjpegStream::State state, const QString &detail);
    void activeStreamChanged(const QUrl &url);
    void videoProfileApplied(int profile);

private:
    void onFrame(const cv::Mat &bgr, quint64 seq, qint64 receivedMs);
    void emitSnapshot(quint64 seq, qint64 timestampMs, double processMs);

    MjpegStream *m_mjpegStream = nullptr;
    UdpStream *m_udpStream = nullptr;
    MultiPointTracker m_tracker;

    cv::Mat m_lastBgr;
    bool m_rotate180 = false;
    bool m_imageEnhance = false;
    quint64 m_revision = 0;
    qint64 m_lastFrameAtMs = -1;
    qint64 m_fpsWindowStart = -1;
    int m_fpsFrames = 0;
    double m_fps = 0.0;
    quint64 m_lastSeq = 0;

    std::shared_ptr<std::atomic<int>> m_pending;
};

class Channel : public QObject
{
    Q_OBJECT
public:
    explicit Channel(QObject *parent = nullptr);
    ~Channel() override;

    void open(const QUrl &url);
    void close();
    void setRotate180(bool rotate);
    void setImageEnhance(bool enable);
    void setTrackerConfig(const TrackerConfig &cfg);
    void setCalibration(const ScaleCalibration &cal);
    void resetCalibration();

    void addPoint(const QPointF &posPx, TrackingAlgorithm algo, bool isReference = false);
    void addTargetsInRoi(const QRect &roi, TrackingAlgorithm algo);
    void removePoint(int id);
    void toggleReference(int id);
    void clearPoints();
    void zeroBaselines();

    void releasePending() { m_pending->fetch_sub(1); }

signals:
    void resultReady(const ChannelResult &result);
    void stateChanged(MjpegStream::State state, const QString &detail);
    void activeStreamChanged(const QUrl &url);
    void videoProfileApplied(int profile);

private:
    QThread m_thread;
    ChannelWorker *m_worker = nullptr;
    std::shared_ptr<std::atomic<int>> m_pending;
    quint64 m_revision = 0;
};
