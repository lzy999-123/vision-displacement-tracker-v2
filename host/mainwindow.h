#pragma once

#include <QMainWindow>
#include <QVector>

#include <array>

#include "channel.h"
#include "devicediscovery.h"
#include "fusion3d.h"
#include "serialalert.h"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QGroupBox;
class QLabel;
class QPlainTextEdit;
class QPushButton;
class QTableWidget;
class DisplacementPlotWidget;
class VideoWidget;

class MainWindow : public QMainWindow
{
    Q_OBJECT
public:
    static constexpr int kChannelCount = 3;

    explicit MainWindow(QWidget *parent = nullptr, const QString &settingsPath = {});
    ~MainWindow() override;

    void openChannel(int index, const QUrl &url);
    void setChannelUnavailable(int index, const QString &reason);
    void setVideoProfile(int profile);
    void setJpegQualityMode(int qualityMode);

private:
    struct ChannelUi {
        QGroupBox *panelBox = nullptr;
        Channel *channel = nullptr;
        VideoWidget *video = nullptr;
        QPushButton *connectButton = nullptr;
        QPushButton *calib2PtButton = nullptr;
        QPushButton *calib4PtButton = nullptr;
        QPushButton *resetCalibButton = nullptr;
        QCheckBox *chkRotate180 = nullptr;
        QCheckBox *chkEnhance = nullptr;
        QLabel *statusLabel = nullptr;

        QUrl lastUrl;
        QString deviceAddress;
        bool streamAvailable = false;
        ChannelResult lastResult;
    };

    struct CsvRow {
        qint64 elapsedMs = 0;
        int channelIndex = 0;
        QString label;
        bool isRef = false;
        bool valid = false;
        double dx = 0.0;
        double dy = 0.0;
        double disp = 0.0;
        double speed = 0.0;
        bool unitIsMm = false;
    };

    QWidget *buildChannelPanel(int index);
    QWidget *buildDashboard();
    QUrl applyProfileAndQuality(QUrl url, int index) const;
    void toggleChannel(int index);
    void onDeviceFound(const DeviceDiscovery::Device &device);
    void updateDiscoveryStatus();
    void onStateChanged(int index, MjpegStream::State state, const QString &detail);
    void onChannelResult(int index, const ChannelResult &res);

    void applyTrackerConfig();
    void updateTelemetryTable();
    void update3DFusionBanner();
    void updateSerialPorts();
    void exportCsvData();
    void appendLog(const QString &msg);

    QString m_settingsPath;
    int m_videoProfile = 0;
    int m_jpegQualityMode = 30;
    TrackerConfig m_trackerConfig;
    qint64 m_sessionStartMs = 0;

    std::array<ChannelUi, kChannelCount> m_channels;
    DeviceDiscovery m_discovery;
    SerialAlertController m_serialAlert;

    QPushButton *m_discoveryButton = nullptr;
    QLabel *m_discoveryStatus = nullptr;
    QComboBox *m_comboQuality = nullptr;
    QComboBox *m_comboAlgorithm = nullptr;
    QCheckBox *m_chkRefComp = nullptr;
    QCheckBox *m_chkShowTrail = nullptr;
    QCheckBox *m_chkShowVec = nullptr;

    QLabel *m_bannerAlarm = nullptr;
    QLabel *m_label3DFusion = nullptr;
    QTableWidget *m_pointTable = nullptr;
    DisplacementPlotWidget *m_plot = nullptr;
    QComboBox *m_comboPlotMetric = nullptr;
    QComboBox *m_comboPlotWindow = nullptr;

    QDoubleSpinBox *m_spinAlarmThresh = nullptr;
    QDoubleSpinBox *m_spinDeadzone = nullptr;
    QDoubleSpinBox *m_spinEmaAlpha = nullptr;

    QComboBox *m_comboSerialPort = nullptr;
    QPushButton *m_btnSerialToggle = nullptr;
    QPlainTextEdit *m_logView = nullptr;

    QVector<CsvRow> m_csvHistory;
};
