#pragma once

#include <QMainWindow>
#include <QVector>

#include <array>

#include "cameramode.h"
#include "channel.h"
#include "devicediscovery.h"
#include "dualcameramode.h"
#include "fusion3d.h"
#include "motiontracker.h"
#include "serialalert.h"
#include "singlecameramode.h"

class QAction;
class QButtonGroup;
class QCheckBox;
class QComboBox;
class QDialog;
class QDoubleSpinBox;
class QGroupBox;
class QHBoxLayout;
class QLabel;
class QPlainTextEdit;
class QPushButton;
class QSpinBox;
class QTableWidget;
class DisplacementPlotWidget;
class TrajectoryCanvasWidget;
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
    void setCameraWorkMode(CameraWorkMode mode, bool userInitiated = false);

private:
    struct ChannelUi {
        QGroupBox *panelBox = nullptr;
        Channel *channel = nullptr;
        VideoWidget *video = nullptr;
        QPushButton *connectButton = nullptr;
        QPushButton *calib2PtButton = nullptr;
        QPushButton *calib4PtButton = nullptr;
        QPushButton *resetCalibButton = nullptr;

        QUrl lastUrl;
        QString deviceAddress;
        bool streamAvailable = false;
        ChannelResult lastResult;
    };

    struct CsvRow {
        qint64 elapsedMs = 0;
        QString modeTag;
        QString channelTag;
        QString label;
        bool isRef = false;
        bool valid = false;
        double dx = 0.0;
        double dy = 0.0;
        double dz = 0.0;
        double disp = 0.0;
        double pathLength = 0.0;
        double speed = 0.0;
        double directionDeg = 0.0;
        bool hasDirection = false;
        bool unitIsMm = false;
    };

    QWidget *buildChannelPanel(int index);
    QWidget *buildDashboard();
    void openCameraSettingsDialog();
    void updateCameraSummary();
    void updateChannelHeader(int index);
    QUrl applyProfileAndQuality(QUrl url, int index) const;
    void toggleChannel(int index);
    void onDeviceFound(const DeviceDiscovery::Device &device);
    void updateDiscoveryStatus();
    void onStateChanged(int index, MjpegStream::State state, const QString &detail);
    void onChannelResult(int index, const ChannelResult &res);

    // 模式切换与独立单/双摄逻辑调度
    void applyCameraModeLayout();
    void refreshChannelSelectorLabels();
    void rebuildMotionChannelOptions();
    void autoPickOnlineChannelsIfNeeded(bool forceFallback);
    bool isChannelActiveInCurrentMode(int index) const;
    void syncDualCameraConfigFromUi(bool saveSettings = true);
    void saveModeSettings() const;
    void recomputeDualCameraNow();
    void updateTrajectoryCanvasContext();
    void updateTrajectorySummaryLabel();
    void onChannelTargetLocked(int sourceChannelIndex, const TargetSignature &sig);

    void applyTrackerConfig();
    void clearLostPoints(int channelIndex = -1);
    void selectPoint(int channelIndex, int pointId, bool syncTable = false);
    DirectionPlaneMode currentDirectionPlaneMode() const;
    void updateTelemetryTable(bool force = false);
    void updateMotionPanel();
    void update3DFusionBanner();
    void updateSerialPorts();
    void exportCsvData();
    void appendLog(const QString &msg);

    QString m_settingsPath;
    int m_videoProfile = 0;
    int m_jpegQualityMode = 30;
    TrackerConfig m_trackerConfig;
    qint64 m_sessionStartMs = 0;

    // 分离的单/双摄像头业务引擎（可分别在 singlecameramode.* 与 dualcameramode.* 独立修改）
    CameraWorkMode m_workMode = CameraWorkMode::SingleCamera;
    SingleCameraMode m_singleMode;
    DualCameraMode m_dualMode;
    bool m_userPinnedSingleChannel = false;
    bool m_userPinnedDualChannels = false;

    std::array<ChannelUi, kChannelCount> m_channels;
    QHBoxLayout *m_videoGrid = nullptr;
    DeviceDiscovery m_discovery;
    SerialAlertController m_serialAlert;

    // 模式切换工具栏控件
    QComboBox *m_comboWorkMode = nullptr;
    QAction *m_singleBarAction = nullptr;
    QAction *m_dualBarAction = nullptr;
    QComboBox *m_comboSingleChannel = nullptr;
    QComboBox *m_comboDualPrimary = nullptr;
    QComboBox *m_comboDualSecondary = nullptr;
    QCheckBox *m_chkDualInvertZ = nullptr;

    // 参数页中独立的单/双摄配置分组
    QGroupBox *m_singleParamGroup = nullptr;
    QGroupBox *m_dualParamGroup = nullptr;
    QLabel *m_singleParamHint = nullptr;
    QComboBox *m_comboDualStrategy = nullptr;
    QSpinBox *m_spinDualSyncSkew = nullptr;
    QCheckBox *m_chkDualInvertZParam = nullptr;
    QCheckBox *m_chkDualSyncLock = nullptr;
    bool m_dualSyncLockEnabled = true;

    QDialog *m_cameraSettingsDialog = nullptr;
    QButtonGroup *m_profileButtons = nullptr;
    QLabel *m_profileHintLabel = nullptr;
    QPushButton *m_discoveryButton = nullptr;
    QLabel *m_discoveryStatus = nullptr;
    QComboBox *m_comboQuality = nullptr;
    QLabel *m_cameraSummaryLabel = nullptr;
    QComboBox *m_comboAlgorithm = nullptr;
    QCheckBox *m_chkShowTrail = nullptr;
    QPushButton *m_btnClearLost = nullptr;

    QLabel *m_bannerAlarm = nullptr;
    QLabel *m_label3DFusion = nullptr;
    QTableWidget *m_pointTable = nullptr;
    DisplacementPlotWidget *m_plot = nullptr;
    QComboBox *m_comboPlotMetric = nullptr;
    QComboBox *m_comboPlotWindow = nullptr;
    QCheckBox *m_chkShowLostPlot = nullptr;

    TrajectoryCanvasWidget *m_trajectoryCanvas = nullptr;
    QCheckBox *m_chkTrajAutoFit = nullptr;
    QCheckBox *m_chkTrajGrid = nullptr;
    QCheckBox *m_chkTrajNetVec = nullptr;
    QCheckBox *m_chkTrajSmooth = nullptr;
    QLabel *m_trajSummaryLabel = nullptr;

    QComboBox *m_comboMotionChannel = nullptr;
    QComboBox *m_comboDirectionPlane = nullptr;
    QLabel *m_motionSummaryLabel = nullptr;
    QLabel *m_motionTrailLabel = nullptr;
    QTableWidget *m_motionTable = nullptr;

    qint64 m_lastTableUpdateMs = 0;
    qint64 m_lastPlotUpdateMs = 0;
    int m_lastBannerState = -1;

    int m_selectedChannelIndex = -1; // -2 表示选中双摄 3D 融合行，0..2 表示具体通道
    int m_selectedPointId = -1;
    bool m_wasAlreadySelectedOnPress = false;

    QCheckBox *m_chkAlarmEnabled = nullptr;
    QDoubleSpinBox *m_spinAlarmThresh = nullptr;
    QDoubleSpinBox *m_spinDeadzone = nullptr;
    QDoubleSpinBox *m_spinEmaAlpha = nullptr;
    QSpinBox *m_spinKeyPoints = nullptr;

    QComboBox *m_comboSerialPort = nullptr;
    QPushButton *m_btnSerialToggle = nullptr;
    QPlainTextEdit *m_logView = nullptr;

    QVector<CsvRow> m_csvHistory;
};
