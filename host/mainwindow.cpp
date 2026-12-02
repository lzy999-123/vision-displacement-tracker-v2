#include "mainwindow.h"

#include <QAction>
#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QFile>
#include <QFileDialog>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QInputDialog>
#include <QLabel>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSettings>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QSplitter>
#include <QStatusBar>
#include <QTabWidget>
#include <QTableWidget>
#include <QTextStream>
#include <QToolBar>
#include <QUrlQuery>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

#include "cameraconfigpath.h"
#include "displacementplot.h"
#include "trajectorycanvas.h"
#include "videoprofile.h"
#include "videowidget.h"

namespace {
constexpr int kFusedSelectionChannel = -2;
constexpr int kMotionFilterFused = -2;

qint64 monotonicMs()
{
    static QElapsedTimer timer = [] {
        QElapsedTimer t;
        t.start();
        return t;
    }();
    return timer.elapsed();
}
} // namespace

MainWindow::MainWindow(QWidget *parent, const QString &settingsPath)
    : QMainWindow(parent),
      m_settingsPath(settingsPath.isEmpty() ? cameraSettingsPath() : settingsPath),
      m_sessionStartMs(monotonicMs())
{
    QSettings settings(m_settingsPath, QSettings::IniFormat);
    const QString savedProfile = settings.value(QStringLiteral("video/profile"), QStringLiteral("vga12")).toString();
    m_videoProfile = savedProfile == QStringLiteral("svga") ? VideoProfile::Svga
                   : savedProfile == QStringLiteral("qvga25") ? VideoProfile::Qvga25
                                                              : VideoProfile::Vga12;
    const int savedQuality = settings.value(QStringLiteral("video/jpegQuality"), 30).toInt();
    m_jpegQualityMode = (savedQuality == -1 || (savedQuality >= 10 && savedQuality <= 40)) ? savedQuality : 30;

    // 读取上次保存的单/双摄像头工作模式配置
    m_workMode = cameraWorkModeFromKey(settings.value(QStringLiteral("mode/workMode"), QStringLiteral("single")).toString());
    {
        SingleCameraConfig scfg;
        scfg.activeChannel = std::clamp(settings.value(QStringLiteral("mode/singleChannel"), 0).toInt(), 0, kChannelCount - 1);
        m_singleMode.setConfig(scfg);

        DualCameraConfig dcfg;
        dcfg.primaryChannel = std::clamp(settings.value(QStringLiteral("mode/dualPrimary"), 0).toInt(), 0, kChannelCount - 1);
        dcfg.secondaryChannel = std::clamp(settings.value(QStringLiteral("mode/dualSecondary"), 1).toInt(), 0, kChannelCount - 1);
        if (dcfg.primaryChannel == dcfg.secondaryChannel)
            dcfg.secondaryChannel = (dcfg.primaryChannel + 1) % kChannelCount;
        dcfg.invertDepthAxis = settings.value(QStringLiteral("mode/dualInvertZ"), false).toBool();
        dcfg.maxSyncSkewMs = std::clamp<qint64>(settings.value(QStringLiteral("mode/dualSyncSkewMs"), 300).toInt(), 50, 3000);
        const int strat = settings.value(QStringLiteral("mode/dualStrategy"), int(DualFusionStrategy::RigidMedian)).toInt();
        dcfg.strategy = (strat == int(DualFusionStrategy::IndexedPair))
            ? DualFusionStrategy::IndexedPair
            : DualFusionStrategy::RigidMedian;
        m_dualMode.setConfig(dcfg);
        m_dualSyncLockEnabled = settings.value(QStringLiteral("mode/dualSyncLock"), true).toBool();
    }

    setWindowTitle(tr("基于视觉的多监测点位移跟踪系统（ESP32-CAM 无线图传 · Qt 上位机）"));
    resize(1440, 900);

    // 顶部工具栏：最左侧提供单/双摄像头逻辑一键切换，右侧收纳跟踪、归零、导出与相机设置
    auto *toolbar = addToolBar(tr("主控栏"));
    toolbar->setMovable(false);

    toolbar->addWidget(new QLabel(tr(" 工作模式:"), this));
    m_comboWorkMode = new QComboBox(this);
    m_comboWorkMode->addItem(tr("单摄像头"), int(CameraWorkMode::SingleCamera));
    m_comboWorkMode->addItem(tr("双摄像头(融合)"), int(CameraWorkMode::DualCamera));
    m_comboWorkMode->setCurrentIndex(m_workMode == CameraWorkMode::DualCamera ? 1 : 0);
    m_comboWorkMode->setToolTip(tr("切换单摄像头(2D)与双摄像头(3D正交融合)两套独立逻辑"));
    connect(m_comboWorkMode, &QComboBox::currentIndexChanged, this, [this](int idx) {
        const auto mode = static_cast<CameraWorkMode>(m_comboWorkMode->itemData(idx).toInt());
        setCameraWorkMode(mode, true);
    });
    toolbar->addWidget(m_comboWorkMode);

    // 单摄像头模式专属工具条（选择当前单摄画面）
    auto *singleBar = new QWidget(this);
    auto *singleBarLayout = new QHBoxLayout(singleBar);
    singleBarLayout->setContentsMargins(4, 0, 2, 0);
    singleBarLayout->setSpacing(4);
    singleBarLayout->addWidget(new QLabel(tr("画面:"), singleBar));
    m_comboSingleChannel = new QComboBox(singleBar);
    m_comboSingleChannel->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    m_comboSingleChannel->setMinimumContentsLength(9);
    for (int i = 0; i < kChannelCount; ++i)
        m_comboSingleChannel->addItem(tr("CAM%1").arg(i + 1), i);
    m_comboSingleChannel->setCurrentIndex(m_singleMode.activeChannel());
    connect(m_comboSingleChannel, &QComboBox::currentIndexChanged, this, [this](int idx) {
        const int chIdx = m_comboSingleChannel->itemData(idx).toInt();
        m_userPinnedSingleChannel = true;
        m_singleMode.setActiveChannel(chIdx);
        saveModeSettings();
        m_plot->clearAll();
        selectPoint(-1, -1, true);
        applyCameraModeLayout();
        appendLog(tr("单摄像头模式已切换画面至 CAM%1").arg(chIdx + 1));
    });
    singleBarLayout->addWidget(m_comboSingleChannel);
    m_singleBarAction = toolbar->addWidget(singleBar);

    // 双摄像头模式专属工具条（指定正视/侧视配对与 ±Z 反向）
    auto *dualBar = new QWidget(this);
    auto *dualBarLayout = new QHBoxLayout(dualBar);
    dualBarLayout->setContentsMargins(4, 0, 2, 0);
    dualBarLayout->setSpacing(4);
    dualBarLayout->addWidget(new QLabel(tr("正视:"), dualBar));
    m_comboDualPrimary = new QComboBox(dualBar);
    m_comboDualPrimary->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    m_comboDualPrimary->setMinimumContentsLength(9);
    for (int i = 0; i < kChannelCount; ++i)
        m_comboDualPrimary->addItem(tr("CAM%1").arg(i + 1), i);
    dualBarLayout->addWidget(m_comboDualPrimary);

    dualBarLayout->addWidget(new QLabel(tr("侧视:"), dualBar));
    m_comboDualSecondary = new QComboBox(dualBar);
    m_comboDualSecondary->setSizeAdjustPolicy(QComboBox::AdjustToContents);
    m_comboDualSecondary->setMinimumContentsLength(9);
    for (int i = 0; i < kChannelCount; ++i)
        m_comboDualSecondary->addItem(tr("CAM%1").arg(i + 1), i);
    dualBarLayout->addWidget(m_comboDualSecondary);

    m_chkDualInvertZ = new QCheckBox(tr("±Z反向"), dualBar);
    m_chkDualInvertZ->setToolTip(tr("侧视相机摆在主视左/右侧时反转 ΔZ 前后方向符号"));
    dualBarLayout->addWidget(m_chkDualInvertZ);

    {
        QSignalBlocker b1(m_comboDualPrimary);
        QSignalBlocker b2(m_comboDualSecondary);
        QSignalBlocker b3(m_chkDualInvertZ);
        m_comboDualPrimary->setCurrentIndex(m_dualMode.config().primaryChannel);
        m_comboDualSecondary->setCurrentIndex(m_dualMode.config().secondaryChannel);
        m_chkDualInvertZ->setChecked(m_dualMode.config().invertDepthAxis);
    }

    connect(m_comboDualPrimary, &QComboBox::currentIndexChanged, this, [this](int idx) {
        const int newPrimary = m_comboDualPrimary->itemData(idx).toInt();
        const int prevPrimary = m_dualMode.config().primaryChannel;
        if (newPrimary == m_comboDualSecondary->currentData().toInt()) {
            QSignalBlocker b(m_comboDualSecondary);
            m_comboDualSecondary->setCurrentIndex(prevPrimary);
        }
        m_userPinnedDualChannels = true;
        syncDualCameraConfigFromUi(true);
        m_plot->clearAll();
        selectPoint(-1, -1, true);
        applyCameraModeLayout();
        appendLog(tr("双摄像头配对已更新：正视 CAM%1 + 侧视 CAM%2")
                      .arg(m_dualMode.config().primaryChannel + 1)
                      .arg(m_dualMode.config().secondaryChannel + 1));
    });
    connect(m_comboDualSecondary, &QComboBox::currentIndexChanged, this, [this](int idx) {
        const int newSecondary = m_comboDualSecondary->itemData(idx).toInt();
        const int prevSecondary = m_dualMode.config().secondaryChannel;
        if (newSecondary == m_comboDualPrimary->currentData().toInt()) {
            QSignalBlocker b(m_comboDualPrimary);
            m_comboDualPrimary->setCurrentIndex(prevSecondary);
        }
        m_userPinnedDualChannels = true;
        syncDualCameraConfigFromUi(true);
        m_plot->clearAll();
        selectPoint(-1, -1, true);
        applyCameraModeLayout();
        appendLog(tr("双摄像头配对已更新：正视 CAM%1 + 侧视 CAM%2")
                      .arg(m_dualMode.config().primaryChannel + 1)
                      .arg(m_dualMode.config().secondaryChannel + 1));
    });
    connect(m_chkDualInvertZ, &QCheckBox::toggled, this, [this](bool on) {
        if (m_chkDualInvertZParam && m_chkDualInvertZParam->isChecked() != on) {
            QSignalBlocker b(m_chkDualInvertZParam);
            m_chkDualInvertZParam->setChecked(on);
        }
        syncDualCameraConfigFromUi(true);
        recomputeDualCameraNow();
    });
    m_dualBarAction = toolbar->addWidget(dualBar);

    toolbar->addSeparator();
    toolbar->addWidget(new QLabel(tr("跟踪:"), this));
    m_comboAlgorithm = new QComboBox(this);
    m_comboAlgorithm->addItem(tr("LK光流+模板 (通用纹理)"), int(TrackingAlgorithm::OpticalFlowHybrid));
    m_comboAlgorithm->addItem(tr("深色圆点质心 (高精度靶标)"), int(TrackingAlgorithm::DarkCircleCentroid));
    m_comboAlgorithm->addItem(tr("亮斑/LED 质心"), int(TrackingAlgorithm::BrightLedCentroid));
    connect(m_comboAlgorithm, &QComboBox::currentIndexChanged, this, [this] { applyTrackerConfig(); });
    toolbar->addWidget(m_comboAlgorithm);

    toolbar->addSeparator();
    m_chkShowTrail = new QCheckBox(tr("轨迹"), this);
    m_chkShowTrail->setChecked(true);
    m_chkShowTrail->setToolTip(tr("显示近 25 帧渐变短尾迹（丢失点自动隐藏轨迹）"));
    connect(m_chkShowTrail, &QCheckBox::toggled, this, [this](bool on) {
        for (auto &ch : m_channels) ch.video->setShowTrajectory(on);
    });
    toolbar->addWidget(m_chkShowTrail);

    toolbar->addSeparator();
    auto *btnZeroAll = new QPushButton(tr("全部归零"), this);
    connect(btnZeroAll, &QPushButton::clicked, this, [this] {
        for (int i = 0; i < kChannelCount; ++i) {
            if (isChannelActiveInCurrentMode(i)) {
                m_channels[i].channel->zeroBaselines();
                m_singleMode.resetMotion(i);
            }
        }
        if (m_workMode == CameraWorkMode::DualCamera)
            m_dualMode.resetMotion();
        m_plot->clearAll();
        if (m_trajectoryCanvas)
            m_trajectoryCanvas->clearTrajectory();
        selectPoint(-1, -1, true);
        updateMotionPanel();
        updateTrajectorySummaryLabel();
        update3DFusionBanner();
        appendLog(m_workMode == CameraWorkMode::DualCamera
                      ? tr("已对双摄像头模式当前配对通道执行基准归零 (0.00)")
                      : tr("已对单摄像头模式当前通道 (CAM%1) 执行基准归零 (0.00)")
                            .arg(m_singleMode.activeChannel() + 1));
    });
    toolbar->addWidget(btnZeroAll);

    m_btnClearLost = new QPushButton(tr("清理丢失点"), this);
    m_btnClearLost->setEnabled(false);
    m_btnClearLost->setToolTip(tr("一键移除当前模式活动通道中处于“丢失”状态的监测点及其曲线"));
    connect(m_btnClearLost, &QPushButton::clicked, this, [this] { clearLostPoints(-1); });
    toolbar->addWidget(m_btnClearLost);

    auto *btnClearAll = new QPushButton(tr("清空全部测点"), this);
    connect(btnClearAll, &QPushButton::clicked, this, [this] {
        for (int i = 0; i < kChannelCount; ++i) {
            if (isChannelActiveInCurrentMode(i)) {
                m_channels[i].channel->clearPoints();
                m_singleMode.resetMotion(i);
            }
        }
        if (m_workMode == CameraWorkMode::DualCamera)
            m_dualMode.resetMotion();
        m_plot->clearAll();
        if (m_trajectoryCanvas)
            m_trajectoryCanvas->clearTrajectory();
        m_csvHistory.clear();
        selectPoint(-1, -1, true);
        updateTelemetryTable(true);
        updateMotionPanel();
        updateTrajectorySummaryLabel();
        update3DFusionBanner();
        appendLog(tr("已清空当前模式全部监测点"));
    });
    toolbar->addWidget(btnClearAll);

    auto *btnExport = new QPushButton(tr("导出CSV"), this);
    connect(btnExport, &QPushButton::clicked, this, &MainWindow::exportCsvData);
    toolbar->addWidget(btnExport);

    auto *spacer = new QWidget(this);
    spacer->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    toolbar->addWidget(spacer);

    m_cameraSummaryLabel = new QLabel(this);
    m_cameraSummaryLabel->setStyleSheet(QStringLiteral("color:#475569; padding:0 8px;"));
    m_cameraSummaryLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    m_cameraSummaryLabel->setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Preferred);
    m_cameraSummaryLabel->setFixedWidth(250);
    toolbar->addWidget(m_cameraSummaryLabel);

    auto *btnCameraSettings = new QPushButton(tr("相机设置..."), this);
    btnCameraSettings->setToolTip(tr("配置分辨率档位、硬件 JPEG 质量与局域网设备扫描"));
    connect(btnCameraSettings, &QPushButton::clicked, this, &MainWindow::openCameraSettingsDialog);
    toolbar->addWidget(btnCameraSettings);

    // 主体布局：上方按工作模式自适应显示 1 路或 2 路大尺寸视频，下方紧凑监测看板（7:3 高度分配，可拖拽微调）
    auto *splitter = new QSplitter(Qt::Vertical, this);

    auto *videoArea = new QWidget(this);
    m_videoGrid = new QHBoxLayout(videoArea);
    m_videoGrid->setContentsMargins(4, 4, 4, 2);
    m_videoGrid->setSpacing(4);
    for (int i = 0; i < kChannelCount; ++i)
        m_videoGrid->addWidget(buildChannelPanel(i), 1);

    splitter->addWidget(videoArea);
    splitter->addWidget(buildDashboard());
    splitter->setStretchFactor(0, 7);
    splitter->setStretchFactor(1, 3);
    splitter->setSizes({590, 270});
    setCentralWidget(splitter);

    statusBar()->showMessage(tr("操作提示：左键单击画面添加测点；Shift+左键添加静态参考点(REF)；左键拖拽框选自动批量提取靶标；顶部可随时切换单/双摄像头逻辑。"));

    // 设备自动发现
    connect(&m_discovery, &DeviceDiscovery::deviceFound, this, &MainWindow::onDeviceFound);
    for (int i = 0; i < kChannelCount; ++i) {
        const QString group = (i == 0) ? QStringLiteral("camera") : QStringLiteral("camera%1").arg(i + 1);
        const QString lastIp = settings.value(group + QStringLiteral("/lastIp")).toString().trimmed();
        const QHostAddress addr(lastIp);
        if (!addr.isNull())
            m_discovery.setTarget(i + 1, addr);
    }
    m_discovery.start();
    updateDiscoveryStatus();

    connect(&m_serialAlert, &SerialAlertController::statusMessage, this, &MainWindow::appendLog);
    applyTrackerConfig();
    updateSerialPorts();
    applyCameraModeLayout();
}

MainWindow::~MainWindow() = default;

QWidget *MainWindow::buildChannelPanel(int index)
{
    auto &ch = m_channels[index];

    ch.panelBox = new QGroupBox(tr("通道 %1（ESP32-CAM #%1）").arg(index + 1), this);
    ch.panelBox->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    ch.panelBox->setMinimumWidth(240);
    auto *layout = new QVBoxLayout(ch.panelBox);
    layout->setContentsMargins(4, 5, 4, 4);
    layout->setSpacing(3);

    ch.channel = new Channel(this);
    ch.channel->setRotate180(true);
    ch.channel->setImageEnhance(true);

    ch.video = new VideoWidget(tr("CAM%1").arg(index + 1), ch.panelBox);
    ch.video->setRotate180(true);
    layout->addWidget(ch.video, 1);

    // 合并为单行紧凑控制栏，把更多垂直空间留给 4:3 视频画面放大显示
    auto *ctrlRow = new QHBoxLayout();
    ctrlRow->setSpacing(4);
    ch.connectButton = new QPushButton(tr("重连"), ch.panelBox);
    auto *btnAutoDetect = new QPushButton(tr("自动识物"), ch.panelBox);
    btnAutoDetect->setToolTip(tr("使用 YOLOv8-Seg 自动识别前景目标（如瓶子）并提取必要关键特征点"));
    auto *btnClearPts = new QPushButton(tr("清点"), ch.panelBox);
    ch.calib2PtButton = new QPushButton(tr("两点标定"), ch.panelBox);
    ch.calib2PtButton->setToolTip(tr("两点比例尺标定 (mm)"));
    ch.calib4PtButton = new QPushButton(tr("四点标定"), ch.panelBox);
    ch.calib4PtButton->setToolTip(tr("四点平面透视标定 (mm)"));
    ch.resetCalibButton = new QPushButton(tr("清除标定"), ch.panelBox);
    ctrlRow->addWidget(ch.connectButton);
    ctrlRow->addWidget(btnAutoDetect);
    ctrlRow->addWidget(btnClearPts);
    ctrlRow->addWidget(ch.calib2PtButton);
    ctrlRow->addWidget(ch.calib4PtButton);
    ctrlRow->addWidget(ch.resetCalibButton);
    layout->addLayout(ctrlRow);

    // 信号绑定
    connect(ch.connectButton, &QPushButton::clicked, this, [this, index] { toggleChannel(index); });
    connect(btnAutoDetect, &QPushButton::clicked, this, [this, index] {
        const auto algo = static_cast<TrackingAlgorithm>(m_comboAlgorithm->currentData().toInt());
        const bool replaceTargets = (m_workMode == CameraWorkMode::DualCamera && m_dualSyncLockEnabled);
        m_channels[index].channel->autoDetectTargets(algo, replaceTargets);
    });
    connect(btnClearPts, &QPushButton::clicked, this, [this, index] {
        m_channels[index].channel->clearPoints();
        m_singleMode.resetMotion(index);
        if (isChannelActiveInCurrentMode(index) && m_trajectoryCanvas)
            m_trajectoryCanvas->clearTrajectory();
        if (m_workMode == CameraWorkMode::DualCamera && isChannelActiveInCurrentMode(index)) {
            m_dualMode.resetMotion();
            m_plot->removeSeries(QStringLiteral("FUSED-3D"));
        }
        m_plot->removeSeriesPrefix(QStringLiteral("CH%1-").arg(index + 1));
        if (m_selectedChannelIndex == index)
            selectPoint(-1, -1, true);
        updateMotionPanel();
        updateTrajectorySummaryLabel();
        update3DFusionBanner();
    });

    // 标定按钮
    connect(ch.calib2PtButton, &QPushButton::clicked, this, [this, index] {
        m_channels[index].video->setInteractionMode(VideoWidget::InteractionMode::CalibrateTwoPoint);
        const QString msg = tr("通道 %1 进入两点比例尺标定：请依次点击画面上已知距离的两个端点（右键或点“清除标定”退出）").arg(index + 1);
        statusBar()->showMessage(msg, 5000);
        appendLog(msg);
    });
    connect(ch.calib4PtButton, &QPushButton::clicked, this, [this, index] {
        m_channels[index].video->setInteractionMode(VideoWidget::InteractionMode::CalibrateFourPoint);
        const QString msg = tr("通道 %1 进入四点平面单应性标定：请顺时针点击矩形 4 角（右键或点“清除标定”退出）").arg(index + 1);
        statusBar()->showMessage(msg, 5000);
        appendLog(msg);
    });
    connect(ch.resetCalibButton, &QPushButton::clicked, this, [this, index] {
        m_channels[index].video->setInteractionMode(VideoWidget::InteractionMode::TrackPoints);
        m_channels[index].channel->resetCalibration();
        m_channels[index].lastResult.calibration.reset();
        m_channels[index].lastResult.unitIsMm = false;
        if (!m_channels[index].lastResult.image.isNull())
            m_channels[index].video->setResult(m_channels[index].lastResult);
        updateChannelHeader(index);
        if (m_workMode == CameraWorkMode::DualCamera && isChannelActiveInCurrentMode(index)) {
            m_dualMode.resetMotion();
            recomputeDualCameraNow();
        }
        bool anyMm = false;
        for (int i = 0; i < kChannelCount; ++i)
            if (isChannelActiveInCurrentMode(i) && m_channels[i].lastResult.unitIsMm) anyMm = true;
        m_plot->setUnitLabel(anyMm ? QStringLiteral("mm") : QStringLiteral("px"));
        const QString msg = tr("通道 %1 已清除/退出物理标定，恢复像素 (px) 输出").arg(index + 1);
        statusBar()->showMessage(msg, 4000);
        appendLog(msg);
    });

    // 视频交互信号
    connect(ch.video, &VideoWidget::pointAddRequested, this, [this, index](const QPointF &pos, bool asRef) {
        const auto algo = static_cast<TrackingAlgorithm>(m_comboAlgorithm->currentData().toInt());
        m_channels[index].channel->addPoint(pos, algo, asRef);
        appendLog(tr("通道 %1 添加%2 @ (%3, %4)")
                      .arg(index + 1)
                      .arg(asRef ? tr("静态参考点 REF") : tr("监测点"))
                      .arg(pos.x(), 0, 'f', 1)
                      .arg(pos.y(), 0, 'f', 1));
    });
    connect(ch.video, &VideoWidget::roiAutoDetectRequested, this, [this, index](const QRect &roi) {
        const auto algo = static_cast<TrackingAlgorithm>(m_comboAlgorithm->currentData().toInt());
        const bool replaceTargets = (m_workMode == CameraWorkMode::DualCamera && m_dualSyncLockEnabled);
        m_channels[index].channel->addTargetsInRoi(roi, algo, replaceTargets);
    });
    connect(ch.video, &VideoWidget::autoDetectRequested, this, [this, index] {
        const auto algo = static_cast<TrackingAlgorithm>(m_comboAlgorithm->currentData().toInt());
        const bool replaceTargets = (m_workMode == CameraWorkMode::DualCamera && m_dualSyncLockEnabled);
        m_channels[index].channel->autoDetectTargets(algo, replaceTargets);
    });
    connect(ch.video, &VideoWidget::pointRemoveRequested, this, [this, index](int id) {
        m_channels[index].channel->removePoint(id);
        m_plot->removeSeries(QStringLiteral("CH%1-ID%2").arg(index + 1).arg(id));
        if (m_selectedChannelIndex == index && m_selectedPointId == id)
            selectPoint(-1, -1, true);
    });
    connect(ch.video, &VideoWidget::pointToggleRefRequested, this, [this, index](int id) {
        m_channels[index].channel->toggleReference(id);
    });
    connect(ch.video, &VideoWidget::clearLostPointsRequested, this, [this, index] {
        clearLostPoints(index);
    });
    connect(ch.video, &VideoWidget::clearAllPointsRequested, this, [this, index] {
        m_channels[index].channel->clearPoints();
        m_singleMode.resetMotion(index);
        if (isChannelActiveInCurrentMode(index) && m_trajectoryCanvas)
            m_trajectoryCanvas->clearTrajectory();
        if (m_workMode == CameraWorkMode::DualCamera && isChannelActiveInCurrentMode(index)) {
            m_dualMode.resetMotion();
            m_plot->removeSeries(QStringLiteral("FUSED-3D"));
        }
        m_plot->removeSeriesPrefix(QStringLiteral("CH%1-").arg(index + 1));
        if (m_selectedChannelIndex == index)
            selectPoint(-1, -1, true);
        updateMotionPanel();
        updateTrajectorySummaryLabel();
        update3DFusionBanner();
    });
    connect(ch.video, &VideoWidget::twoPointCalibPicked, this, [this, index](const QPointF &p1, const QPointF &p2) {
        bool ok = false;
        const double distMm = QInputDialog::getDouble(
            this, tr("输入两点实际距离"),
            tr("所选两点像素距离为 %1 px，请输入真实物理长度 (mm)：")
                .arg(std::hypot(p2.x() - p1.x(), p2.y() - p1.y()), 0, 'f', 1),
            100.0, 0.1, 100000.0, 2, &ok);
        if (!ok) return;
        ScaleCalibration cal;
        if (cal.setTwoPointScale(p1, p2, distMm)) {
            m_channels[index].channel->setCalibration(cal);
            const QString msg = tr("通道 %1 比例尺标定成功：1 px = %2 mm").arg(index + 1).arg(cal.mmPerPx, 0, 'f', 4);
            statusBar()->showMessage(msg, 4000);
            appendLog(msg);
        }
    });
    connect(ch.video, &VideoWidget::fourPointCalibPicked, this, [this, index](const QVector<QPointF> &quad) {
        bool okW = false, okH = false;
        const double wMm = QInputDialog::getDouble(this, tr("四点平面标定 (1/2)"), tr("请输入矩形实际宽度 (mm)："), 100.0, 1.0, 100000.0, 2, &okW);
        if (!okW) return;
        const double hMm = QInputDialog::getDouble(this, tr("四点平面标定 (2/2)"), tr("请输入矩形实际高度 (mm)："), 100.0, 1.0, 100000.0, 2, &okH);
        if (!okH) return;
        ScaleCalibration cal;
        if (cal.setPlanarHomography(quad, wMm, hMm)) {
            m_channels[index].channel->setCalibration(cal);
            const QString msg = tr("通道 %1 四点单应性平面标定成功 (%2 × %3 mm)").arg(index + 1).arg(wMm, 0, 'f', 1).arg(hMm, 0, 'f', 1);
            statusBar()->showMessage(msg, 4000);
            appendLog(msg);
        }
    });

    connect(ch.channel, &Channel::resultReady, this, [this, index](const ChannelResult &res) {
        onChannelResult(index, res);
    });
    connect(ch.channel, &Channel::stateChanged, this, [this, index](MjpegStream::State state, const QString &detail) {
        onStateChanged(index, state, detail);
    });
    connect(ch.channel, &Channel::infoMessage, this, [this, index](const QString &msg) {
        const QString full = tr("通道 %1：%2").arg(index + 1).arg(msg);
        statusBar()->showMessage(full, 4500);
        appendLog(full);
    });
    connect(ch.channel, &Channel::targetLockedSignature, this, [this, index](const TargetSignature &sig) {
        onChannelTargetLocked(index, sig);
    });

    return ch.panelBox;
}

QWidget *MainWindow::buildDashboard()
{
    auto *container = new QWidget(this);
    auto *root = new QHBoxLayout(container);
    root->setContentsMargins(6, 2, 6, 6);
    root->setSpacing(8);

    // 左侧：总览报警横幅 + 双摄融合横幅（双摄模式显示） + 测点实时数据表
    auto *leftCol = new QVBoxLayout();
    leftCol->setSpacing(6);

    auto *bannerRow = new QHBoxLayout();
    m_bannerAlarm = new QLabel(tr("状态：待布点（点击视频画面添加监测点）"), container);
    m_bannerAlarm->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#0f172a; color:#38bdf8; font-weight:bold;"));
    m_bannerAlarm->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    m_bannerAlarm->setMinimumWidth(0);
    m_label3DFusion = new QLabel(tr("双摄融合：需在正视与侧视通道均添加有效测点"), container);
    m_label3DFusion->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#1e293b; color:#cbd5e1;"));
    m_label3DFusion->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    m_label3DFusion->setMinimumWidth(0);
    bannerRow->addWidget(m_bannerAlarm, 2);
    bannerRow->addWidget(m_label3DFusion, 3);
    leftCol->addLayout(bannerRow);

    m_pointTable = new QTableWidget(0, 10, container);
    m_pointTable->setHorizontalHeaderLabels({
        tr("通道"), tr("测点"), tr("ΔX"), tr("ΔY"), tr("净位移"), tr("累计路程"), tr("运动方向"), tr("历史峰值"), tr("速率"), tr("状态")
    });
    m_pointTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    m_pointTable->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Fixed);
    m_pointTable->setColumnWidth(0, 56);
    m_pointTable->horizontalHeader()->setSectionResizeMode(1, QHeaderView::Fixed);
    m_pointTable->setColumnWidth(1, 52);
    m_pointTable->horizontalHeader()->setSectionResizeMode(9, QHeaderView::Fixed);
    m_pointTable->setColumnWidth(9, 68);
    m_pointTable->verticalHeader()->setVisible(false);
    m_pointTable->verticalHeader()->setDefaultSectionSize(22);
    m_pointTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_pointTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    m_pointTable->setSelectionMode(QAbstractItemView::SingleSelection);
    m_pointTable->setToolTip(tr("点击任意行可高亮对应位移波形与视频点位；再次点击该行可取消高亮"));
    connect(m_pointTable, &QTableWidget::itemPressed, this, [this](QTableWidgetItem *item) {
        m_wasAlreadySelectedOnPress = false;
        if (!item) return;
        const auto *keyItem = m_pointTable->item(item->row(), 0);
        if (!keyItem) return;
        const int chIdx = keyItem->data(Qt::UserRole).toInt();
        const int ptId = keyItem->data(Qt::UserRole + 1).toInt();
        m_wasAlreadySelectedOnPress = (chIdx == m_selectedChannelIndex && ptId == m_selectedPointId);
    });
    connect(m_pointTable, &QTableWidget::itemClicked, this, [this](QTableWidgetItem *) {
        if (m_wasAlreadySelectedOnPress) {
            m_wasAlreadySelectedOnPress = false;
            m_pointTable->clearSelection();
            selectPoint(-1, -1, false);
        }
    });
    connect(m_pointTable, &QTableWidget::itemSelectionChanged, this, [this] {
        const auto ranges = m_pointTable->selectedRanges();
        if (ranges.isEmpty()) {
            selectPoint(-1, -1, false);
            return;
        }
        const int row = ranges.first().topRow();
        const auto *keyItem = m_pointTable->item(row, 0);
        if (!keyItem) {
            selectPoint(-1, -1, false);
            return;
        }
        selectPoint(keyItem->data(Qt::UserRole).toInt(), keyItem->data(Qt::UserRole + 1).toInt(), false);
    });
    leftCol->addWidget(m_pointTable, 1);
    root->addLayout(leftCol, 5);

    // 右侧 Tabs：实时位移波形 / 运动路程与方向 / 参数设置与硬件联动 / 系统日志
    auto *tabs = new QTabWidget(container);

    // Tab 1: 实时波形
    auto *plotTab = new QWidget(tabs);
    auto *plotLayout = new QVBoxLayout(plotTab);
    plotLayout->setContentsMargins(4, 4, 4, 4);
    auto *plotCtrl = new QHBoxLayout();
    plotCtrl->addWidget(new QLabel(tr("曲线分量:"), plotTab));
    m_comboPlotMetric = new QComboBox(plotTab);
    m_comboPlotMetric->addItem(tr("总位移 |ΔP|"), int(DisplacementPlotWidget::Metric::Magnitude));
    m_comboPlotMetric->addItem(tr("水平位移 ΔX"), int(DisplacementPlotWidget::Metric::DeltaX));
    m_comboPlotMetric->addItem(tr("垂直位移 ΔY"), int(DisplacementPlotWidget::Metric::DeltaY));
    m_comboPlotMetric->addItem(tr("深度位移 ΔZ (双摄)"), int(DisplacementPlotWidget::Metric::DeltaZ));
    m_comboPlotMetric->addItem(tr("累计路程 S"), int(DisplacementPlotWidget::Metric::PathLength));
    plotCtrl->addWidget(m_comboPlotMetric);

    plotCtrl->addWidget(new QLabel(tr("时间窗:"), plotTab));
    m_comboPlotWindow = new QComboBox(plotTab);
    m_comboPlotWindow->addItem(tr("10 秒"), 10);
    m_comboPlotWindow->addItem(tr("20 秒"), 20);
    m_comboPlotWindow->addItem(tr("60 秒"), 60);
    m_comboPlotWindow->setCurrentIndex(1);
    plotCtrl->addWidget(m_comboPlotWindow);

    m_chkShowLostPlot = new QCheckBox(tr("显示丢失曲线"), plotTab);
    m_chkShowLostPlot->setChecked(false);
    m_chkShowLostPlot->setToolTip(tr("默认隐藏已丢失测点的历史曲线，勾选后以虚线显示"));
    plotCtrl->addWidget(m_chkShowLostPlot);

    plotCtrl->addStretch();
    plotLayout->addLayout(plotCtrl);

    m_plot = new DisplacementPlotWidget(plotTab);
    plotLayout->addWidget(m_plot, 1);
    connect(m_comboPlotMetric, &QComboBox::currentIndexChanged, this, [this](int idx) {
        m_plot->setMetric(static_cast<DisplacementPlotWidget::Metric>(m_comboPlotMetric->itemData(idx).toInt()));
    });
    connect(m_comboPlotWindow, &QComboBox::currentIndexChanged, this, [this](int idx) {
        m_plot->setWindowSeconds(m_comboPlotWindow->itemData(idx).toInt());
    });
    connect(m_chkShowLostPlot, &QCheckBox::toggled, this, [this](bool show) {
        m_plot->setHideLostSeries(!show);
    });
    connect(m_plot, &DisplacementPlotWidget::seriesClicked, this, [this](const QString &seriesKey) {
        if (seriesKey.isEmpty()) {
            selectPoint(-1, -1, true);
            return;
        }
        if (seriesKey == QStringLiteral("FUSED-3D")) {
            selectPoint(kFusedSelectionChannel, 0, true);
            return;
        }
        const int sep = seriesKey.indexOf(QStringLiteral("-ID"));
        if (seriesKey.startsWith(QStringLiteral("CH")) && sep > 2) {
            bool okC = false, okId = false;
            const int chNum = seriesKey.mid(2, sep - 2).toInt(&okC);
            const int ptId = seriesKey.mid(sep + 3).toInt(&okId);
            if (okC && okId) {
                selectPoint(chNum - 1, ptId, true);
                return;
            }
        }
        selectPoint(-1, -1, true);
    });
    tabs->addTab(plotTab, tr("实时位移波形"));

    // Tab 2: 2D 运动轨迹画布（与实时位移波形、运动路程与方向同级，单/双摄像头均可用）
    auto *trajTab = new QWidget(tabs);
    auto *trajLayout = new QVBoxLayout(trajTab);
    trajLayout->setContentsMargins(4, 4, 4, 4);
    trajLayout->setSpacing(4);

    auto *trajCtrl = new QHBoxLayout();
    m_chkTrajAutoFit = new QCheckBox(tr("自动适配"), trajTab);
    m_chkTrajAutoFit->setChecked(true);
    trajCtrl->addWidget(m_chkTrajAutoFit);

    m_chkTrajGrid = new QCheckBox(tr("网格"), trajTab);
    m_chkTrajGrid->setChecked(true);
    trajCtrl->addWidget(m_chkTrajGrid);

    m_chkTrajNetVec = new QCheckBox(tr("净位移线"), trajTab);
    m_chkTrajNetVec->setChecked(true);
    trajCtrl->addWidget(m_chkTrajNetVec);

    m_chkTrajSmooth = new QCheckBox(tr("平滑曲线"), trajTab);
    m_chkTrajSmooth->setChecked(true);
    m_chkTrajSmooth->setToolTip(tr("使用防过冲三次平滑曲线绘制连续弧线；取消勾选可查看原始采样折线"));
    trajCtrl->addWidget(m_chkTrajSmooth);

    auto *btnResetTrajView = new QPushButton(tr("重置视角"), trajTab);
    trajCtrl->addWidget(btnResetTrajView);

    auto *btnClearTraj = new QPushButton(tr("清空轨迹"), trajTab);
    trajCtrl->addWidget(btnClearTraj);

    trajCtrl->addSpacing(6);
    m_trajSummaryLabel = new QLabel(tr("X:0.0 Y:0.0 px | 点:0"), trajTab);
    m_trajSummaryLabel->setStyleSheet(QStringLiteral("color:#334155; font-weight:bold;"));
    m_trajSummaryLabel->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    m_trajSummaryLabel->setMinimumWidth(0);
    trajCtrl->addWidget(m_trajSummaryLabel, 1);
    trajLayout->addLayout(trajCtrl);

    m_trajectoryCanvas = new TrajectoryCanvasWidget(trajTab);
    trajLayout->addWidget(m_trajectoryCanvas, 1);

    connect(m_chkTrajAutoFit, &QCheckBox::toggled, this, [this](bool on) {
        if (m_trajectoryCanvas) m_trajectoryCanvas->setAutoFit(on);
    });
    connect(m_trajectoryCanvas, &TrajectoryCanvasWidget::autoFitChanged, this, [this](bool on) {
        if (m_chkTrajAutoFit && m_chkTrajAutoFit->isChecked() != on) {
            QSignalBlocker b(m_chkTrajAutoFit);
            m_chkTrajAutoFit->setChecked(on);
        }
    });
    connect(m_chkTrajGrid, &QCheckBox::toggled, this, [this](bool on) {
        if (m_trajectoryCanvas) m_trajectoryCanvas->setShowGrid(on);
    });
    connect(m_chkTrajNetVec, &QCheckBox::toggled, this, [this](bool on) {
        if (m_trajectoryCanvas) m_trajectoryCanvas->setShowNetVector(on);
    });
    connect(m_chkTrajSmooth, &QCheckBox::toggled, this, [this](bool on) {
        if (m_trajectoryCanvas) m_trajectoryCanvas->setSmoothCurve(on);
    });
    connect(btnResetTrajView, &QPushButton::clicked, this, [this] {
        if (m_trajectoryCanvas) m_trajectoryCanvas->resetView();
    });
    connect(btnClearTraj, &QPushButton::clicked, this, [this] {
        if (m_trajectoryCanvas) m_trajectoryCanvas->clearTrajectory();
        updateTrajectorySummaryLabel();
    });

    tabs->addTab(trajTab, tr("2D运动轨迹"));

    // Tab 3: 运动路程与方向（单摄模式走 SingleCameraMode；双摄模式默认走 DualCameraMode 融合轨迹）
    auto *motionTab = new QWidget(tabs);
    auto *motionLayout = new QVBoxLayout(motionTab);
    motionLayout->setContentsMargins(6, 6, 6, 6);
    motionLayout->setSpacing(6);

    auto *motionCtrl = new QHBoxLayout();
    motionCtrl->addWidget(new QLabel(tr("数据源:"), motionTab));
    m_comboMotionChannel = new QComboBox(motionTab);
    connect(m_comboMotionChannel, &QComboBox::currentIndexChanged, this, [this] { updateMotionPanel(); });
    motionCtrl->addWidget(m_comboMotionChannel);

    motionCtrl->addWidget(new QLabel(tr("视角:"), motionTab));
    m_comboDirectionPlane = new QComboBox(motionTab);
    m_comboDirectionPlane->addItem(tr("平面 (前后左右)"), int(DirectionPlaneMode::HorizontalPlane));
    m_comboDirectionPlane->addItem(tr("立面 (上下左右)"), int(DirectionPlaneMode::VerticalElevation));
    m_comboDirectionPlane->setToolTip(tr("桌面/地面场景选“平面 (前后左右)”：双摄模式下由正视 ΔX + 侧视 ΔZ 合成真实前后左右"));
    connect(m_comboDirectionPlane, &QComboBox::currentIndexChanged, this, [this] {
        const DirectionPlaneMode pm = currentDirectionPlaneMode();
        m_singleMode.setPlaneMode(pm);
        m_dualMode.setPlaneMode(pm);
        updateTrajectoryCanvasContext();
        updateMotionPanel();
        updateTelemetryTable(true);
    });
    motionCtrl->addWidget(m_comboDirectionPlane);

    auto *btnClearMotion = new QPushButton(tr("清空记录"), motionTab);
    connect(btnClearMotion, &QPushButton::clicked, this, [this] {
        const int filterVal = m_comboMotionChannel->currentData().toInt();
        if (filterVal == kMotionFilterFused) {
            m_dualMode.resetMotion();
        } else if (filterVal >= 0 && filterVal < kChannelCount) {
            m_singleMode.resetMotion(filterVal);
        } else {
            m_singleMode.resetMotion(-1);
            m_dualMode.resetMotion();
        }
        updateMotionPanel();
        update3DFusionBanner();
        appendLog(tr("已清空目标运动路程与方向记录"));
    });
    motionCtrl->addWidget(btnClearMotion);
    motionCtrl->addSpacing(6);

    m_motionSummaryLabel = new QLabel(tr("累计总路程: 0.0 px  |  净位移: 0.0 px  |  当前: 静止"), motionTab);
    m_motionSummaryLabel->setStyleSheet(QStringLiteral("font-weight:bold; color:#1e293b;"));
    m_motionSummaryLabel->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    m_motionSummaryLabel->setMinimumWidth(0);
    motionCtrl->addWidget(m_motionSummaryLabel, 1);
    motionLayout->addLayout(motionCtrl);

    m_motionTrailLabel = new QLabel(
        tr("运动历程：暂无显著移动（开始跟踪并移动目标后将自动分段记录，例如“↓ 向前 20.0 cm  ➜  → 向右 10.0 cm”；标定后自动以 cm/mm 显示）"),
        motionTab);
    m_motionTrailLabel->setWordWrap(true);
    m_motionTrailLabel->setStyleSheet(
        QStringLiteral("padding:6px 10px; border-radius:4px; background:#0f172a; color:#38bdf8; font-weight:bold;"));
    motionLayout->addWidget(m_motionTrailLabel);

    m_motionTable = new QTableWidget(0, 8, motionTab);
    m_motionTable->setHorizontalHeaderLabels({
        tr("序号"), tr("时间"), tr("来源"), tr("运动方向"), tr("方位角"), tr("本段路程"), tr("累计路程"), tr("状态")
    });
    m_motionTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    m_motionTable->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Fixed);
    m_motionTable->setColumnWidth(0, 44);
    m_motionTable->horizontalHeader()->setSectionResizeMode(2, QHeaderView::Fixed);
    m_motionTable->setColumnWidth(2, 62);
    m_motionTable->horizontalHeader()->setSectionResizeMode(7, QHeaderView::Fixed);
    m_motionTable->setColumnWidth(7, 56);
    m_motionTable->verticalHeader()->setVisible(false);
    m_motionTable->verticalHeader()->setDefaultSectionSize(22);
    m_motionTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_motionTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    motionLayout->addWidget(m_motionTable, 1);

    tabs->addTab(motionTab, tr("运动路程与方向"));

    // Tab 3: 参数设置与硬件联动（显式拆分为：公共底层跟踪参数 / 单摄像头独立参数 / 双摄像头独立参数）
    auto *paramTab = new QWidget(tabs);
    auto *paramRoot = new QVBoxLayout(paramTab);
    paramRoot->setContentsMargins(6, 6, 6, 6);
    paramRoot->setSpacing(6);

    auto *commonGroup = new QGroupBox(tr("公共底层跟踪与硬件报警参数"), paramTab);
    auto *form = new QFormLayout(commonGroup);

    auto *alarmRow = new QHBoxLayout();
    m_chkAlarmEnabled = new QCheckBox(tr("启用"), commonGroup);
    m_chkAlarmEnabled->setChecked(false);
    m_chkAlarmEnabled->setToolTip(tr("关闭时仅记录位移与轨迹、不触发超限红字与串口报警；需要超限报警时勾选即可"));
    m_spinAlarmThresh = new QDoubleSpinBox(commonGroup);
    m_spinAlarmThresh->setRange(0.1, 5000.0);
    m_spinAlarmThresh->setValue(200.0);
    m_spinAlarmThresh->setDecimals(1);
    m_spinAlarmThresh->setSuffix(tr(" (标定后为mm, 否则px)"));
    m_spinAlarmThresh->setEnabled(false);
    connect(m_chkAlarmEnabled, &QCheckBox::toggled, this, [this](bool on) {
        m_spinAlarmThresh->setEnabled(on);
        applyTrackerConfig();
        updateTelemetryTable(true);
        update3DFusionBanner();
    });
    connect(m_spinAlarmThresh, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] {
        applyTrackerConfig();
        updateTelemetryTable(true);
    });
    alarmRow->addWidget(m_chkAlarmEnabled);
    alarmRow->addWidget(m_spinAlarmThresh, 1);
    form->addRow(tr("位移超限报警门限:"), alarmRow);

    m_spinDeadzone = new QDoubleSpinBox(commonGroup);
    m_spinDeadzone->setRange(0.0, 5.0);
    m_spinDeadzone->setSingleStep(0.05);
    m_spinDeadzone->setValue(0.45);
    m_spinDeadzone->setSuffix(tr(" px"));
    m_spinDeadzone->setToolTip(tr("小于该像素幅度的静止微抖直接钳位为 0，建议 0.40~0.60 px 以抑制 ESP32-CAM 压缩抖动"));
    connect(m_spinDeadzone, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] { applyTrackerConfig(); });
    form->addRow(tr("静止抗抖动死区:"), m_spinDeadzone);

    m_spinEmaAlpha = new QDoubleSpinBox(commonGroup);
    m_spinEmaAlpha->setRange(0.1, 1.0);
    m_spinEmaAlpha->setSingleStep(0.05);
    m_spinEmaAlpha->setValue(0.50);
    m_spinEmaAlpha->setToolTip(tr("内置速度自适应滤波：静止时自动降权强平滑，移动时按 Alpha 快速跟进"));
    connect(m_spinEmaAlpha, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] { applyTrackerConfig(); });
    form->addRow(tr("坐标滤波系数 Alpha (1=不平滑):"), m_spinEmaAlpha);

    m_spinKeyPoints = new QSpinBox(commonGroup);
    m_spinKeyPoints->setRange(1, 8);
    m_spinKeyPoints->setValue(3);
    m_spinKeyPoints->setSuffix(tr(" 个（优先瓶盖+中间商标）"));
    m_spinKeyPoints->setToolTip(tr("单次框选或自动识物提取的必要关键特征点数量，默认 3 个，自动避开底部反光面"));
    connect(m_spinKeyPoints, qOverload<int>(&QSpinBox::valueChanged), this, [this] { applyTrackerConfig(); });
    form->addRow(tr("单目标关键特征点数:"), m_spinKeyPoints);

    auto *serialRow = new QHBoxLayout();
    m_comboSerialPort = new QComboBox(commonGroup);
    auto *btnRefreshCom = new QPushButton(tr("刷新"), commonGroup);
    m_btnSerialToggle = new QPushButton(tr("连接串口"), commonGroup);
    serialRow->addWidget(m_comboSerialPort, 1);
    serialRow->addWidget(btnRefreshCom);
    serialRow->addWidget(m_btnSerialToggle);
    form->addRow(tr("硬件声光报警串口 (115200):"), serialRow);

    connect(btnRefreshCom, &QPushButton::clicked, this, &MainWindow::updateSerialPorts);
    connect(m_btnSerialToggle, &QPushButton::clicked, this, [this] {
        if (m_serialAlert.isOpen()) {
            m_serialAlert.closePort();
            m_btnSerialToggle->setText(tr("连接串口"));
        } else {
            const QString port = m_comboSerialPort->currentText();
            if (m_serialAlert.openPort(port))
                m_btnSerialToggle->setText(tr("断开串口"));
        }
    });
    paramRoot->addWidget(commonGroup);

    // 单摄像头独立逻辑参数分组（对应 singlecameramode.h/.cpp）
    m_singleParamGroup = new QGroupBox(tr("单摄像头逻辑参数（singlecameramode.cpp）"), paramTab);
    auto *singleParamLayout = new QVBoxLayout(m_singleParamGroup);
    m_singleParamHint = new QLabel(
        tr("当前运行独立单目 2D 逻辑：仅处理所选单路画面，通过两点/四点标定输出平面位移、路程与方向。后续可直接在 singlecameramode.cpp 单独扩展单摄算法。"),
        m_singleParamGroup);
    m_singleParamHint->setWordWrap(true);
    m_singleParamHint->setStyleSheet(QStringLiteral("color:#475569;"));
    singleParamLayout->addWidget(m_singleParamHint);
    paramRoot->addWidget(m_singleParamGroup);

    // 双摄像头独立逻辑参数分组（对应 dualcameramode.h/.cpp）
    m_dualParamGroup = new QGroupBox(tr("双摄像头融合逻辑参数（dualcameramode.cpp）"), paramTab);
    auto *dualForm = new QFormLayout(m_dualParamGroup);

    m_comboDualStrategy = new QComboBox(m_dualParamGroup);
    m_comboDualStrategy->addItem(tr("刚体中值融合 (推荐 · 适合自动识物多点)"), int(DualFusionStrategy::RigidMedian));
    m_comboDualStrategy->addItem(tr("逐点序号配对 (P1-P1 · 适合手工对应点)"), int(DualFusionStrategy::IndexedPair));
    m_comboDualStrategy->setCurrentIndex(
        m_dualMode.config().strategy == DualFusionStrategy::IndexedPair ? 1 : 0);
    connect(m_comboDualStrategy, &QComboBox::currentIndexChanged, this, [this] {
        syncDualCameraConfigFromUi(true);
        recomputeDualCameraNow();
    });
    dualForm->addRow(tr("双视角融合策略:"), m_comboDualStrategy);

    m_spinDualSyncSkew = new QSpinBox(m_dualParamGroup);
    m_spinDualSyncSkew->setRange(50, 3000);
    m_spinDualSyncSkew->setSingleStep(50);
    m_spinDualSyncSkew->setValue(int(m_dualMode.config().maxSyncSkewMs));
    m_spinDualSyncSkew->setSuffix(tr(" ms"));
    connect(m_spinDualSyncSkew, qOverload<int>(&QSpinBox::valueChanged), this, [this] {
        syncDualCameraConfigFromUi(true);
        recomputeDualCameraNow();
    });
    dualForm->addRow(tr("帧时间同步容差:"), m_spinDualSyncSkew);

    m_chkDualInvertZParam = new QCheckBox(tr("反转侧视深度方向 (±Z)"), m_dualParamGroup);
    m_chkDualInvertZParam->setChecked(m_dualMode.config().invertDepthAxis);
    connect(m_chkDualInvertZParam, &QCheckBox::toggled, this, [this](bool on) {
        if (m_chkDualInvertZ && m_chkDualInvertZ->isChecked() != on) {
            QSignalBlocker b(m_chkDualInvertZ);
            m_chkDualInvertZ->setChecked(on);
        }
        syncDualCameraConfigFromUi(true);
        recomputeDualCameraNow();
    });
    dualForm->addRow(tr("侧视坐标极性:"), m_chkDualInvertZParam);

    m_chkDualSyncLock = new QCheckBox(tr("单侧框选/识物一次，自动同步锁定另一台摄像头"), m_dualParamGroup);
    m_chkDualSyncLock->setChecked(m_dualSyncLockEnabled);
    m_chkDualSyncLock->setToolTip(tr("在任意一路框选目标后，按类别与颜色指纹自动在另一路锁定同一目标"));
    connect(m_chkDualSyncLock, &QCheckBox::toggled, this, [this](bool on) {
        m_dualSyncLockEnabled = on;
        saveModeSettings();
    });
    dualForm->addRow(tr("双摄联动锁目标:"), m_chkDualSyncLock);
    paramRoot->addWidget(m_dualParamGroup);
    paramRoot->addStretch(1);

    tabs->addTab(paramTab, tr("参数设置与硬件联动"));

    // Tab 4: 事件日志
    m_logView = new QPlainTextEdit(tabs);
    m_logView->setReadOnly(true);
    m_logView->setMaximumBlockCount(400);
    tabs->addTab(m_logView, tr("系统日志"));

    root->addWidget(tabs, 6);
    return container;
}

void MainWindow::setCameraWorkMode(CameraWorkMode mode, bool userInitiated)
{
    if (m_workMode == mode && !userInitiated)
        return;

    m_workMode = mode;
    if (m_comboWorkMode) {
        QSignalBlocker b(m_comboWorkMode);
        const int idx = m_comboWorkMode->findData(int(mode));
        if (idx >= 0) m_comboWorkMode->setCurrentIndex(idx);
    }

    // 切入新模式时，若当前预设通道离线而其它通道已在线，自动切换到在线通道，减少手工折腾
    autoPickOnlineChannelsIfNeeded(true);
    saveModeSettings();

    if (m_plot) {
        m_plot->clearAll();
        if (m_workMode == CameraWorkMode::SingleCamera && m_comboPlotMetric &&
            m_comboPlotMetric->currentData().toInt() == int(DisplacementPlotWidget::Metric::DeltaZ)) {
            m_comboPlotMetric->setCurrentIndex(0);
        }
    }
    selectPoint(-1, -1, true);
    applyCameraModeLayout();

    if (m_workMode == CameraWorkMode::DualCamera) {
        recomputeDualCameraNow();
        if (userInitiated) {
            appendLog(tr("已切换至【双摄像头融合逻辑】：正视 CAM%1 + 侧视 CAM%2")
                          .arg(m_dualMode.config().primaryChannel + 1)
                          .arg(m_dualMode.config().secondaryChannel + 1));
        }
    } else if (userInitiated) {
        appendLog(tr("已切换至【单摄像头独立逻辑】：当前画面 CAM%1")
                      .arg(m_singleMode.activeChannel() + 1));
    }
}

void MainWindow::applyCameraModeLayout()
{
    const bool isDual = (m_workMode == CameraWorkMode::DualCamera);

    if (m_singleBarAction)
        m_singleBarAction->setVisible(!isDual);
    if (m_dualBarAction)
        m_dualBarAction->setVisible(isDual);
    if (m_singleParamGroup)
        m_singleParamGroup->setVisible(!isDual);
    if (m_dualParamGroup)
        m_dualParamGroup->setVisible(isDual);
    if (m_label3DFusion)
        m_label3DFusion->setVisible(isDual);

    if (m_videoGrid) {
        while (m_videoGrid->count() > 0)
            m_videoGrid->takeAt(0);

        if (!isDual) {
            const int active = m_singleMode.activeChannel();
            for (int i = 0; i < kChannelCount; ++i) {
                const bool show = (i == active);
                m_channels[i].panelBox->setVisible(show);
                if (show)
                    m_videoGrid->addWidget(m_channels[i].panelBox, 1);
            }
        } else {
            const int p = m_dualMode.config().primaryChannel;
            const int s = m_dualMode.config().secondaryChannel;
            for (int i = 0; i < kChannelCount; ++i) {
                if (i != p && i != s)
                    m_channels[i].panelBox->setVisible(false);
            }
            // 双摄像头模式始终保持“左=正视、右=侧视”顺序，避免左右混淆
            m_channels[p].panelBox->setVisible(true);
            m_channels[s].panelBox->setVisible(true);
            m_videoGrid->addWidget(m_channels[p].panelBox, 1);
            m_videoGrid->addWidget(m_channels[s].panelBox, 1);
        }
    }

    if (m_pointTable) {
        if (auto *hdr = m_pointTable->horizontalHeaderItem(3))
            hdr->setText(isDual ? tr("ΔY / ΔZ") : tr("ΔY"));
    }

    for (int i = 0; i < kChannelCount; ++i)
        updateChannelHeader(i);

    refreshChannelSelectorLabels();
    rebuildMotionChannelOptions();
    updateTrajectoryCanvasContext();
    updateTelemetryTable(true);
    updateMotionPanel();
    update3DFusionBanner();
    updateCameraSummary();
}

void MainWindow::refreshChannelSelectorLabels()
{
    auto labelFor = [&](int i) {
        const bool online = m_channels[i].streamAvailable || !m_channels[i].deviceAddress.isEmpty();
        return online ? tr("CAM%1(在线)").arg(i + 1) : tr("CAM%1").arg(i + 1);
    };

    if (m_comboSingleChannel) {
        QSignalBlocker b(m_comboSingleChannel);
        for (int i = 0; i < kChannelCount; ++i)
            m_comboSingleChannel->setItemText(i, labelFor(i));
        m_comboSingleChannel->setCurrentIndex(m_singleMode.activeChannel());
    }
    if (m_comboDualPrimary) {
        QSignalBlocker b(m_comboDualPrimary);
        for (int i = 0; i < kChannelCount; ++i)
            m_comboDualPrimary->setItemText(i, labelFor(i));
        m_comboDualPrimary->setCurrentIndex(m_dualMode.config().primaryChannel);
    }
    if (m_comboDualSecondary) {
        QSignalBlocker b(m_comboDualSecondary);
        for (int i = 0; i < kChannelCount; ++i)
            m_comboDualSecondary->setItemText(i, labelFor(i));
        m_comboDualSecondary->setCurrentIndex(m_dualMode.config().secondaryChannel);
    }
}

void MainWindow::rebuildMotionChannelOptions()
{
    if (!m_comboMotionChannel)
        return;

    const int prevVal = m_comboMotionChannel->currentData().toInt();
    QSignalBlocker b(m_comboMotionChannel);
    m_comboMotionChannel->clear();

    if (m_workMode == CameraWorkMode::DualCamera) {
        const int p = m_dualMode.config().primaryChannel;
        const int s = m_dualMode.config().secondaryChannel;
        m_comboMotionChannel->addItem(tr("双摄融合 (C%1+C%2)").arg(p + 1).arg(s + 1), kMotionFilterFused);
        m_comboMotionChannel->addItem(tr("仅正视 (CAM%1)").arg(p + 1), p);
        m_comboMotionChannel->addItem(tr("仅侧视 (CAM%1)").arg(s + 1), s);
        const int idx = m_comboMotionChannel->findData(prevVal);
        m_comboMotionChannel->setCurrentIndex(idx >= 0 ? idx : 0);
    } else {
        const int active = m_singleMode.activeChannel();
        m_comboMotionChannel->addItem(tr("单摄当前 (CAM%1)").arg(active + 1), active);
        m_comboMotionChannel->setCurrentIndex(0);
    }
}

void MainWindow::autoPickOnlineChannelsIfNeeded(bool forceFallback)
{
    auto isOnline = [&](int i) {
        return i >= 0 && i < kChannelCount &&
               (m_channels[i].streamAvailable || !m_channels[i].deviceAddress.isEmpty());
    };

    QVector<int> onlineList;
    for (int i = 0; i < kChannelCount; ++i) {
        if (isOnline(i))
            onlineList.append(i);
    }
    if (onlineList.isEmpty())
        return;

    bool changed = false;
    if (m_workMode == CameraWorkMode::SingleCamera) {
        const int cur = m_singleMode.activeChannel();
        if (!isOnline(cur) && (forceFallback || !m_userPinnedSingleChannel)) {
            m_singleMode.setActiveChannel(onlineList.first());
            changed = true;
            appendLog(tr("单摄像头模式自动绑定在线设备：CAM%1").arg(onlineList.first() + 1));
        }
    } else {
        int p = m_dualMode.config().primaryChannel;
        int s = m_dualMode.config().secondaryChannel;
        if ((!isOnline(p) || !isOnline(s)) && (forceFallback || !m_userPinnedDualChannels)) {
            if (onlineList.size() >= 2) {
                p = onlineList[0];
                s = onlineList[1];
                if (p != m_dualMode.config().primaryChannel || s != m_dualMode.config().secondaryChannel) {
                    m_dualMode.setChannels(p, s);
                    changed = true;
                    appendLog(tr("双摄像头模式自动配对在线设备：正视 CAM%1 + 侧视 CAM%2").arg(p + 1).arg(s + 1));
                }
            } else if (!isOnline(p) && onlineList.first() != s) {
                p = onlineList.first();
                m_dualMode.setChannels(p, s);
                changed = true;
            }
        }
    }

    if (changed) {
        saveModeSettings();
        refreshChannelSelectorLabels();
    }
}

bool MainWindow::isChannelActiveInCurrentMode(int index) const
{
    if (index < 0 || index >= kChannelCount)
        return false;
    if (m_workMode == CameraWorkMode::SingleCamera)
        return index == m_singleMode.activeChannel();
    return index == m_dualMode.config().primaryChannel ||
           index == m_dualMode.config().secondaryChannel;
}

void MainWindow::syncDualCameraConfigFromUi(bool saveSettings)
{
    DualCameraConfig cfg = m_dualMode.config();
    if (m_comboDualPrimary)
        cfg.primaryChannel = m_comboDualPrimary->currentData().toInt();
    if (m_comboDualSecondary)
        cfg.secondaryChannel = m_comboDualSecondary->currentData().toInt();
    if (m_chkDualInvertZ)
        cfg.invertDepthAxis = m_chkDualInvertZ->isChecked();
    if (m_comboDualStrategy)
        cfg.strategy = static_cast<DualFusionStrategy>(m_comboDualStrategy->currentData().toInt());
    if (m_spinDualSyncSkew)
        cfg.maxSyncSkewMs = m_spinDualSyncSkew->value();
    cfg.planeMode = currentDirectionPlaneMode();
    cfg.alarmEnabled = m_trackerConfig.alarmEnabled;
    cfg.alarmThreshold = m_trackerConfig.alarmThreshold;
    m_dualMode.setConfig(cfg);
    if (saveSettings)
        saveModeSettings();
}

void MainWindow::saveModeSettings() const
{
    QSettings s(m_settingsPath, QSettings::IniFormat);
    s.setValue(QStringLiteral("mode/workMode"), cameraWorkModeKey(m_workMode));
    s.setValue(QStringLiteral("mode/singleChannel"), m_singleMode.activeChannel());
    const auto dcfg = m_dualMode.config();
    s.setValue(QStringLiteral("mode/dualPrimary"), dcfg.primaryChannel);
    s.setValue(QStringLiteral("mode/dualSecondary"), dcfg.secondaryChannel);
    s.setValue(QStringLiteral("mode/dualInvertZ"), dcfg.invertDepthAxis);
    s.setValue(QStringLiteral("mode/dualSyncSkewMs"), int(dcfg.maxSyncSkewMs));
    s.setValue(QStringLiteral("mode/dualStrategy"), int(dcfg.strategy));
    s.setValue(QStringLiteral("mode/dualSyncLock"), m_dualSyncLockEnabled);
}

void MainWindow::recomputeDualCameraNow()
{
    if (m_workMode != CameraWorkMode::DualCamera)
        return;
    const int p = m_dualMode.config().primaryChannel;
    const int s = m_dualMode.config().secondaryChannel;
    const auto &r1 = m_channels[p].lastResult;
    const auto &r2 = m_channels[s].lastResult;
    const qint64 nowMs = monotonicMs();
    m_dualMode.update(r1, r1.observedAtMs, r2, r2.observedAtMs, nowMs);
    updateTelemetryTable(true);
    updateMotionPanel();
    update3DFusionBanner();
}

void MainWindow::updateTrajectoryCanvasContext()
{
    if (!m_trajectoryCanvas)
        return;
    const bool isDual = (m_workMode == CameraWorkMode::DualCamera);
    const DirectionPlaneMode pm = currentDirectionPlaneMode();
    if (!isDual) {
        const int chIdx = m_singleMode.activeChannel();
        const bool unitMm = m_channels[chIdx].lastResult.unitIsMm;
        const QString title = (pm == DirectionPlaneMode::HorizontalPlane)
            ? tr("单摄 2D 位置轨迹 · CAM%1 (ΔX × ΔY)").arg(chIdx + 1)
            : tr("单摄 2D 立面轨迹 · CAM%1 (ΔX × ΔY)").arg(chIdx + 1);
        m_trajectoryCanvas->setContextInfo(title, unitMm, pm, false);
    } else {
        const int p = m_dualMode.config().primaryChannel;
        const int s = m_dualMode.config().secondaryChannel;
        const bool unitMm = m_dualMode.lastResult().unitIsMm ||
                            (m_channels[p].lastResult.unitIsMm && m_channels[s].lastResult.unitIsMm);
        const QString title = (pm == DirectionPlaneMode::HorizontalPlane)
            ? tr("双摄融合 2D 俯视轨迹 · C%1正视ΔX × C%2侧视ΔZ").arg(p + 1).arg(s + 1)
            : tr("双摄融合 2D 立面轨迹 · C%1+C%2 (ΔX × ΔY)").arg(p + 1).arg(s + 1);
        m_trajectoryCanvas->setContextInfo(title, unitMm, pm, true);
    }
    updateTrajectorySummaryLabel();
}

void MainWindow::updateTrajectorySummaryLabel()
{
    if (!m_trajSummaryLabel || !m_trajectoryCanvas)
        return;
    const bool isDual = (m_workMode == CameraWorkMode::DualCamera);
    const bool unitMm = isDual
        ? m_dualMode.lastResult().unitIsMm
        : m_channels[m_singleMode.activeChannel()].lastResult.unitIsMm;
    const QString unit = unitMm ? QStringLiteral("mm") : QStringLiteral("px");
    if (!m_trajectoryCanvas->hasLatest()) {
        const QString t = tr("X:0.0 Y:0.0 %1 | 点:0").arg(unit);
        m_trajSummaryLabel->setText(t);
        m_trajSummaryLabel->setToolTip(t);
        return;
    }
    const QPointF pos = m_trajectoryCanvas->latestPosition();
    const QString axis2 = (isDual && currentDirectionPlaneMode() == DirectionPlaneMode::HorizontalPlane)
        ? QStringLiteral("Z")
        : QStringLiteral("Y");
    const QString summary = tr("X:%1 %2:%3 %4 | 路程:%5 | 点:%6")
                                .arg(pos.x(), 0, 'f', 1)
                                .arg(axis2)
                                .arg(pos.y(), 0, 'f', 1)
                                .arg(unit)
                                .arg(TargetMotionRecorder::formatDistance(m_trajectoryCanvas->totalPathLength(), unitMm))
                                .arg(m_trajectoryCanvas->pointCount());
    m_trajSummaryLabel->setText(summary);
    m_trajSummaryLabel->setToolTip(summary);
}

void MainWindow::onChannelTargetLocked(int sourceChannelIndex, const TargetSignature &sig)
{
    if (m_workMode != CameraWorkMode::DualCamera || !m_dualSyncLockEnabled || !sig.valid)
        return;
    const int p = m_dualMode.config().primaryChannel;
    const int s = m_dualMode.config().secondaryChannel;
    int partnerIdx = -1;
    if (sourceChannelIndex == p)
        partnerIdx = s;
    else if (sourceChannelIndex == s)
        partnerIdx = p;
    else
        return;

    // 同步清空双摄融合历史与轨迹画布，并向对侧在线通道下发外观指纹自动锁目标
    m_dualMode.resetMotion();
    if (m_trajectoryCanvas)
        m_trajectoryCanvas->clearTrajectory();
    if (m_plot)
        m_plot->removeSeries(QStringLiteral("FUSED-3D"));

    if (!m_channels[partnerIdx].streamAvailable) {
        appendLog(tr("双摄联动提示：对侧通道 CAM%1 尚未在线，无法自动锁定对侧目标").arg(partnerIdx + 1));
        return;
    }
    const auto algo = static_cast<TrackingAlgorithm>(m_comboAlgorithm->currentData().toInt());
    m_channels[partnerIdx].channel->lockMatchingTarget(sig, algo, true);
    appendLog(tr("双摄联动：已在 CAM%1 锁定目标，正在 CAM%2 自动匹配锁定同一目标...")
                  .arg(sourceChannelIndex + 1)
                  .arg(partnerIdx + 1));
}

QUrl MainWindow::applyProfileAndQuality(QUrl url, int index) const
{
    if (url.scheme().toLower() != QStringLiteral("udp"))
        return url;
    url = withVideoProfile(url, m_videoProfile);
    QUrlQuery q(url);
    q.removeAllQueryItems(QStringLiteral("transport"));
    q.removeAllQueryItems(QStringLiteral("hq"));
    q.removeAllQueryItems(QStringLiteral("hqq"));
    q.removeAllQueryItems(QStringLiteral("id"));
    q.addQueryItem(QStringLiteral("transport"), QStringLiteral("simple"));
    q.addQueryItem(QStringLiteral("hq"), QStringLiteral("1"));
    q.addQueryItem(QStringLiteral("hqq"), QString::number(m_jpegQualityMode));
    q.addQueryItem(QStringLiteral("id"), QString::number(index + 1));
    url.setQuery(q);
    return url;
}

void MainWindow::openChannel(int index, const QUrl &url)
{
    if (index < 0 || index >= kChannelCount || !url.isValid())
        return;
    const QUrl configured = applyProfileAndQuality(url, index);
    auto &ch = m_channels[index];
    ch.lastUrl = configured;
    ch.streamAvailable = true;
    ch.channel->open(configured);
    ch.connectButton->setText(tr("断开"));
    autoPickOnlineChannelsIfNeeded(false);
    applyCameraModeLayout();
}

void MainWindow::setChannelUnavailable(int index, const QString &reason)
{
    if (index < 0 || index >= kChannelCount) return;
    m_channels[index].streamAvailable = false;
    m_channels[index].video->setMonitoringUnavailable(reason);
    updateChannelHeader(index);
    refreshChannelSelectorLabels();
    updateCameraSummary();
}

void MainWindow::updateChannelHeader(int index)
{
    if (index < 0 || index >= kChannelCount)
        return;
    auto &ch = m_channels[index];
    if (!ch.panelBox)
        return;

    QString roleTag;
    if (m_workMode == CameraWorkMode::SingleCamera) {
        if (index == m_singleMode.activeChannel())
            roleTag = tr(" · 单摄 2D");
    } else {
        if (index == m_dualMode.config().primaryChannel)
            roleTag = tr(" · 正视 X/Y");
        else if (index == m_dualMode.config().secondaryChannel)
            roleTag = tr(" · 侧视 Z/Y");
    }

    QString title = tr("通道 %1（ESP32-CAM #%1%2）").arg(index + 1).arg(roleTag);
    if (ch.streamAvailable && !ch.lastResult.image.isNull()) {
        title += QStringLiteral("  |  %1×%2  |  %3 fps  |  %4 ms")
                     .arg(ch.lastResult.image.width())
                     .arg(ch.lastResult.image.height())
                     .arg(ch.lastResult.fps, 0, 'f', 1)
                     .arg(ch.lastResult.processMs, 0, 'f', 1);
        if (ch.lastResult.unitIsMm)
            title += tr("  |  mm已标定");
        if (ch.lastResult.refActive)
            title += tr("  |  REF防抖");
    }
    if (ch.panelBox->title() != title)
        ch.panelBox->setTitle(title);
}

void MainWindow::openCameraSettingsDialog()
{
    if (!m_cameraSettingsDialog) {
        m_cameraSettingsDialog = new QDialog(this);
        m_cameraSettingsDialog->setWindowTitle(tr("相机设置"));
        m_cameraSettingsDialog->setMinimumWidth(420);

        auto *root = new QVBoxLayout(m_cameraSettingsDialog);
        root->setSpacing(10);

        // 分组 1：视频分辨率与硬件 JPEG 质量
        auto *streamGroup = new QGroupBox(tr("图传分辨率与画质"), m_cameraSettingsDialog);
        auto *streamForm = new QFormLayout(streamGroup);

        auto *profileCol = new QVBoxLayout();
        profileCol->setSpacing(4);
        auto *profileRow = new QHBoxLayout();
        profileRow->setSpacing(6);
        m_profileButtons = new QButtonGroup(m_cameraSettingsDialog);
        for (const auto profile : {VideoProfile::Qvga25, VideoProfile::Vga12, VideoProfile::Svga}) {
            const auto preset = VideoProfile::preset(profile);
            auto *btn = new QPushButton(tr("%1×%2").arg(preset.width).arg(preset.height), streamGroup);
            btn->setCheckable(true);
            btn->setChecked(profile == m_videoProfile);
            btn->setToolTip(videoProfileCadence(profile));
            m_profileButtons->addButton(btn, profile);
            profileRow->addWidget(btn);
        }
        connect(m_profileButtons, &QButtonGroup::idClicked, this, &MainWindow::setVideoProfile);
        profileCol->addLayout(profileRow);

        m_profileHintLabel = new QLabel(videoProfileCadence(m_videoProfile), streamGroup);
        m_profileHintLabel->setStyleSheet(QStringLiteral("color:#64748b; font-size:11px;"));
        profileCol->addWidget(m_profileHintLabel);
        streamForm->addRow(tr("分辨率档位:"), profileCol);

        m_comboQuality = new QComboBox(streamGroup);
        m_comboQuality->addItem(tr("锁定 q=30（均衡）"), 30);
        m_comboQuality->addItem(tr("锁定 q=24（清晰）"), 24);
        m_comboQuality->addItem(tr("锁定 q=20（高清）"), 20);
        m_comboQuality->addItem(tr("锁定 q=16（极清）"), 16);
        m_comboQuality->addItem(tr("自适应 18~42"), -1);
        const int qIdx = m_comboQuality->findData(m_jpegQualityMode);
        m_comboQuality->setCurrentIndex(qIdx >= 0 ? qIdx : 0);
        connect(m_comboQuality, &QComboBox::currentIndexChanged, this, [this](int idx) {
            setJpegQualityMode(m_comboQuality->itemData(idx).toInt());
        });
        streamForm->addRow(tr("硬件 JPEG 质量:"), m_comboQuality);
        root->addWidget(streamGroup);

        // 分组 2：局域网设备广播扫描
        auto *discGroup = new QGroupBox(tr("ESP32-CAM 自动发现"), m_cameraSettingsDialog);
        auto *discRow = new QHBoxLayout(discGroup);
        m_discoveryStatus = new QLabel(discGroup);
        m_discoveryButton = new QPushButton(discGroup);
        connect(m_discoveryButton, &QPushButton::clicked, this, [this] {
            if (m_discovery.isRunning()) m_discovery.stop();
            else m_discovery.start();
            updateDiscoveryStatus();
        });
        discRow->addWidget(m_discoveryStatus, 1);
        discRow->addWidget(m_discoveryButton);
        root->addWidget(discGroup);

        auto *footer = new QHBoxLayout();
        auto *tip = new QLabel(tr("修改后立即下发并同步至所有在线通道"), m_cameraSettingsDialog);
        tip->setStyleSheet(QStringLiteral("color:#64748b; font-size:11px;"));
        auto *btnClose = new QPushButton(tr("关闭"), m_cameraSettingsDialog);
        connect(btnClose, &QPushButton::clicked, m_cameraSettingsDialog, &QDialog::close);
        footer->addWidget(tip, 1);
        footer->addWidget(btnClose);
        root->addLayout(footer);

        updateDiscoveryStatus();
    }

    m_cameraSettingsDialog->show();
    m_cameraSettingsDialog->raise();
    m_cameraSettingsDialog->activateWindow();
}

void MainWindow::updateCameraSummary()
{
    if (!m_cameraSummaryLabel)
        return;
    const auto preset = VideoProfile::preset(m_videoProfile);
    const QString qText = (m_jpegQualityMode < 0)
        ? tr("自适应")
        : QStringLiteral("q=%1").arg(m_jpegQualityMode);
    int discovered = 0;
    for (const auto &ch : m_channels)
        if (!ch.deviceAddress.isEmpty() || ch.streamAvailable) ++discovered;
    const QString modeText = (m_workMode == CameraWorkMode::DualCamera) ? tr("双摄") : tr("单摄");
    m_cameraSummaryLabel->setText(tr("%1 · 设备 %2/3%3 · %4×%5 · %6")
                                      .arg(modeText)
                                      .arg(discovered)
                                      .arg(m_discovery.isRunning() ? tr("(扫描中)") : QString())
                                      .arg(preset.width)
                                      .arg(preset.height)
                                      .arg(qText));
}

void MainWindow::setVideoProfile(int profile)
{
    if (!VideoProfile::valid(unsigned(profile))) return;
    m_videoProfile = profile;
    if (m_profileButtons) {
        QSignalBlocker b(m_profileButtons);
        if (auto *btn = m_profileButtons->button(profile))
            btn->setChecked(true);
    }
    if (m_profileHintLabel)
        m_profileHintLabel->setText(videoProfileCadence(profile));
    QSettings s(m_settingsPath, QSettings::IniFormat);
    s.setValue(QStringLiteral("video/profile"), videoProfileKey(profile));
    for (int i = 0; i < kChannelCount; ++i) {
        if (m_channels[i].lastUrl.isValid() && m_channels[i].streamAvailable)
            openChannel(i, m_channels[i].lastUrl);
    }
    updateCameraSummary();
    appendLog(tr("已切换分辨率档位：%1").arg(videoProfileKey(profile)));
}

void MainWindow::setJpegQualityMode(int qualityMode)
{
    m_jpegQualityMode = qualityMode;
    if (m_comboQuality) {
        QSignalBlocker b(m_comboQuality);
        const int idx = m_comboQuality->findData(qualityMode);
        if (idx >= 0) m_comboQuality->setCurrentIndex(idx);
    }
    QSettings s(m_settingsPath, QSettings::IniFormat);
    s.setValue(QStringLiteral("video/jpegQuality"), m_jpegQualityMode);
    for (int i = 0; i < kChannelCount; ++i) {
        if (m_channels[i].lastUrl.isValid() && m_channels[i].streamAvailable)
            openChannel(i, m_channels[i].lastUrl);
    }
    updateCameraSummary();
    appendLog(tr("已切换硬件 JPEG 质量：%1").arg(qualityMode < 0 ? tr("自适应") : QString::number(qualityMode)));
}

void MainWindow::toggleChannel(int index)
{
    auto &ch = m_channels[index];
    if (ch.streamAvailable) {
        ch.channel->close();
        ch.streamAvailable = false;
        ch.connectButton->setText(tr("连接"));
        ch.video->clear();
        ch.video->setStatus(tr("已手动断开"));
        ch.lastResult = ChannelResult();
        m_singleMode.resetMotion(index);
        if (m_workMode == CameraWorkMode::DualCamera && isChannelActiveInCurrentMode(index))
            m_dualMode.resetMotion();
        updateChannelHeader(index);
        refreshChannelSelectorLabels();
        updateMotionPanel();
        update3DFusionBanner();
        updateCameraSummary();
    } else if (ch.lastUrl.isValid()) {
        openChannel(index, ch.lastUrl);
    } else {
        bool ok = false;
        const QString ip = QInputDialog::getText(this, tr("手动输入 ESP32-CAM IP"),
                                                 tr("请输入通道 %1 设备 IP：").arg(index + 1),
                                                 QLineEdit::Normal, QStringLiteral("192.168.4.1"), &ok);
        if (ok && !ip.trimmed().isEmpty()) {
            QUrl url;
            url.setScheme(QStringLiteral("udp"));
            url.setHost(ip.trimmed());
            url.setPort(5006);
            openChannel(index, url);
        }
    }
}

void MainWindow::onDeviceFound(const DeviceDiscovery::Device &device)
{
    const int index = device.id - 1;
    if (index < 0 || index >= kChannelCount) return;
    auto &ch = m_channels[index];
    const QString ip = device.address.toString();
    if (!ch.deviceAddress.isEmpty() && ch.deviceAddress != ip) {
        appendLog(tr("警告：发现重复 DEVICE_ID=%1，已绑定 %2，忽略 %3").arg(device.id).arg(ch.deviceAddress, ip));
        return;
    }
    if (ch.deviceAddress.isEmpty()) {
        ch.deviceAddress = ip;
        const QString group = (index == 0) ? QStringLiteral("camera") : QStringLiteral("camera%1").arg(index + 1);
        QSettings s(m_settingsPath, QSettings::IniFormat);
        s.setValue(group + QStringLiteral("/lastIp"), ip);
        appendLog(tr("发现 ESP32-CAM #%1 @ %2").arg(device.id).arg(ip));
        openChannel(index, device.bestStreamUrl());
        updateDiscoveryStatus();
    }
}

void MainWindow::updateDiscoveryStatus()
{
    int online = 0;
    for (const auto &ch : m_channels)
        if (!ch.deviceAddress.isEmpty()) ++online;
    if (m_discoveryButton)
        m_discoveryButton->setText(m_discovery.isRunning() ? tr("停止查找") : tr("开始查找"));
    if (m_discoveryStatus) {
        m_discoveryStatus->setText(tr("已发现 %1/3 台设备%2")
                                       .arg(online)
                                       .arg(m_discovery.isRunning() ? tr("（扫描中）") : QString()));
    }
    refreshChannelSelectorLabels();
    updateCameraSummary();
}

void MainWindow::onStateChanged(int index, MjpegStream::State state, const QString &detail)
{
    auto &ch = m_channels[index];
    QString sText;
    switch (state) {
    case MjpegStream::State::Idle: sText = tr("空闲"); break;
    case MjpegStream::State::Connecting: sText = tr("连接中..."); break;
    case MjpegStream::State::Streaming: sText = tr("在线"); break;
    case MjpegStream::State::Reconnecting: sText = tr("重连中..."); break;
    }
    if (state != MjpegStream::State::Streaming && ch.lastResult.image.isNull())
        ch.video->setStatus(detail.isEmpty() ? sText : QStringLiteral("%1 (%2)").arg(sText, detail));
}

void MainWindow::onChannelResult(int index, const ChannelResult &res)
{
    auto &ch = m_channels[index];
    ch.channel->releasePending();
    ch.lastResult = res;
    ch.video->setResult(res);
    updateChannelHeader(index);

    // 仅处理当前工作模式所选的活动通道，确保单/双摄像头逻辑互不干扰
    if (!isChannelActiveInCurrentMode(index))
        return;

    const qint64 relTs = res.observedAtMs >= 0 ? res.observedAtMs : monotonicMs();

    auto appendChannelPointsToPlotAndCsv = [&](const QString &modeTag) {
        for (const auto &pt : res.points) {
            const QString key = QStringLiteral("CH%1-ID%2").arg(index + 1).arg(pt.id);
            if (pt.isReference) {
                m_plot->removeSeries(key);
                continue;
            }
            if (!pt.valid) {
                m_plot->setSeriesActive(key, false, false);
                continue;
            }
            const QString dispName = QStringLiteral("C%1-%2").arg(index + 1).arg(pt.label);
            m_plot->appendSample(key, dispName, pt.color, relTs, pt.deltaX, pt.deltaY, pt.displacement,
                                 pt.alarmed, pt.pathLength, false, 0.0);

            if (m_csvHistory.size() > 150000)
                m_csvHistory.remove(0, 30000);
            m_csvHistory.append(CsvRow{
                relTs - m_sessionStartMs, modeTag, QStringLiteral("CAM%1").arg(index + 1),
                pt.label, pt.isReference, pt.valid,
                pt.deltaX, pt.deltaY, 0.0, pt.displacement, pt.pathLength, pt.speed,
                pt.motionAngleDeg, pt.hasMotionDirection, pt.unitIsMm
            });
        }
    };

    if (m_workMode == CameraWorkMode::SingleCamera) {
        // ========== 单摄像头独立逻辑分支（SingleCameraMode） ==========
        appendChannelPointsToPlotAndCsv(QStringLiteral("single"));
        m_plot->setUnitLabel(res.unitIsMm ? QStringLiteral("mm") : QStringLiteral("px"));

        if (m_singleMode.processChannelResult(index, res, relTs))
            updateMotionPanel();

        if (m_trajectoryCanvas) {
            const auto sum = m_singleMode.summarize(res);
            if (sum.hasRigidPosition) {
                m_trajectoryCanvas->appendPosition(relTs, sum.rigidDeltaX, sum.rigidDeltaY,
                                                   sum.unitIsMm, sum.hasAlarm, false, 0.0);
                updateTrajectorySummaryLabel();
            } else {
                m_trajectoryCanvas->markGap();
            }
        }
    } else {
        // ========== 双摄像头独立逻辑分支（DualCameraMode） ==========
        appendChannelPointsToPlotAndCsv(QStringLiteral("dual"));
        // 仍更新单路分段记录，方便用户在“运动路程与方向”下拉框切换对照单路
        const bool singleRecChanged = m_singleMode.processChannelResult(index, res, relTs);

        const int p = m_dualMode.config().primaryChannel;
        const int s = m_dualMode.config().secondaryChannel;
        const auto &r1 = m_channels[p].lastResult;
        const auto &r2 = m_channels[s].lastResult;
        const bool dualRecChanged = m_dualMode.update(r1, r1.observedAtMs, r2, r2.observedAtMs, relTs);
        const auto &fused = m_dualMode.lastResult();

        if (fused.valid) {
            if (fused.framePairUpdated) {
                const qint64 fusedTs = (fused.alignedTimestampMs >= 0) ? fused.alignedTimestampMs : relTs;
                m_plot->appendSample(QStringLiteral("FUSED-3D"),
                                     QStringLiteral("3D融合"),
                                     QColor(QStringLiteral("#38bdf8")),
                                     fusedTs,
                                     fused.deltaX,
                                     fused.deltaY,
                                     fused.magnitude3D,
                                     fused.alarmed,
                                     fused.pathLength3D,
                                     false,
                                     fused.deltaZ);
                if (m_trajectoryCanvas) {
                    const DirectionPlaneMode pm = currentDirectionPlaneMode();
                    const double ty = (pm == DirectionPlaneMode::HorizontalPlane) ? fused.deltaZ : fused.deltaY;
                    const double tAlt = (pm == DirectionPlaneMode::HorizontalPlane) ? fused.deltaY : fused.deltaZ;
                    m_trajectoryCanvas->appendPosition(fusedTs, fused.deltaX, ty,
                                                       fused.unitIsMm, fused.alarmed, true, tAlt);
                    updateTrajectorySummaryLabel();
                }
                if (m_csvHistory.size() > 150000)
                    m_csvHistory.remove(0, 30000);
                m_csvHistory.append(CsvRow{
                    fusedTs - m_sessionStartMs, QStringLiteral("dual"),
                    QStringLiteral("C%1+C%2").arg(p + 1).arg(s + 1),
                    QStringLiteral("FUSED-3D"), false, true,
                    fused.deltaX, fused.deltaY, fused.deltaZ,
                    fused.magnitude3D, fused.pathLength3D, fused.speed3D,
                    fused.motionAngleDeg, fused.hasMotionDirection, fused.unitIsMm
                });
            }
            m_plot->setUnitLabel(fused.unitIsMm ? QStringLiteral("mm") : QStringLiteral("px"));
        } else {
            m_plot->setSeriesActive(QStringLiteral("FUSED-3D"), false, false);
            if (m_trajectoryCanvas)
                m_trajectoryCanvas->markGap();
            const bool anyMm = r1.unitIsMm || r2.unitIsMm;
            m_plot->setUnitLabel(anyMm ? QStringLiteral("mm") : QStringLiteral("px"));
        }

        if (dualRecChanged || singleRecChanged)
            updateMotionPanel();
        update3DFusionBanner();
    }

    const qint64 nowWallMs = monotonicMs();
    if (nowWallMs - m_lastPlotUpdateMs >= 60) {
        m_lastPlotUpdateMs = nowWallMs;
        m_plot->requestRepaint();
    }

    updateTelemetryTable(false);
}

void MainWindow::clearLostPoints(int channelIndex)
{
    int removedCount = 0;
    for (int c = 0; c < kChannelCount; ++c) {
        if (channelIndex >= 0 ? (c != channelIndex) : !isChannelActiveInCurrentMode(c))
            continue;
        auto &pts = m_channels[c].lastResult.points;
        bool chHadLost = false;
        for (int i = pts.size() - 1; i >= 0; --i) {
            if (!pts[i].valid) {
                const int id = pts[i].id;
                m_plot->removeSeries(QStringLiteral("CH%1-ID%2").arg(c + 1).arg(id));
                if (m_selectedChannelIndex == c && m_selectedPointId == id)
                    selectPoint(-1, -1, true);
                pts.removeAt(i);
                ++removedCount;
                chHadLost = true;
            }
        }
        m_channels[c].channel->removeLostPoints();
        if (chHadLost && !m_channels[c].lastResult.image.isNull())
            m_channels[c].video->setResult(m_channels[c].lastResult);
    }

    if (m_workMode == CameraWorkMode::DualCamera)
        recomputeDualCameraNow();
    else
        updateTelemetryTable(true);

    if (removedCount > 0) {
        if (channelIndex >= 0)
            appendLog(tr("已清理通道 %1 的 %2 个丢失监测点").arg(channelIndex + 1).arg(removedCount));
        else
            appendLog(tr("已一键清理 %1 个丢失监测点").arg(removedCount));
    }
}

void MainWindow::selectPoint(int channelIndex, int pointId, bool syncTable)
{
    m_selectedChannelIndex = channelIndex;
    m_selectedPointId = pointId;

    QString seriesKey;
    if (channelIndex == kFusedSelectionChannel) {
        seriesKey = QStringLiteral("FUSED-3D");
    } else if (channelIndex >= 0 && pointId > 0) {
        seriesKey = QStringLiteral("CH%1-ID%2").arg(channelIndex + 1).arg(pointId);
    }

    if (m_plot)
        m_plot->setHighlightedSeries(seriesKey);

    for (int i = 0; i < kChannelCount; ++i) {
        if (m_channels[i].video)
            m_channels[i].video->setHighlightedPointId(i == channelIndex ? pointId : -1);
    }

    if (syncTable && m_pointTable) {
        QSignalBlocker tb(m_pointTable);
        QSignalBlocker sb(m_pointTable->selectionModel());
        if (channelIndex == -1) {
            m_pointTable->clearSelection();
        } else {
            int matchRow = -1;
            for (int r = 0; r < m_pointTable->rowCount(); ++r) {
                const auto *it = m_pointTable->item(r, 0);
                if (it && it->data(Qt::UserRole).toInt() == channelIndex &&
                    it->data(Qt::UserRole + 1).toInt() == pointId) {
                    matchRow = r;
                    break;
                }
            }
            if (matchRow >= 0) {
                m_pointTable->selectRow(matchRow);
                m_pointTable->scrollToItem(m_pointTable->item(matchRow, 0));
            } else {
                m_pointTable->clearSelection();
            }
        }
    }
}

void MainWindow::applyTrackerConfig()
{
    m_trackerConfig.defaultAlgorithm = static_cast<TrackingAlgorithm>(m_comboAlgorithm->currentData().toInt());
    m_trackerConfig.refCompensationEnabled = true; // 添加了 REF 参考点时自动启用防抖补偿
    m_trackerConfig.alarmEnabled = m_chkAlarmEnabled ? m_chkAlarmEnabled->isChecked() : false;
    m_trackerConfig.alarmThreshold = m_spinAlarmThresh->value();
    m_trackerConfig.deadzonePx = m_spinDeadzone->value();
    m_trackerConfig.emaAlpha = m_spinEmaAlpha->value();
    if (m_spinKeyPoints)
        m_trackerConfig.maxKeyPointsPerObject = m_spinKeyPoints->value();

    m_singleMode.setAlarmEnabled(m_trackerConfig.alarmEnabled);
    m_singleMode.setAlarmThreshold(m_trackerConfig.alarmThreshold);
    m_dualMode.setAlarmEnabled(m_trackerConfig.alarmEnabled);
    m_dualMode.setAlarmThreshold(m_trackerConfig.alarmThreshold);
    m_dualMode.setStationaryDeadzonePx(m_trackerConfig.deadzonePx);

    m_plot->setAlarmEnabled(m_trackerConfig.alarmEnabled);
    m_plot->setAlarmThreshold(m_trackerConfig.alarmThreshold);
    for (auto &ch : m_channels)
        ch.channel->setTrackerConfig(m_trackerConfig);
}

DirectionPlaneMode MainWindow::currentDirectionPlaneMode() const
{
    if (!m_comboDirectionPlane)
        return DirectionPlaneMode::HorizontalPlane;
    return static_cast<DirectionPlaneMode>(m_comboDirectionPlane->currentData().toInt());
}

void MainWindow::updateTelemetryTable(bool force)
{
    if (!m_pointTable || !m_bannerAlarm)
        return;

    const bool isDual = (m_workMode == CameraWorkMode::DualCamera);
    QVector<int> activeChannels;
    if (!isDual) {
        activeChannels.append(m_singleMode.activeChannel());
    } else {
        activeChannels.append(m_dualMode.config().primaryChannel);
        activeChannels.append(m_dualMode.config().secondaryChannel);
    }

    int pointRows = 0;
    int lostCount = 0;
    bool anyAlarm = false;
    QString alarmSource;
    double alarmMaxVal = 0.0;
    bool alarmUnitMm = false;

    if (!isDual) {
        const auto &activeRes = m_channels[activeChannels.first()].lastResult;
        const auto summary = m_singleMode.summarize(activeRes);
        pointRows = summary.totalPoints;
        lostCount = summary.lostPoints;
        anyAlarm = summary.hasAlarm;
        alarmSource = summary.alarmSource;
        alarmMaxVal = summary.alarmMaxVal;
        alarmUnitMm = summary.alarmUnitMm;
    } else {
        for (int c : activeChannels) {
            pointRows += m_channels[c].lastResult.points.size();
            for (const auto &pt : m_channels[c].lastResult.points) {
                if (!pt.valid) {
                    ++lostCount;
                } else if (pt.alarmed && !m_dualMode.lastResult().valid) {
                    anyAlarm = true;
                    if (pt.displacement >= alarmMaxVal) {
                        alarmMaxVal = pt.displacement;
                        alarmSource = QStringLiteral("CH%1-%2").arg(c + 1).arg(pt.label);
                        alarmUnitMm = pt.unitIsMm;
                    }
                }
            }
        }
        const auto &fused = m_dualMode.lastResult();
        if (fused.valid && fused.alarmed) {
            anyAlarm = true;
            alarmSource = QStringLiteral("3D(C%1+C%2)")
                              .arg(fused.primaryChannel + 1)
                              .arg(fused.secondaryChannel + 1);
            alarmMaxVal = fused.magnitude3D;
            alarmUnitMm = fused.unitIsMm;
        }
    }

    const bool showFusedRow = isDual && (pointRows > 0 || m_dualMode.lastResult().valid);
    const int totalRows = pointRows + (showFusedRow ? 1 : 0);

    m_serialAlert.updateAlarmState(anyAlarm, alarmSource, alarmMaxVal, alarmUnitMm);

    const qint64 nowMs = monotonicMs();
    const bool rowCountChanged = (m_pointTable->rowCount() != totalRows);
    const int bannerState = anyAlarm ? 2 : (pointRows == 0 ? 0 : 1);
    if (!force && !rowCountChanged && bannerState == m_lastBannerState && (nowMs - m_lastTableUpdateMs) < 85)
        return;
    m_lastTableUpdateMs = nowMs;

    if (m_btnClearLost) {
        const bool enableClear = (lostCount > 0);
        if (m_btnClearLost->isEnabled() != enableClear)
            m_btnClearLost->setEnabled(enableClear);
        const QString clearText = enableClear ? tr("清理丢失点 (%1)").arg(lostCount) : tr("清理丢失点");
        if (m_btnClearLost->text() != clearText)
            m_btnClearLost->setText(clearText);
    }

    const DirectionPlaneMode planeMode = currentDirectionPlaneMode();
    int selectedRow = -1;
    {
        QSignalBlocker tableBlocker(m_pointTable);
        QSignalBlocker selBlocker(m_pointTable->selectionModel());

        if (rowCountChanged)
            m_pointTable->setRowCount(totalRows);

        auto setCell = [&](int r, int col, const QString &text, const QColor &fg = QColor(),
                           const QColor &bg = QColor()) -> QTableWidgetItem * {
            QTableWidgetItem *item = m_pointTable->item(r, col);
            if (!item) {
                item = new QTableWidgetItem(text);
                if (fg.isValid())
                    item->setForeground(fg);
                if (bg.isValid())
                    item->setBackground(bg);
                m_pointTable->setItem(r, col, item);
                return item;
            }
            if (item->text() != text)
                item->setText(text);
            const QVariant curFg = item->data(Qt::ForegroundRole);
            if (fg.isValid()) {
                if (!curFg.isValid() || curFg.value<QBrush>().color() != fg)
                    item->setForeground(fg);
            } else if (curFg.isValid()) {
                item->setData(Qt::ForegroundRole, QVariant());
            }
            const QVariant curBg = item->data(Qt::BackgroundRole);
            if (bg.isValid()) {
                if (!curBg.isValid() || curBg.value<QBrush>().color() != bg)
                    item->setBackground(bg);
            } else if (curBg.isValid()) {
                item->setData(Qt::BackgroundRole, QVariant());
            }
            return item;
        };

        int row = 0;

        // 双摄模式下置顶“3D融合”汇总行
        if (showFusedRow) {
            const auto &f = m_dualMode.lastResult();
            const QString unit = f.unitIsMm ? QStringLiteral("mm") : QStringLiteral("px");
            const int prec = f.unitIsMm ? 2 : 1;
            const QColor rowBg(QStringLiteral("#eff6ff"));
            const QColor accentFg = f.valid ? QColor(QStringLiteral("#0369a1")) : QColor(QStringLiteral("#64748b"));

            auto *chItem = setCell(row, 0, tr("3D融合"), accentFg, rowBg);
            chItem->setData(Qt::UserRole, kFusedSelectionChannel);
            chItem->setData(Qt::UserRole + 1, 0);

            setCell(row, 1, QStringLiteral("C%1+C%2").arg(f.primaryChannel + 1).arg(f.secondaryChannel + 1), accentFg, rowBg);
            setCell(row, 2, f.valid ? QStringLiteral("%1 %2").arg(f.deltaX, 0, 'f', prec).arg(unit) : tr("--"), accentFg, rowBg);
            setCell(row, 3, f.valid
                                ? QStringLiteral("Y:%1 Z:%2").arg(f.deltaY, 0, 'f', prec).arg(f.deltaZ, 0, 'f', prec)
                                : tr("--"),
                    accentFg, rowBg);
            setCell(row, 4, f.valid ? QStringLiteral("%1 %2").arg(f.magnitude3D, 0, 'f', prec).arg(unit) : tr("--"), accentFg, rowBg);
            setCell(row, 5, TargetMotionRecorder::formatDistance(f.pathLength3D, f.unitIsMm), accentFg, rowBg);
            setCell(row, 6, f.valid
                                ? MultiPointTracker::formatDirectionLabel(f.motionAngleDeg, f.hasMotionDirection, false, planeMode)
                                : tr("--"),
                    accentFg, rowBg);
            setCell(row, 7, QStringLiteral("%1 %2").arg(f.maxMagnitude3D, 0, 'f', prec).arg(unit), accentFg, rowBg);
            setCell(row, 8, f.valid ? QStringLiteral("%1 %2/s").arg(f.speed3D, 0, 'f', prec).arg(unit) : tr("--"), accentFg, rowBg);

            const QString stateStr = !f.valid ? tr("待同步")
                                   : (f.alarmed ? tr("3D超限!") : tr("融合正常"));
            const QColor stateFg = f.alarmed ? QColor(QStringLiteral("#ef4444"))
                                 : (f.valid ? QColor(QStringLiteral("#0284c7")) : QColor(QStringLiteral("#94a3b8")));
            setCell(row, 9, stateStr, stateFg, rowBg);

            if (m_selectedChannelIndex == kFusedSelectionChannel)
                selectedRow = row;
            ++row;
        }

        for (int c : activeChannels) {
            for (const auto &pt : m_channels[c].lastResult.points) {
                const QString unit = pt.unitIsMm ? QStringLiteral("mm") : QStringLiteral("px");
                const int prec = pt.unitIsMm ? 2 : 1;
                const QColor mutedFg = !pt.valid ? QColor(QStringLiteral("#94a3b8")) : QColor();

                auto *chItem = setCell(row, 0, tr("CAM%1").arg(c + 1), mutedFg);
                if (chItem->data(Qt::UserRole).toInt() != c)
                    chItem->setData(Qt::UserRole, c);
                if (chItem->data(Qt::UserRole + 1).toInt() != pt.id)
                    chItem->setData(Qt::UserRole + 1, pt.id);

                setCell(row, 1, pt.label, pt.valid ? pt.color.darker(115) : mutedFg);
                setCell(row, 2, pt.valid ? QStringLiteral("%1 %2").arg(pt.deltaX, 0, 'f', prec).arg(unit) : tr("--"), mutedFg);
                setCell(row, 3, pt.valid ? QStringLiteral("%1 %2").arg(pt.deltaY, 0, 'f', prec).arg(unit) : tr("--"), mutedFg);
                setCell(row, 4, pt.valid ? QStringLiteral("%1 %2").arg(pt.displacement, 0, 'f', prec).arg(unit) : tr("--"), mutedFg);
                setCell(row, 5, pt.isReference ? tr("--") : TargetMotionRecorder::formatDistance(pt.pathLength, pt.unitIsMm), mutedFg);
                setCell(row, 6, (!pt.valid || pt.isReference)
                                    ? tr("--")
                                    : MultiPointTracker::formatDirectionLabel(pt.motionAngleDeg, pt.hasMotionDirection, false, planeMode),
                        mutedFg);
                setCell(row, 7, QStringLiteral("%1 %2").arg(pt.maxDisplacement, 0, 'f', prec).arg(unit), mutedFg);
                setCell(row, 8, pt.valid ? QStringLiteral("%1 %2/s").arg(pt.speed, 0, 'f', prec).arg(unit) : tr("--"), mutedFg);

                const QString stateStr = !pt.valid ? tr("丢失")
                                       : (pt.isReference ? tr("基准稳定")
                                       : (pt.alarmed ? tr("超限报警!") : tr("正常")));
                QColor stateFg;
                if (pt.alarmed)
                    stateFg = QColor(QStringLiteral("#ef4444"));
                else if (!pt.valid)
                    stateFg = QColor(QStringLiteral("#94a3b8"));
                setCell(row, 9, stateStr, stateFg);

                if (c == m_selectedChannelIndex && pt.id == m_selectedPointId)
                    selectedRow = row;
                ++row;
            }
        }

        if (selectedRow >= 0) {
            if (m_pointTable->currentRow() != selectedRow || m_pointTable->selectedRanges().isEmpty())
                m_pointTable->selectRow(selectedRow);
        } else if (m_selectedChannelIndex != -1) {
            m_pointTable->clearSelection();
        }
    }

    if (selectedRow < 0 && m_selectedChannelIndex != -1)
        selectPoint(-1, -1, false);

    QString bannerText;
    if (anyAlarm) {
        bannerText = tr("报警：%1 超限 (%2 %3)")
                         .arg(alarmSource)
                         .arg(alarmMaxVal, 0, 'f', alarmUnitMm ? 2 : 1)
                         .arg(alarmUnitMm ? QStringLiteral("mm") : QStringLiteral("px"));
    } else if (pointRows == 0) {
        bannerText = isDual
            ? tr("待布点（框选任意画面自动联动锁定）")
            : tr("待布点（点击或框选画面添加测点）");
    } else {
        bannerText = tr("正常监测中（共 %1 个测点）").arg(pointRows);
    }
    if (m_bannerAlarm->text() != bannerText) {
        m_bannerAlarm->setText(bannerText);
        m_bannerAlarm->setToolTip(bannerText);
    }

    if (bannerState != m_lastBannerState) {
        m_lastBannerState = bannerState;
        if (bannerState == 2)
            m_bannerAlarm->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#7f1d1d; color:#fecaca; font-weight:bold;"));
        else if (bannerState == 0)
            m_bannerAlarm->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#0f172a; color:#38bdf8; font-weight:bold;"));
        else
            m_bannerAlarm->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#064e3b; color:#a7f3d0; font-weight:bold;"));
    }
}

void MainWindow::updateMotionPanel()
{
    if (!m_motionTable || !m_motionSummaryLabel || !m_motionTrailLabel || !m_comboMotionChannel)
        return;

    const DirectionPlaneMode planeMode = currentDirectionPlaneMode();
    const int filterVal = m_comboMotionChannel->currentData().toInt();

    const TargetMotionRecorder *recPtr = nullptr;
    QString sourcePrefix;
    if (m_workMode == CameraWorkMode::DualCamera && filterVal == kMotionFilterFused) {
        recPtr = &m_dualMode.motionRecorder();
        sourcePrefix = tr("双摄融合(C%1+C%2)  ")
                           .arg(m_dualMode.config().primaryChannel + 1)
                           .arg(m_dualMode.config().secondaryChannel + 1);
    } else if (filterVal >= 0 && filterVal < kChannelCount) {
        recPtr = &m_singleMode.motionRecorder(filterVal);
        sourcePrefix = tr("CAM%1  ").arg(filterVal + 1);
    } else {
        recPtr = &m_singleMode.activeMotionRecorder();
        sourcePrefix = tr("CAM%1  ").arg(m_singleMode.activeChannel() + 1);
    }

    const QVector<MotionSegment> segs = recPtr->allDisplaySegments();

    // 顶部累计汇总信息
    {
        const bool inMm = recPtr->unitIsMm();
        const double totalDist = recPtr->totalDistanceOut();
        const double netDist = recPtr->netDisplacementOut();
        const QPointF netDelta = recPtr->netDeltaOut();
        QString netDirText;
        if (netDist >= (inMm ? 2.0 : 3.0)) {
            const double netAngle = TargetMotionRecorder::angleDegFromDelta(netDelta.x(), netDelta.y());
            netDirText = QStringLiteral(" (%1)").arg(MultiPointTracker::formatDirectionLabel(netAngle, true, false, planeMode));
        }
        const QString liveDir = recPtr->hasActiveMotion()
            ? QStringLiteral("%1 (进行中)").arg(TargetMotionRecorder::directionVerb(recPtr->activeSegment().sector, planeMode))
            : tr("静止");
        m_motionSummaryLabel->setText(
            tr("%1累计总路程: %2   |   净位移: %3%4   |   当前: %5%6")
                .arg(sourcePrefix,
                     TargetMotionRecorder::formatDistance(totalDist, inMm),
                     TargetMotionRecorder::formatDistance(netDist, inMm),
                     netDirText,
                     liveDir,
                     inMm ? QString() : tr("  （未标定，标定后自动显示 cm/mm）")));
    }

    // 自然语言运动历程串联条（最多显示最近 8 段）
    if (segs.isEmpty()) {
        m_motionTrailLabel->setText(
            (m_workMode == CameraWorkMode::DualCamera && filterVal == kMotionFilterFused)
                ? tr("双摄融合运动历程：暂无显著移动（在正视与侧视均布点后移动目标，将由正视 ΔX + 侧视 ΔZ 自动合成真实前后左右历程）")
                : tr("运动历程：暂无显著移动（跟踪并移动目标后将自动记录方向与距离，例如“↓ 向前 20.0 cm  ➜  → 向右 10.0 cm”）"));
    } else {
        QStringList steps;
        const int startIdx = std::max(0, int(segs.size()) - 8);
        if (startIdx > 0)
            steps << QStringLiteral("…");
        for (int i = startIdx; i < segs.size(); ++i) {
            const auto &s = segs[i];
            const QString step = QStringLiteral("%1 %2%3")
                                     .arg(TargetMotionRecorder::directionVerb(s.sector, planeMode),
                                          TargetMotionRecorder::formatDistance(s.distanceOut, s.unitIsMm),
                                          s.active ? tr("(进行中)") : QString());
            steps << step;
        }
        m_motionTrailLabel->setText(tr("运动历程：") + steps.join(QStringLiteral("  ➜  ")));
    }

    // 分段运动明细表
    const int prevCount = m_motionTable->rowCount();
    if (prevCount != segs.size())
        m_motionTable->setRowCount(segs.size());
    auto setCell = [&](int r, int col, const QString &text, const QColor &fg = QColor()) {
        QTableWidgetItem *item = m_motionTable->item(r, col);
        if (!item) {
            item = new QTableWidgetItem(text);
            if (fg.isValid())
                item->setForeground(fg);
            m_motionTable->setItem(r, col, item);
            return;
        }
        if (item->text() != text)
            item->setText(text);
        const QVariant curFg = item->data(Qt::ForegroundRole);
        if (fg.isValid()) {
            if (!curFg.isValid() || curFg.value<QBrush>().color() != fg)
                item->setForeground(fg);
        } else if (curFg.isValid()) {
            item->setData(Qt::ForegroundRole, QVariant());
        }
    };

    for (int i = 0; i < segs.size(); ++i) {
        const auto &s = segs[i];
        const QColor liveFg = s.active ? QColor(QStringLiteral("#0284c7")) : QColor();
        const QString srcLabel = (s.channelIndex < 0)
            ? tr("3D融合")
            : tr("CAM%1").arg(s.channelIndex + 1);
        setCell(i, 0, QStringLiteral("#%1").arg(i + 1), liveFg);
        setCell(i, 1, s.timeText, liveFg);
        setCell(i, 2, srcLabel, liveFg);
        setCell(i, 3, TargetMotionRecorder::directionVerb(s.sector, planeMode), liveFg);
        setCell(i, 4, QStringLiteral("%1°").arg(int(std::round(s.angleDeg)) % 360), liveFg);
        setCell(i, 5, TargetMotionRecorder::formatDistance(s.distanceOut, s.unitIsMm), liveFg);
        setCell(i, 6, TargetMotionRecorder::formatDistance(s.cumulativeOut, s.unitIsMm), liveFg);
        setCell(i, 7, s.active ? tr("进行中") : tr("已完成"),
                s.active ? QColor(QStringLiteral("#0284c7")) : QColor(QStringLiteral("#16a34a")));
    }

    if (segs.size() > prevCount && segs.size() > 0)
        m_motionTable->scrollToBottom();
}

void MainWindow::update3DFusionBanner()
{
    if (!m_label3DFusion)
        return;
    if (m_workMode != CameraWorkMode::DualCamera) {
        m_label3DFusion->setVisible(false);
        return;
    }

    m_label3DFusion->setVisible(true);
    const auto &f = m_dualMode.lastResult();
    QString text = f.statusText;
    if (text.isEmpty()) {
        text = tr("双摄融合：需在正视(CAM%1)与侧视(CAM%2)均添加有效测点")
                   .arg(m_dualMode.config().primaryChannel + 1)
                   .arg(m_dualMode.config().secondaryChannel + 1);
    }
    if (m_label3DFusion->text() != text) {
        m_label3DFusion->setText(text);
        m_label3DFusion->setToolTip(text);
    }

    if (f.valid && f.alarmed) {
        m_label3DFusion->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#7f1d1d; color:#fecaca; font-weight:bold;"));
    } else if (f.valid) {
        m_label3DFusion->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#0c4a6e; color:#e0f2fe; font-weight:bold;"));
    } else {
        m_label3DFusion->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#1e293b; color:#cbd5e1;"));
    }
}

void MainWindow::updateSerialPorts()
{
    const QString prev = m_comboSerialPort->currentText();
    m_comboSerialPort->clear();
    m_comboSerialPort->addItems(SerialAlertController::availablePorts());
    const int idx = m_comboSerialPort->findText(prev);
    if (idx >= 0) m_comboSerialPort->setCurrentIndex(idx);
}

void MainWindow::exportCsvData()
{
    if (m_csvHistory.isEmpty()) {
        QMessageBox::information(this, tr("导出 CSV"), tr("当前暂无位移采样数据可导出。"));
        return;
    }
    const QString defaultName = QStringLiteral("displacement_%1.csv")
                                    .arg(QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss")));
    const QString path = QFileDialog::getSaveFileName(this, tr("保存位移数据 CSV"), defaultName, tr("CSV 文件 (*.csv)"));
    if (path.isEmpty()) return;

    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        QMessageBox::warning(this, tr("导出失败"), tr("无法写入文件：%1").arg(file.errorString()));
        return;
    }
    QTextStream out(&file);
    out << "elapsed_ms,mode,channel,label,is_ref,valid,dx,dy,dz,displacement,path_length,speed,direction_deg,unit\n";
    for (const auto &r : m_csvHistory) {
        out << r.elapsedMs << ',' << r.modeTag << ',' << r.channelTag << ',' << r.label << ','
            << (r.isRef ? 1 : 0) << ',' << (r.valid ? 1 : 0) << ','
            << QString::number(r.dx, 'f', 4) << ','
            << QString::number(r.dy, 'f', 4) << ','
            << QString::number(r.dz, 'f', 4) << ','
            << QString::number(r.disp, 'f', 4) << ','
            << QString::number(r.pathLength, 'f', 4) << ','
            << QString::number(r.speed, 'f', 4) << ','
            << (r.hasDirection ? QString::number(r.directionDeg, 'f', 1) : QString()) << ','
            << (r.unitIsMm ? "mm" : "px") << '\n';
    }
    appendLog(tr("已导出 %1 条采样数据至 %2").arg(m_csvHistory.size()).arg(path));
}

void MainWindow::appendLog(const QString &msg)
{
    const QString line = QStringLiteral("[%1] %2")
                             .arg(QDateTime::currentDateTime().toString(QStringLiteral("HH:mm:ss")), msg);
    if (m_logView) m_logView->appendPlainText(line);
}
