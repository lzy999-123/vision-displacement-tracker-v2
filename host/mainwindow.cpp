#include "mainwindow.h"

#include <QButtonGroup>
#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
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
#include "videoprofile.h"
#include "videowidget.h"

namespace {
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

    setWindowTitle(tr("基于视觉的多监测点位移跟踪系统（ESP32-CAM 无线图传 · Qt 上位机）"));
    resize(1380, 880);

    // 顶部工具栏
    auto *toolbar = addToolBar(tr("主控栏"));
    toolbar->setMovable(false);

    m_discoveryButton = new QPushButton(tr("停止查找"), this);
    m_discoveryStatus = new QLabel(tr("正在局域网广播查找 ESP32-CAM..."), this);
    toolbar->addWidget(m_discoveryButton);
    toolbar->addWidget(m_discoveryStatus);
    toolbar->addSeparator();

    auto *profiles = new QButtonGroup(this);
    for (const auto profile : {VideoProfile::Qvga25, VideoProfile::Vga12, VideoProfile::Svga}) {
        const auto preset = VideoProfile::preset(profile);
        auto *btn = new QPushButton(tr("%1×%2").arg(preset.width).arg(preset.height), this);
        btn->setCheckable(true);
        btn->setChecked(profile == m_videoProfile);
        btn->setToolTip(videoProfileCadence(profile));
        profiles->addButton(btn, profile);
        toolbar->addWidget(btn);
    }
    connect(profiles, &QButtonGroup::idClicked, this, &MainWindow::setVideoProfile);

    toolbar->addSeparator();
    toolbar->addWidget(new QLabel(tr(" JPEG质量:"), this));
    m_comboQuality = new QComboBox(this);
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
    toolbar->addWidget(m_comboQuality);

    toolbar->addSeparator();
    toolbar->addWidget(new QLabel(tr(" 跟踪模式:"), this));
    m_comboAlgorithm = new QComboBox(this);
    m_comboAlgorithm->addItem(tr("LK光流+模板 (通用纹理)"), int(TrackingAlgorithm::OpticalFlowHybrid));
    m_comboAlgorithm->addItem(tr("深色圆点质心 (高精度靶标)"), int(TrackingAlgorithm::DarkCircleCentroid));
    m_comboAlgorithm->addItem(tr("亮斑/LED 质心"), int(TrackingAlgorithm::BrightLedCentroid));
    connect(m_comboAlgorithm, &QComboBox::currentIndexChanged, this, [this] { applyTrackerConfig(); });
    toolbar->addWidget(m_comboAlgorithm);

    toolbar->addSeparator();
    m_chkRefComp = new QCheckBox(tr("Ref防抖"), this);
    m_chkRefComp->setChecked(true);
    m_chkRefComp->setToolTip(tr("勾选后扣除通道内静态参考点 (REF) 的位移，消除相机支架微振"));
    connect(m_chkRefComp, &QCheckBox::toggled, this, [this] { applyTrackerConfig(); });
    toolbar->addWidget(m_chkRefComp);

    m_chkShowTrail = new QCheckBox(tr("轨迹"), this);
    m_chkShowTrail->setChecked(true);
    connect(m_chkShowTrail, &QCheckBox::toggled, this, [this](bool on) {
        for (auto &ch : m_channels) ch.video->setShowTrajectory(on);
    });
    toolbar->addWidget(m_chkShowTrail);

    m_chkShowVec = new QCheckBox(tr("矢量"), this);
    m_chkShowVec->setChecked(true);
    connect(m_chkShowVec, &QCheckBox::toggled, this, [this](bool on) {
        for (auto &ch : m_channels) ch.video->setShowVectors(on);
    });
    toolbar->addWidget(m_chkShowVec);

    toolbar->addSeparator();
    auto *btnZeroAll = new QPushButton(tr("全部归零"), this);
    connect(btnZeroAll, &QPushButton::clicked, this, [this] {
        for (auto &ch : m_channels) ch.channel->zeroBaselines();
        m_plot->clearAll();
        appendLog(tr("已对所有在线通道执行基准归零 (0.00)"));
    });
    toolbar->addWidget(btnZeroAll);

    auto *btnClearAll = new QPushButton(tr("清空全部测点"), this);
    connect(btnClearAll, &QPushButton::clicked, this, [this] {
        for (auto &ch : m_channels) ch.channel->clearPoints();
        m_plot->clearAll();
        m_csvHistory.clear();
        appendLog(tr("已清空全部监测点"));
    });
    toolbar->addWidget(btnClearAll);

    auto *btnExport = new QPushButton(tr("导出CSV"), this);
    connect(btnExport, &QPushButton::clicked, this, &MainWindow::exportCsvData);
    toolbar->addWidget(btnExport);

    // 主体布局：上方三路视频，下方监测看板
    auto *splitter = new QSplitter(Qt::Vertical, this);

    auto *videoArea = new QWidget(this);
    auto *videoGrid = new QHBoxLayout(videoArea);
    videoGrid->setContentsMargins(6, 6, 6, 4);
    videoGrid->setSpacing(6);
    for (int i = 0; i < kChannelCount; ++i)
        videoGrid->addWidget(buildChannelPanel(i), 1);

    splitter->addWidget(videoArea);
    splitter->addWidget(buildDashboard());
    splitter->setStretchFactor(0, 5);
    splitter->setStretchFactor(1, 4);
    setCentralWidget(splitter);

    statusBar()->showMessage(tr("操作提示：左键单击画面添加测点；Shift+左键添加静态参考点(REF)；左键拖拽框选自动批量提取靶标；右键点位可删改。"));

    // 设备自动发现
    connect(m_discoveryButton, &QPushButton::clicked, this, [this] {
        if (m_discovery.isRunning()) m_discovery.stop();
        else m_discovery.start();
        updateDiscoveryStatus();
    });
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
}

MainWindow::~MainWindow() = default;

QWidget *MainWindow::buildChannelPanel(int index)
{
    auto &ch = m_channels[index];
    QSettings settings(m_settingsPath, QSettings::IniFormat);
    const QString group = (index == 0) ? QStringLiteral("camera") : QStringLiteral("camera%1").arg(index + 1);
    const bool savedRotate = settings.value(group + QStringLiteral("/rotate180"), false).toBool();

    ch.panelBox = new QGroupBox(tr("通道 %1（ESP32-CAM #%1）").arg(index + 1), this);
    auto *layout = new QVBoxLayout(ch.panelBox);
    layout->setContentsMargins(6, 8, 6, 6);
    layout->setSpacing(4);

    ch.channel = new Channel(this);
    ch.channel->setRotate180(savedRotate);

    ch.video = new VideoWidget(tr("CAM%1").arg(index + 1), ch.panelBox);
    ch.video->setRotate180(savedRotate);
    layout->addWidget(ch.video, 1);

    // 通道控制按钮条
    auto *ctrlRow1 = new QHBoxLayout();
    ctrlRow1->setSpacing(4);
    ch.connectButton = new QPushButton(tr("重连"), ch.panelBox);
    ch.calib2PtButton = new QPushButton(tr("两点标定(mm)"), ch.panelBox);
    ch.calib4PtButton = new QPushButton(tr("四点透视标定"), ch.panelBox);
    ch.resetCalibButton = new QPushButton(tr("清除标定"), ch.panelBox);
    ctrlRow1->addWidget(ch.connectButton);
    ctrlRow1->addWidget(ch.calib2PtButton);
    ctrlRow1->addWidget(ch.calib4PtButton);
    ctrlRow1->addWidget(ch.resetCalibButton);
    layout->addLayout(ctrlRow1);

    auto *ctrlRow2 = new QHBoxLayout();
    ctrlRow2->setSpacing(6);
    ch.chkRotate180 = new QCheckBox(tr("180°倒装"), ch.panelBox);
    ch.chkRotate180->setChecked(savedRotate);
    ch.chkEnhance = new QCheckBox(tr("清晰度增强"), ch.panelBox);
    auto *btnClearPts = new QPushButton(tr("清点"), ch.panelBox);
    ch.statusLabel = new QLabel(tr("待机"), ch.panelBox);
    ch.statusLabel->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    ctrlRow2->addWidget(ch.chkRotate180);
    ctrlRow2->addWidget(ch.chkEnhance);
    ctrlRow2->addWidget(btnClearPts);
    ctrlRow2->addWidget(ch.statusLabel, 1);
    layout->addLayout(ctrlRow2);

    // 信号绑定
    connect(ch.connectButton, &QPushButton::clicked, this, [this, index] { toggleChannel(index); });
    connect(ch.chkRotate180, &QCheckBox::toggled, this, [this, index, group](bool on) {
        m_channels[index].channel->setRotate180(on);
        m_channels[index].video->setRotate180(on);
        QSettings s(m_settingsPath, QSettings::IniFormat);
        s.setValue(group + QStringLiteral("/rotate180"), on);
    });
    connect(ch.chkEnhance, &QCheckBox::toggled, this, [this, index](bool on) {
        m_channels[index].channel->setImageEnhance(on);
    });
    connect(btnClearPts, &QPushButton::clicked, this, [this, index] {
        m_channels[index].channel->clearPoints();
        m_plot->removeSeriesPrefix(QStringLiteral("CH%1-").arg(index + 1));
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
        bool anyMm = false;
        for (const auto &c : m_channels)
            if (c.lastResult.unitIsMm) anyMm = true;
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
        m_channels[index].channel->addTargetsInRoi(roi, algo);
        appendLog(tr("通道 %1 在框选区域 (%2×%3) 内自动识别靶标点")
                      .arg(index + 1).arg(roi.width()).arg(roi.height()));
    });
    connect(ch.video, &VideoWidget::pointRemoveRequested, this, [this, index](int id) {
        m_channels[index].channel->removePoint(id);
        m_plot->removeSeriesPrefix(QStringLiteral("CH%1-ID%2").arg(index + 1).arg(id));
    });
    connect(ch.video, &VideoWidget::pointToggleRefRequested, this, [this, index](int id) {
        m_channels[index].channel->toggleReference(id);
    });
    connect(ch.video, &VideoWidget::clearAllPointsRequested, this, [this, index] {
        m_channels[index].channel->clearPoints();
        m_plot->removeSeriesPrefix(QStringLiteral("CH%1-").arg(index + 1));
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

    return ch.panelBox;
}

QWidget *MainWindow::buildDashboard()
{
    auto *container = new QWidget(this);
    auto *root = new QHBoxLayout(container);
    root->setContentsMargins(6, 2, 6, 6);
    root->setSpacing(8);

    // 左侧：总览报警横幅 + 测点实时数据表 + 多视角3D合成卡片
    auto *leftCol = new QVBoxLayout();
    leftCol->setSpacing(6);

    auto *bannerRow = new QHBoxLayout();
    m_bannerAlarm = new QLabel(tr("状态：正常监测中（请点击画面添加监测点）"), container);
    m_bannerAlarm->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#0f172a; color:#38bdf8; font-weight:bold;"));
    m_label3DFusion = new QLabel(tr("双视角3D合成：需通道1(正视)与通道2(侧视)均存在有效测点"), container);
    m_label3DFusion->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#1e293b; color:#cbd5e1;"));
    bannerRow->addWidget(m_bannerAlarm, 1);
    bannerRow->addWidget(m_label3DFusion, 1);
    leftCol->addLayout(bannerRow);

    m_pointTable = new QTableWidget(0, 9, container);
    m_pointTable->setHorizontalHeaderLabels({
        tr("通道"), tr("测点"), tr("属性"), tr("ΔX"), tr("ΔY"), tr("总位移"), tr("历史峰值"), tr("速率"), tr("状态")
    });
    m_pointTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    m_pointTable->verticalHeader()->setVisible(false);
    m_pointTable->setEditTriggers(QAbstractItemView::NoEditTriggers);
    m_pointTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    leftCol->addWidget(m_pointTable, 1);
    root->addLayout(leftCol, 5);

    // 右侧 Tabs：实时位移波形 / 参数设置与串口联动 / 事件日志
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
    plotCtrl->addWidget(m_comboPlotMetric);

    plotCtrl->addWidget(new QLabel(tr("时间窗:"), plotTab));
    m_comboPlotWindow = new QComboBox(plotTab);
    m_comboPlotWindow->addItem(tr("10 秒"), 10);
    m_comboPlotWindow->addItem(tr("20 秒"), 20);
    m_comboPlotWindow->addItem(tr("60 秒"), 60);
    m_comboPlotWindow->setCurrentIndex(1);
    plotCtrl->addWidget(m_comboPlotWindow);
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
    tabs->addTab(plotTab, tr("实时位移波形"));

    // Tab 2: 跟踪参数与串口联动
    auto *paramTab = new QWidget(tabs);
    auto *form = new QFormLayout(paramTab);

    m_spinAlarmThresh = new QDoubleSpinBox(paramTab);
    m_spinAlarmThresh->setRange(0.1, 5000.0);
    m_spinAlarmThresh->setValue(5.0);
    m_spinAlarmThresh->setDecimals(2);
    m_spinAlarmThresh->setSuffix(tr(" (标定后为mm, 否则px)"));
    connect(m_spinAlarmThresh, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] { applyTrackerConfig(); });
    form->addRow(tr("位移超限报警门限:"), m_spinAlarmThresh);

    m_spinDeadzone = new QDoubleSpinBox(paramTab);
    m_spinDeadzone->setRange(0.0, 5.0);
    m_spinDeadzone->setSingleStep(0.05);
    m_spinDeadzone->setValue(0.15);
    m_spinDeadzone->setSuffix(tr(" px"));
    connect(m_spinDeadzone, qOverload<double>(&QDoubleSpinBox::valueChanged), this, [this] { applyTrackerConfig(); });
    form->addRow(tr("静止抗抖动死区:"), m_spinDeadzone);

    m_spinEmaAlpha = new QDoubleSpinBox(paramTab);
    m_spinEmaAlpha->setRange(0.1, 1.0);
    m_spinEmaAlpha->setSingleStep(0.05);
    m_spinEmaAlpha->setValue(0.65);
    form->addRow(tr("坐标滤波系数 Alpha (1=不平滑):"), m_spinEmaAlpha);

    auto *serialRow = new QHBoxLayout();
    m_comboSerialPort = new QComboBox(paramTab);
    auto *btnRefreshCom = new QPushButton(tr("刷新"), paramTab);
    m_btnSerialToggle = new QPushButton(tr("连接串口"), paramTab);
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
    tabs->addTab(paramTab, tr("参数设置与硬件联动"));

    // Tab 3: 事件日志
    m_logView = new QPlainTextEdit(tabs);
    m_logView->setReadOnly(true);
    m_logView->setMaximumBlockCount(400);
    tabs->addTab(m_logView, tr("系统日志"));

    root->addWidget(tabs, 6);
    return container;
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
}

void MainWindow::setChannelUnavailable(int index, const QString &reason)
{
    if (index < 0 || index >= kChannelCount) return;
    m_channels[index].streamAvailable = false;
    m_channels[index].video->setMonitoringUnavailable(reason);
}

void MainWindow::setVideoProfile(int profile)
{
    if (!VideoProfile::valid(unsigned(profile))) return;
    m_videoProfile = profile;
    QSettings s(m_settingsPath, QSettings::IniFormat);
    s.setValue(QStringLiteral("video/profile"), videoProfileKey(profile));
    for (int i = 0; i < kChannelCount; ++i) {
        if (m_channels[i].lastUrl.isValid() && m_channels[i].streamAvailable)
            openChannel(i, m_channels[i].lastUrl);
    }
    appendLog(tr("已切换分辨率档位：%1").arg(videoProfileKey(profile)));
}

void MainWindow::setJpegQualityMode(int qualityMode)
{
    m_jpegQualityMode = qualityMode;
    QSettings s(m_settingsPath, QSettings::IniFormat);
    s.setValue(QStringLiteral("video/jpegQuality"), m_jpegQualityMode);
    for (int i = 0; i < kChannelCount; ++i) {
        if (m_channels[i].lastUrl.isValid() && m_channels[i].streamAvailable)
            openChannel(i, m_channels[i].lastUrl);
    }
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
    m_discoveryButton->setText(m_discovery.isRunning() ? tr("停止查找") : tr("开始查找"));
    m_discoveryStatus->setText(tr("已发现 %1/3 台设备%2")
                                   .arg(online)
                                   .arg(m_discovery.isRunning() ? tr("（扫描中）") : QString()));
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
    ch.statusLabel->setText(detail.isEmpty() ? sText : QStringLiteral("%1 (%2)").arg(sText, detail));
    if (state != MjpegStream::State::Streaming && ch.lastResult.image.isNull())
        ch.video->setStatus(ch.statusLabel->text());
}

void MainWindow::onChannelResult(int index, const ChannelResult &res)
{
    auto &ch = m_channels[index];
    ch.channel->releasePending();
    ch.lastResult = res;
    ch.video->setResult(res);

    const qint64 relTs = res.observedAtMs >= 0 ? res.observedAtMs : monotonicMs();
    for (const auto &pt : res.points) {
        if (pt.isReference || !pt.valid) continue;
        const QString key = QStringLiteral("CH%1-ID%2").arg(index + 1).arg(pt.id);
        const QString dispName = QStringLiteral("C%1-%2").arg(index + 1).arg(pt.label);
        m_plot->appendSample(key, dispName, pt.color, relTs, pt.deltaX, pt.deltaY, pt.displacement);

        if (m_csvHistory.size() > 150000)
            m_csvHistory.remove(0, 30000);
        m_csvHistory.append(CsvRow{
            relTs - m_sessionStartMs, index + 1, pt.label, pt.isReference, pt.valid,
            pt.deltaX, pt.deltaY, pt.displacement, pt.speed, pt.unitIsMm
        });
    }
    bool anyMm = false;
    for (const auto &c : m_channels)
        if (c.lastResult.unitIsMm) anyMm = true;
    m_plot->setUnitLabel(anyMm ? QStringLiteral("mm") : QStringLiteral("px"));

    updateTelemetryTable();
    update3DFusionBanner();
}

void MainWindow::applyTrackerConfig()
{
    m_trackerConfig.defaultAlgorithm = static_cast<TrackingAlgorithm>(m_comboAlgorithm->currentData().toInt());
    m_trackerConfig.refCompensationEnabled = m_chkRefComp->isChecked();
    m_trackerConfig.alarmThreshold = m_spinAlarmThresh->value();
    m_trackerConfig.deadzonePx = m_spinDeadzone->value();
    m_trackerConfig.emaAlpha = m_spinEmaAlpha->value();

    m_plot->setAlarmThreshold(m_trackerConfig.alarmThreshold);
    for (auto &ch : m_channels)
        ch.channel->setTrackerConfig(m_trackerConfig);
}

void MainWindow::updateTelemetryTable()
{
    int totalRows = 0;
    bool anyAlarm = false;
    QString alarmSource;
    double alarmMaxVal = 0.0;
    bool alarmUnitMm = false;

    for (const auto &ch : m_channels)
        totalRows += ch.lastResult.points.size();

    m_pointTable->setRowCount(totalRows);
    int row = 0;
    for (int c = 0; c < kChannelCount; ++c) {
        for (const auto &pt : m_channels[c].lastResult.points) {
            const QString unit = pt.unitIsMm ? QStringLiteral("mm") : QStringLiteral("px");
            const int prec = pt.unitIsMm ? 2 : 1;

            m_pointTable->setItem(row, 0, new QTableWidgetItem(tr("CAM%1").arg(c + 1)));
            m_pointTable->setItem(row, 1, new QTableWidgetItem(pt.label));
            m_pointTable->setItem(row, 2, new QTableWidgetItem(pt.isReference ? tr("REF参考") : tr("测点")));
            m_pointTable->setItem(row, 3, new QTableWidgetItem(pt.valid ? QStringLiteral("%1 %2").arg(pt.deltaX, 0, 'f', prec).arg(unit) : tr("--")));
            m_pointTable->setItem(row, 4, new QTableWidgetItem(pt.valid ? QStringLiteral("%1 %2").arg(pt.deltaY, 0, 'f', prec).arg(unit) : tr("--")));
            m_pointTable->setItem(row, 5, new QTableWidgetItem(pt.valid ? QStringLiteral("%1 %2").arg(pt.displacement, 0, 'f', prec).arg(unit) : tr("--")));
            m_pointTable->setItem(row, 6, new QTableWidgetItem(QStringLiteral("%1 %2").arg(pt.maxDisplacement, 0, 'f', prec).arg(unit)));
            m_pointTable->setItem(row, 7, new QTableWidgetItem(pt.valid ? QStringLiteral("%1 %2/s").arg(pt.speed, 0, 'f', prec).arg(unit) : tr("--")));

            const QString stateStr = !pt.valid ? tr("丢失")
                                   : (pt.isReference ? tr("基准稳定")
                                   : (pt.alarmed ? tr("超限报警!") : tr("正常")));
            auto *stateItem = new QTableWidgetItem(stateStr);
            if (pt.alarmed) {
                stateItem->setForeground(QColor(QStringLiteral("#ef4444")));
                anyAlarm = true;
                if (pt.displacement >= alarmMaxVal) {
                    alarmMaxVal = pt.displacement;
                    alarmSource = QStringLiteral("CH%1-%2").arg(c + 1).arg(pt.label);
                    alarmUnitMm = pt.unitIsMm;
                }
            } else if (!pt.valid) {
                stateItem->setForeground(QColor(QStringLiteral("#94a3b8")));
            }
            m_pointTable->setItem(row, 8, stateItem);
            ++row;
        }
    }

    if (anyAlarm) {
        m_bannerAlarm->setText(tr("报警：%1 位移超限 (%2 %3)")
                                   .arg(alarmSource)
                                   .arg(alarmMaxVal, 0, 'f', alarmUnitMm ? 2 : 1)
                                   .arg(alarmUnitMm ? QStringLiteral("mm") : QStringLiteral("px")));
        m_bannerAlarm->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#7f1d1d; color:#fecaca; font-weight:bold;"));
    } else if (totalRows == 0) {
        m_bannerAlarm->setText(tr("状态：待布点（点击视频画面添加监测点）"));
        m_bannerAlarm->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#0f172a; color:#38bdf8; font-weight:bold;"));
    } else {
        m_bannerAlarm->setText(tr("状态：正常监测中（共 %1 个点位）").arg(totalRows));
        m_bannerAlarm->setStyleSheet(QStringLiteral("padding:6px 10px; border-radius:4px; background:#064e3b; color:#a7f3d0; font-weight:bold;"));
    }

    m_serialAlert.updateAlarmState(anyAlarm, alarmSource, alarmMaxVal, alarmUnitMm);
}

void MainWindow::update3DFusionBanner()
{
    const auto &r1 = m_channels[0].lastResult;
    const auto &r2 = m_channels[1].lastResult;
    const auto fused = Fusion3D::computeOrthogonal(r1.points, r1.observedAtMs, r2.points, r2.observedAtMs);
    if (fused.isEmpty()) {
        m_label3DFusion->setText(tr("双视角3D合成：需通道1(正视)与通道2(侧视)均存在有效测点"));
        return;
    }
    QStringList parts;
    for (int i = 0; i < std::min<int>(2, fused.size()); ++i) {
        const auto &f = fused[i];
        if (!f.valid) {
            parts << QStringLiteral("%1:未同步/未同单位").arg(f.label);
        } else {
            const QString u = f.unitIsMm ? QStringLiteral("mm") : QStringLiteral("px");
            parts << QStringLiteral("%1(%2,%3,%4) |Δ|=%5%6")
                         .arg(f.label)
                         .arg(f.deltaX, 0, 'f', 1)
                         .arg(f.deltaY, 0, 'f', 1)
                         .arg(f.deltaZ, 0, 'f', 1)
                         .arg(f.magnitude3D, 0, 'f', 2)
                         .arg(u);
        }
    }
    m_label3DFusion->setText(tr("3D正交合成: ") + parts.join(QStringLiteral("  |  ")));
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
    out << "elapsed_ms,channel,label,is_ref,valid,dx,dy,displacement,speed,unit\n";
    for (const auto &r : m_csvHistory) {
        out << r.elapsedMs << ',' << r.channelIndex << ',' << r.label << ','
            << (r.isRef ? 1 : 0) << ',' << (r.valid ? 1 : 0) << ','
            << QString::number(r.dx, 'f', 4) << ','
            << QString::number(r.dy, 'f', 4) << ','
            << QString::number(r.disp, 'f', 4) << ','
            << QString::number(r.speed, 'f', 4) << ','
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
