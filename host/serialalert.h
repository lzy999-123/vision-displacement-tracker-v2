#pragma once

#include <QElapsedTimer>
#include <QObject>
#include <QSerialPort>
#include <QStringList>

// 可选硬件联动串口报警输出：
// 当任意监测点超出位移门限时，向单片机/ESP32/蜂鸣器串口发送 `ALARM,<标签>,<数值>\n`；
// 恢复正常时发送 `OK\n`，并内置发送节流避免串口阻塞。
class SerialAlertController : public QObject
{
    Q_OBJECT
public:
    explicit SerialAlertController(QObject *parent = nullptr);
    ~SerialAlertController() override;

    static QStringList availablePorts();
    bool openPort(const QString &portName, int baudRate = 115200);
    void closePort();
    bool isOpen() const { return m_port.isOpen(); }
    QString currentPort() const { return m_port.portName(); }

    void updateAlarmState(bool alarmed, const QString &sourceTag, double value, bool unitIsMm);

signals:
    void statusMessage(const QString &msg);

private:
    QSerialPort m_port;
    bool m_lastAlarmed = false;
    QElapsedTimer m_throttle;
};
