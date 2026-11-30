#include "serialalert.h"

#include <QSerialPortInfo>

SerialAlertController::SerialAlertController(QObject *parent)
    : QObject(parent)
{
    m_throttle.start();
}

SerialAlertController::~SerialAlertController()
{
    closePort();
}

QStringList SerialAlertController::availablePorts()
{
    QStringList out;
    for (const auto &info : QSerialPortInfo::availablePorts())
        out << info.portName();
    return out;
}

bool SerialAlertController::openPort(const QString &portName, int baudRate)
{
    closePort();
    if (portName.isEmpty())
        return false;
    m_port.setPortName(portName);
    m_port.setBaudRate(baudRate);
    m_port.setDataBits(QSerialPort::Data8);
    m_port.setParity(QSerialPort::NoParity);
    m_port.setStopBits(QSerialPort::OneStop);
    if (!m_port.open(QIODevice::ReadWrite)) {
        emit statusMessage(QStringLiteral("串口打开失败 %1: %2").arg(portName, m_port.errorString()));
        return false;
    }
    m_lastAlarmed = false;
    emit statusMessage(QStringLiteral("串口报警联动已连接: %1 @ %2").arg(portName).arg(baudRate));
    return true;
}

void SerialAlertController::closePort()
{
    if (m_port.isOpen()) {
        m_port.close();
        emit statusMessage(QStringLiteral("串口联动已断开"));
    }
}

void SerialAlertController::updateAlarmState(bool alarmed, const QString &sourceTag, double value, bool unitIsMm)
{
    if (!m_port.isOpen())
        return;
    const bool changed = (alarmed != m_lastAlarmed);
    if (!changed && (!alarmed || m_throttle.elapsed() < 500))
        return;

    m_lastAlarmed = alarmed;
    m_throttle.restart();

    const QByteArray payload = alarmed
        ? QStringLiteral("ALARM,%1,%2,%3\n")
              .arg(sourceTag)
              .arg(value, 0, 'f', 2)
              .arg(unitIsMm ? QStringLiteral("mm") : QStringLiteral("px"))
              .toUtf8()
        : QByteArrayLiteral("OK\n");
    m_port.write(payload);
}
