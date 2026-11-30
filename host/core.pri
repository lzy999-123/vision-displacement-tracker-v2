# 与界面无关的核心模块，主程序和测试共用。
QT += concurrent
INCLUDEPATH += $$quote($$PWD)
LIBS += -lopencv_video$${OPENCV_VER}$${OPENCV_SUFFIX} \
        -lopencv_calib3d$${OPENCV_VER}$${OPENCV_SUFFIX}

SOURCES += \
    $$quote($$PWD/mjpegparser.cpp) \
    $$quote($$PWD/mjpegstream.cpp) \
    $$quote($$PWD/udpstream.cpp) \
    $$quote($$PWD/devicediscovery.cpp) \
    $$quote($$PWD/multipointtracker.cpp) \
    $$quote($$PWD/channel.cpp)

HEADERS += \
    $$quote($$PWD/cameraconfigpath.h) \
    $$quote($$PWD/mjpegparser.h) \
    $$quote($$PWD/mjpegstream.h) \
    $$quote($$PWD/udpstream.h) \
    $$quote($$PWD/videoprofile.h) \
    $$quote($$PWD/devicediscovery.h) \
    $$quote($$PWD/multipointtracker.h) \
    $$quote($$PWD/fusion3d.h) \
    $$quote($$PWD/channel.h)
