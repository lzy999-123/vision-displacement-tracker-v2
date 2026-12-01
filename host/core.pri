# 与界面无关的核心模块，主程序和测试共用。
QT += concurrent
INCLUDEPATH += $$quote($$PWD)
LIBS += -lopencv_video$${OPENCV_VER}$${OPENCV_SUFFIX} \
        -lopencv_calib3d$${OPENCV_VER}$${OPENCV_SUFFIX} \
        -lopencv_dnn$${OPENCV_VER}$${OPENCV_SUFFIX}

SOURCES += \
    $$quote($$PWD/mjpegparser.cpp) \
    $$quote($$PWD/mjpegstream.cpp) \
    $$quote($$PWD/udpstream.cpp) \
    $$quote($$PWD/devicediscovery.cpp) \
    $$quote($$PWD/yolosegmenter.cpp) \
    $$quote($$PWD/multipointtracker.cpp) \
    $$quote($$PWD/singlecameramode.cpp) \
    $$quote($$PWD/dualcameramode.cpp) \
    $$quote($$PWD/channel.cpp)

HEADERS += \
    $$quote($$PWD/cameraconfigpath.h) \
    $$quote($$PWD/cameramode.h) \
    $$quote($$PWD/mjpegparser.h) \
    $$quote($$PWD/mjpegstream.h) \
    $$quote($$PWD/udpstream.h) \
    $$quote($$PWD/videoprofile.h) \
    $$quote($$PWD/devicediscovery.h) \
    $$quote($$PWD/yolosegmenter.h) \
    $$quote($$PWD/multipointtracker.h) \
    $$quote($$PWD/motiontracker.h) \
    $$quote($$PWD/fusion3d.h) \
    $$quote($$PWD/singlecameramode.h) \
    $$quote($$PWD/dualcameramode.h) \
    $$quote($$PWD/channel.h)
