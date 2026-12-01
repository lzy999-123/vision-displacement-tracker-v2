QT += core gui widgets network serialport concurrent
CONFIG += c++17
TARGET = MultiPointTracker
win32:LIBS += -lwlanapi

OPENCV_MODULES = core imgproc imgcodecs
include(opencv.pri)
include(core.pri)

SOURCES += \
    main.cpp \
    cameraruntime.cpp \
    cameraserialsession.cpp \
    camerawifisession.cpp \
    videowidget.cpp \
    displacementplot.cpp \
    trajectorycanvas.cpp \
    serialalert.cpp \
    mainwindow.cpp

HEADERS += \
    cameraruntime.h \
    cameraserialsession.h \
    camerawifisession.h \
    videowidget.h \
    displacementplot.h \
    trajectorycanvas.h \
    serialalert.h \
    mainwindow.h
