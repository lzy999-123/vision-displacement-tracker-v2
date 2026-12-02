QT += core gui widgets network testlib
CONFIG += c++17 console testcase
CONFIG -= app_bundle
TARGET = displacement_test

OPENCV_MODULES = core imgproc imgcodecs
include(../opencv.pri)
include(../core.pri)

HEADERS += ../trajectorycanvas.h
SOURCES += ../trajectorycanvas.cpp displacement_test.cpp
