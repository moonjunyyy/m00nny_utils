# What is solid, from surfaces, outlines and drawings (m00nny_utils.simulator), built when first imported (util/native_build.py).
cmake_minimum_required(VERSION 3.18)
project(M00NNY_Simulator LANGUAGES CXX)
include("${CMAKE_CURRENT_SOURCE_DIR}/../device/extension.cmake")
m00nny_extension(_solid PLAIN)
