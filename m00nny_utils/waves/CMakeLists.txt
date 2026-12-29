# The sum of waves of m00nny_utils.waves, built when first imported (util/native_build.py).
cmake_minimum_required(VERSION 3.18)
project(M00NNY_Waves LANGUAGES CXX)
include("${CMAKE_CURRENT_SOURCE_DIR}/../device/extension.cmake")
m00nny_extension(_waves)
