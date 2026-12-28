# The solver of m00nny_utils.blocks, built when first imported (util/native_build.py).
cmake_minimum_required(VERSION 3.18)
project(M00NNY_Blocks LANGUAGES CXX)
include("${CMAKE_CURRENT_SOURCE_DIR}/../device/extension.cmake")
m00nny_extension(_blocks)
