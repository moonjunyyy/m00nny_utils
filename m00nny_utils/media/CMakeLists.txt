# Decoding of pictures, video and sound for the media files of ../util, built when first imported (native.py) on the
# system's FFmpeg libraries, 5.1 or later. It needs neither CUDA nor torch.
cmake_minimum_required(VERSION 3.18)
project(M00NNY_Media LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

set(PYTHON_INCLUDE "" CACHE PATH "Where Python.h of the interpreter that loads the library is")
if (NOT EXISTS "${PYTHON_INCLUDE}/Python.h")
    message(FATAL_ERROR "no Python.h in '${PYTHON_INCLUDE}'")
endif()

file(GLOB SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/*.cpp")
list(FILTER SOURCES EXCLUDE REGEX "/\\._[^/]*$")    # AppleDouble companions of a tree shared with macOS

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat>=59.27 libavcodec>=59.37 libavfilter>=8.44 libavutil>=57.28)

add_library(_media MODULE ${SOURCES})
set_target_properties(_media PROPERTIES PREFIX "" SUFFIX ".so")
# ../csrc: common/macros.h, the library's own way with the GIL
target_include_directories(_media PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/csrc" "${CMAKE_CURRENT_SOURCE_DIR}/../csrc" "${PYTHON_INCLUDE}")
target_compile_options(_media PRIVATE -Wall -Wextra -Wno-missing-field-initializers -Wno-cast-function-type)
target_link_libraries(_media PRIVATE PkgConfig::FFMPEG)
if (APPLE)
    target_link_options(_media PRIVATE -undefined dynamic_lookup)
endif()
# an FFmpeg outside the system's folders (Homebrew, conda) is found again when the library is loaded
set_target_properties(_media PROPERTIES BUILD_RPATH "${FFMPEG_LIBRARY_DIRS}")
