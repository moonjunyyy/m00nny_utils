# The solver of m00nny_utils.blocks, built when first imported (util/native_build.py). It needs a C++20 compiler alone:
# OpenCL and CUDA are found when a program asks for them, through the driver's own libraries.
cmake_minimum_required(VERSION 3.18)
project(M00NNY_Blocks LANGUAGES CXX)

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

find_package(Threads REQUIRED)
list(FILTER SOURCES EXCLUDE REGEX "/lanes\\.cpp$")
add_library(_blocks MODULE ${SOURCES})
set_target_properties(_blocks PROPERTIES PREFIX "" SUFFIX ".so")
target_include_directories(_blocks PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/csrc" "${CMAKE_CURRENT_SOURCE_DIR}/../csrc" "${PYTHON_INCLUDE}")
target_compile_options(_blocks PRIVATE -Wall -Wextra -Wno-missing-field-initializers -Wno-cast-function-type -Wno-psabi)
target_link_libraries(_blocks PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
if (APPLE)
    target_link_options(_blocks PRIVATE -undefined dynamic_lookup)
endif()

# lanes.cpp once for each kind of processor, chosen when it runs
set(VARIANTS "plain")
if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    list(APPEND VARIANTS "avx2" "avx512")
    target_compile_definitions(_blocks PRIVATE LIBM00NNY_X86)
endif()
set(FLAGS_avx2 -mavx2 -mfma)
set(FLAGS_avx512 -mavx512f -mfma -mprefer-vector-width=512)
foreach (VARIANT IN LISTS VARIANTS)
    add_library(lanes_${VARIANT} OBJECT csrc/lanes.cpp)
    set_target_properties(lanes_${VARIANT} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(lanes_${VARIANT} PRIVATE VARIANT=${VARIANT} $<$<NOT:$<STREQUAL:${VARIANT},plain>>:LIBM00NNY_X86>)
    target_compile_options(lanes_${VARIANT} PRIVATE ${FLAGS_${VARIANT}} -Wall -Wextra -Wno-psabi -fopenmp-simd -ffp-contract=fast)
    target_sources(_blocks PRIVATE $<TARGET_OBJECTS:lanes_${VARIANT}>)
endforeach()
