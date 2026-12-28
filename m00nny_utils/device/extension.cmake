# What the extensions with a processor's and a card's way have in common (blocks, waves): m00nny_extension(_blocks) makes
# the module of csrc/*.cpp beside the CMakeLists.txt that calls it, with the card's layer of this folder. It needs a C++20
# compiler alone: OpenCL and CUDA are found when a program asks for them, through the driver's own libraries.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

set(PYTHON_INCLUDE "" CACHE PATH "Where Python.h of the interpreter that loads the library is")
if (NOT EXISTS "${PYTHON_INCLUDE}/Python.h")
    message(FATAL_ERROR "no Python.h in '${PYTHON_INCLUDE}'")
endif()
find_package(Threads REQUIRED)
set(M00NNY_DEVICE_DIR "${CMAKE_CURRENT_LIST_DIR}")

function(m00nny_extension NAME)
    file(GLOB SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/*.cpp" "${M00NNY_DEVICE_DIR}/*.cpp")
    list(FILTER SOURCES EXCLUDE REGEX "/\\._[^/]*$")    # AppleDouble companions of a tree shared with macOS
    list(FILTER SOURCES EXCLUDE REGEX "/lanes\\.cpp$")
    # device/..., common/macros.h (the library's own way with the GIL), and the extension's own
    set(FOLDERS "${CMAKE_CURRENT_SOURCE_DIR}/csrc" "${M00NNY_DEVICE_DIR}/.." "${M00NNY_DEVICE_DIR}/../csrc")
    add_library(${NAME} MODULE ${SOURCES})
    set_target_properties(${NAME} PROPERTIES PREFIX "" SUFFIX ".so")
    target_include_directories(${NAME} PRIVATE ${FOLDERS} "${PYTHON_INCLUDE}")
    target_compile_options(${NAME} PRIVATE -Wall -Wextra -Wno-missing-field-initializers -Wno-cast-function-type -Wno-psabi)
    target_link_libraries(${NAME} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    if (APPLE)
        target_link_options(${NAME} PRIVATE -undefined dynamic_lookup)
    endif()

    # csrc/lanes.cpp, the loops, once for each kind of processor, chosen when it runs
    set(VARIANTS "plain")
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        list(APPEND VARIANTS "avx2" "avx512")
        target_compile_definitions(${NAME} PRIVATE LIBM00NNY_X86)
    endif()
    set(FLAGS_avx2 -mavx2 -mfma)
    set(FLAGS_avx512 -mavx512f -mfma -mprefer-vector-width=512)
    foreach (VARIANT IN LISTS VARIANTS)
        add_library(lanes_${VARIANT} OBJECT csrc/lanes.cpp)
        set_target_properties(lanes_${VARIANT} PROPERTIES POSITION_INDEPENDENT_CODE ON)
        target_include_directories(lanes_${VARIANT} PRIVATE ${FOLDERS})
        target_compile_definitions(lanes_${VARIANT} PRIVATE VARIANT=${VARIANT} $<$<NOT:$<STREQUAL:${VARIANT},plain>>:LIBM00NNY_X86>)
        target_compile_options(lanes_${VARIANT} PRIVATE ${FLAGS_${VARIANT}} -Wall -Wextra -Wno-psabi -fopenmp-simd -ffp-contract=fast)
        target_sources(${NAME} PRIVATE $<TARGET_OBJECTS:lanes_${VARIANT}>)
    endforeach()
endfunction()
