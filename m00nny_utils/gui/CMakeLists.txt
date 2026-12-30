# The windows and pictures of m00nny_utils.gui, built when first imported (gui/native.py). It stands apart from the
# library of ../CMakeLists.txt: it needs neither CUDA nor torch, and GTK 4 only for windows.
cmake_minimum_required(VERSION 3.18)
project(M00NNY_Gui LANGUAGES CXX)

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
add_library(_gui MODULE ${SOURCES})
set_target_properties(_gui PROPERTIES PREFIX "" SUFFIX ".so")
# ../csrc: common/macros.h, the library's own way with the GIL
target_include_directories(_gui PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/csrc" "${CMAKE_CURRENT_SOURCE_DIR}/../csrc" "${PYTHON_INCLUDE}")
target_compile_options(_gui PRIVATE -Wall -Wextra -Wno-missing-field-initializers -Wno-cast-function-type)
target_link_libraries(_gui PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
if (APPLE)
    target_link_options(_gui PRIVATE -undefined dynamic_lookup)
endif()

find_package(PkgConfig)
if (PKG_CONFIG_FOUND)
    pkg_check_modules(GTK IMPORTED_TARGET gtk4>=4.10)
endif()
if (GTK_FOUND)
    target_compile_definitions(_gui PRIVATE LIBM00NNY_GTK)
    target_link_libraries(_gui PRIVATE PkgConfig::GTK)
    pkg_get_variable(GTK_PREFIX gtk4 prefix)
    target_compile_definitions(_gui PRIVATE "M00NNY_GTK_PREFIX=\"${GTK_PREFIX}\"")
    # a GTK outside the system's folders (Homebrew, conda) is found again when the library is loaded
    set_target_properties(_gui PROPERTIES BUILD_RPATH "${GTK_LIBRARY_DIRS}")
endif()
