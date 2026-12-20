cmake_minimum_required(VERSION 3.20)

project(force2 VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

# --- Dependencies -----------------------------------------------------------
# OpenCV: found with find_package. With vcpkg, the vcpkg.json manifest installs
# it; otherwise set OpenCV_DIR to an existing install. dnn provides NMSBoxes,
# videoio the test harness's video reading and writing.
find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn videoio)

# spdlog: an installed package (e.g. from vcpkg) if there is one, otherwise
# fetched.
find_package(spdlog CONFIG QUIET)
if(NOT spdlog_FOUND)
    message(STATUS "spdlog package not found: fetching it with FetchContent")
    FetchContent_Declare(
        spdlog
        GIT_REPOSITORY https://github.com/gabime/spdlog.git
        GIT_TAG        v1.14.1
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(spdlog)
endif()

# ONNX Runtime: point ONNXRUNTIME_ROOT (CMake variable or environment variable)
# at an extracted release from https://github.com/microsoft/onnxruntime/releases,
# the folder that holds include/ and lib/. Use the -gpu package for CUDA.
# The CMake config files inside those release archives point at folders the
# archives do not contain, so the release is located by hand instead.
set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH
    "Extracted ONNX Runtime release (the folder with include/ and lib/)")
if(NOT ONNXRUNTIME_ROOT)
    # A package with a working CMake config, such as vcpkg's onnxruntime port.
    find_package(onnxruntime CONFIG QUIET)
endif()
if(NOT TARGET onnxruntime::onnxruntime)
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS "${ONNXRUNTIME_ROOT}"
        PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session)
    find_library(ONNXRUNTIME_LIBRARY onnxruntime
        HINTS "${ONNXRUNTIME_ROOT}"
        PATH_SUFFIXES lib lib64)
    if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
        message(FATAL_ERROR
            "ONNX Runtime not found. Download a release from "
            "https://github.com/microsoft/onnxruntime/releases "
            "(onnxruntime-win-x64-gpu-<version>.zip for CUDA), extract it and configure with "
            "-DONNXRUNTIME_ROOT=<extracted folder>.")
    endif()
    add_library(onnxruntime::onnxruntime UNKNOWN IMPORTED)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
        IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")
    get_filename_component(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
    message(STATUS "ONNX Runtime: ${ONNXRUNTIME_LIBRARY}")
endif()

find_package(Threads REQUIRED)

# --- Common compiler settings -----------------------------------------------
add_library(force2_options INTERFACE)
if(WIN32)
    target_compile_definitions(force2_options INTERFACE WIN32_LEAN_AND_MEAN NOMINMAX)
endif()
if(MSVC)
    # /utf-8 is required by the fmt library bundled with spdlog.
    target_compile_options(force2_options INTERFACE /W4 /permissive- /utf-8)
else()
    target_compile_options(force2_options INTERFACE -Wall -Wextra -Wpedantic)
endif()

# --- Detector library -------------------------------------------------------
add_library(detector STATIC
    src/detection_params.cpp
    src/detection_params.hpp
    src/detector.cpp
    src/detector.hpp
    src/model_registry.cpp
    src/model_registry.hpp
    src/model_switcher.cpp
    src/model_switcher.hpp
    src/types.hpp
)
target_include_directories(detector PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(detector PUBLIC
    force2_options
    onnxruntime::onnxruntime
    ${OpenCV_LIBS}
    spdlog::spdlog
    Threads::Threads  # ModelSwitcher's worker thread
)

# --- Test harness -----------------------------------------------------------
add_executable(test_detector src/test_detector.cpp)
target_link_libraries(test_detector PRIVATE detector)

# Windows finds DLLs next to the executable. Copying ONNX Runtime's there also
# stops the loader from picking up the older onnxruntime.dll in System32.
# The CUDA provider DLLs are loaded at run time, not linked.
if(WIN32 AND ONNXRUNTIME_LIBRARY_DIR)
    file(GLOB ONNXRUNTIME_DLLS "${ONNXRUNTIME_LIBRARY_DIR}/*.dll")
    if(ONNXRUNTIME_DLLS)
        add_custom_command(TARGET test_detector POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    ${ONNXRUNTIME_DLLS} $<TARGET_FILE_DIR:test_detector>
            COMMENT "Copying ONNX Runtime DLLs next to test_detector"
        )
    endif()
endif()
