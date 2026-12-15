cmake_minimum_required(VERSION 3.20)
project(IMAGPersonKey VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# These are filled in by the GitHub build (see .github/workflows/build.yml).
set(FFGL_DIR        "${CMAKE_SOURCE_DIR}/third_party/ffgl"        CACHE PATH   "Resolume FFGL SDK checkout")
set(ORT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/ort/include" CACHE PATH   "ONNX Runtime headers")
set(ORT_LIB_DIR     "${CMAKE_SOURCE_DIR}/third_party/ort/lib"     CACHE PATH   "ONNX Runtime import library folder")
set(DML_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/dml/include" CACHE PATH   "DirectML headers (Windows)")
set(ORT_VERSION     "1.24.4"                                      CACHE STRING "ONNX Runtime version being bundled")
option(IPK_BUILD_TESTS "Build the desktop test programs" OFF)

find_library(ORT_LIBRARY NAMES onnxruntime PATHS "${ORT_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)

# --- AI engine + mask post-processing (no OpenGL) ---------------------------------------------
add_library(ipk_core STATIC
    src/MaskOps.h src/MaskOps.cpp
    src/MattingEngine.h src/MattingEngine.cpp
    src/Platform.h src/Platform.cpp
)
target_include_directories(ipk_core PUBLIC src "${ORT_INCLUDE_DIR}")
target_link_libraries(ipk_core PUBLIC "${ORT_LIBRARY}")
if (WIN32)
    target_include_directories(ipk_core PRIVATE "${DML_INCLUDE_DIR}")
    target_compile_definitions(ipk_core PRIVATE NOMINMAX UNICODE _UNICODE)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(ipk_core PUBLIC Threads::Threads)
endif()

# --- The FFGL plugin ----------------------------------------------------------------------------
# The plugin's manifest points Windows at our private copy of ONNX Runtime (IMAGPersonKey.Ort\)
# so it can't collide with the copy Resolume 7.28+ loads for its own AI effects.
set(IPK_ORT_ASSEMBLY_VERSION "${ORT_VERSION}.0")
configure_file(src/IMAGPersonKey.manifest.in "${CMAKE_BINARY_DIR}/IMAGPersonKey.manifest" @ONLY)

set(PLUGIN_SOURCES
    src/IMAGPersonKey.h src/IMAGPersonKey.cpp
    "${FFGL_DIR}/source/lib/FFGLSDK.cpp"
)
if (WIN32)
    list(APPEND PLUGIN_SOURCES src/plugin.def "${CMAKE_BINARY_DIR}/IMAGPersonKey.manifest")
endif()

add_library(IMAGPersonKey SHARED ${PLUGIN_SOURCES})
target_include_directories(IMAGPersonKey PRIVATE "${FFGL_DIR}/source/lib")
target_link_libraries(IMAGPersonKey PRIVATE ipk_core)

if (WIN32)
    target_include_directories(IMAGPersonKey PRIVATE "${FFGL_DIR}/deps/glew-2.1.0/include")
    target_compile_definitions(IMAGPersonKey PRIVATE GLEW_STATIC NOMINMAX WIN32 _WINDOWS _USRDLL)
    target_link_libraries(IMAGPersonKey PRIVATE
        "${FFGL_DIR}/deps/glew-2.1.0/lib/Release/x64/glew32s.lib"
        opengl32
    )
    target_link_options(IMAGPersonKey PRIVATE /MANIFEST:EMBED)
    target_compile_options(IMAGPersonKey PRIVATE /W3 /utf-8)
    target_compile_options(ipk_core PRIVATE /W3 /utf-8)
else()
    # Linux build exists only to compile-check the plugin; Resolume is Windows/macOS only.
    find_package(GLEW REQUIRED)
    find_package(OpenGL REQUIRED)
    target_link_libraries(IMAGPersonKey PRIVATE GLEW::GLEW OpenGL::GL ${CMAKE_DL_LIBS})
    set_target_properties(IMAGPersonKey PROPERTIES POSITION_INDEPENDENT_CODE ON)
    set_target_properties(ipk_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
set_target_properties(IMAGPersonKey PROPERTIES PREFIX "" OUTPUT_NAME "IMAGPersonKey")

# --- Tests ------------------------------------------------------------------------------------
if (IPK_BUILD_TESTS)
    add_executable(test_maskops tests/test_maskops.cpp)
    target_link_libraries(test_maskops PRIVATE ipk_core)
    add_executable(engine_bench tests/engine_bench.cpp)
    target_link_libraries(engine_bench PRIVATE ipk_core)
    if (NOT WIN32)
        # headless FFGL host (EGL/Mesa) that loads the real plugin binary
        add_executable(gl_host_test tests/gl_host_test.cpp)
        target_include_directories(gl_host_test PRIVATE "${FFGL_DIR}/source/lib")
        target_link_libraries(gl_host_test PRIVATE GLEW::GLEW OpenGL::GL EGL ${CMAKE_DL_LIBS})
    endif()
endif()
