# Quant check tools, built against the pinned llama.cpp checkout in
# third_party/llama.cpp (scripts/build_windows.cmd / scripts/build.sh clone it
# and run this). All runtime outputs (llama/ggml DLLs, llama.cpp tools, our
# tools) land flat in build/bin so build/bin/llama_greedy.exe sits next to the
# DLLs it loads. Works with MSVC, GCC/Clang on Linux and Clang on macOS.
cmake_minimum_required(VERSION 3.14)
project(quant_check_tools LANGUAGES C CXX)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
    message(FATAL_ERROR "third_party/llama.cpp is missing: run scripts/build_windows.cmd or scripts/build.sh (clones the pinned commit)")
endif()

find_package(Threads REQUIRED)

# llama.cpp's tools (llama-quantize, llama-perplexity, llama-bench, llama-cli)
# default off when llama.cpp is a subproject; we need them for the quant check.
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)

# Multi-config generators (Visual Studio) append <CONFIG> to the output dir
# unless the per-config variable is set; set all of them so every config is flat.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${_cfg} ${CMAKE_BINARY_DIR}/bin)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${_cfg} ${CMAKE_BINARY_DIR}/bin)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${_cfg} ${CMAKE_BINARY_DIR}/lib)
endforeach()

add_subdirectory(third_party/llama.cpp)

# Our tools (later phases add more targets here). Everything links the shared
# llama library, whose DLLs are written to build/bin by the block above.
add_executable(llama_greedy tools/llama_greedy.cpp)
target_include_directories(llama_greedy PRIVATE
    third_party/llama.cpp/include
    third_party/llama.cpp/ggml/include)
target_link_libraries(llama_greedy PRIVATE llama)
target_compile_features(llama_greedy PRIVATE cxx_std_17)
if(MSVC)
    target_compile_definitions(llama_greedy PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(llama_greedy PRIVATE /utf-8 /W4)
endif()
if(WIN32)
    target_link_libraries(llama_greedy PRIVATE shell32)  # CommandLineToArgvW
else()
    target_link_libraries(llama_greedy PRIVATE Threads::Threads)
endif()

add_executable(qc_logits tools/qc_logits.cpp)
target_include_directories(qc_logits PRIVATE
    third_party/llama.cpp/include
    third_party/llama.cpp/ggml/include)
target_link_libraries(qc_logits PRIVATE llama)
target_compile_features(qc_logits PRIVATE cxx_std_17)
if(MSVC)
    target_compile_definitions(qc_logits PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(qc_logits PRIVATE /utf-8 /W4)
endif()
if(WIN32)
    target_link_libraries(qc_logits PRIVATE shell32)  # CommandLineToArgvW
else()
    target_link_libraries(qc_logits PRIVATE Threads::Threads)
endif()
