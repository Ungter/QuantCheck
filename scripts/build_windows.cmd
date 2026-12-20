@echo off
rem Reproducible Windows build of the quant check tools (phase 1).
rem   - llama.cpp at the pinned commit (cloned into third_party/ if missing)
rem   - our tools from the root CMakeLists.txt (builds tools/llama_greedy.cpp)
rem   - CUDA for sm_86 (RTX 3080 Ti), VS 2022 generator, x64, Release
rem Idempotent: safe to re-run; incremental when build\ exists.
setlocal enabledelayedexpansion
cd /d "%~dp0.."

set "LLAMA_COMMIT=e922afc6eaafefa3aafe1ef5a806643171b46841"
if not defined QUANTCHECK_CUDA_ARCH set "QUANTCHECK_CUDA_ARCH=86"
set "CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
if not defined VCVARS set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

if not exist "%VCVARS%" (
    echo error: vcvars64.bat not found at "%VCVARS%" ^(set VCVARS=^)
    exit /b 1
)
call "%VCVARS%" >nul || (echo error: vcvars64 failed & exit /b 1)

rem 1. pinned llama.cpp checkout
if not exist "third_party\llama.cpp\.git" (
    if exist "third_party\llama.cpp" (
        echo error: third_party\llama.cpp exists but is not a git checkout
        exit /b 1
    )
    git clone https://github.com/ggml-org/llama.cpp third_party\llama.cpp || (echo error: git clone failed & exit /b 1)
)
for /f %%i in ('git -C third_party\llama.cpp rev-parse HEAD') do set "HAVE_COMMIT=%%i"
if not "%HAVE_COMMIT%"=="%LLAMA_COMMIT%" (
    echo third_party\llama.cpp at %HAVE_COMMIT%, checking out pinned %LLAMA_COMMIT%
    git -C third_party\llama.cpp checkout --detach %LLAMA_COMMIT% || (echo error: checkout of pinned commit failed & exit /b 1)
)

rem 2. configure + build (llama.cpp + our tools, CUDA sm_86)
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 ^
    -DCMAKE_CUDA_ARCHITECTURES=%QUANTCHECK_CUDA_ARCH% ^
    -DCUDAToolkit_ROOT="%CUDA_ROOT%" ^
    -DGGML_CUDA=ON || (echo error: cmake configure failed & exit /b 1)

cmake --build build --config Release --parallel || (echo error: cmake build failed & exit /b 1)

if not exist "build\bin\llama_greedy.exe" (
    echo error: build\bin\llama_greedy.exe missing after build
    exit /b 1
)
if not exist "build\bin\qc_logits.exe" (
    echo error: build\bin\qc_logits.exe missing after build
    exit /b 1
)
echo Build OK: build\bin\llama_greedy.exe + build\bin\qc_logits.exe ^(llama.cpp %LLAMA_COMMIT%, CUDA sm_86^)
exit /b 0
