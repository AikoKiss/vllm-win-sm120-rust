@echo off
setlocal enabledelayedexpansion

set "REPO_ROOT=%~dp0.."
set "OUT_DIR=%REPO_ROOT%\win-sm120\rust-serve\target\release"
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo [ERROR] vcvars64.bat failed.
    exit /b 1
)

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "CUDA_SHIM=C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120\cuda-shim"
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
    echo [ERROR] CUDA 13.4 nvcc not found at %CUDA_PATH%
    exit /b 1
)

echo === Building standalone pure C-ABI aiko_kernels.dll (ZERO LibTorch, ZERO Python) ===
"%CUDA_PATH%\bin\nvcc.exe" -O3 -std=c++20 -shared --use_fast_math ^
    -DAIKO_NO_TORCH -DAIKO_KERNELS_EXPORTS -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH ^
    -Xcompiler "/MD /O2 /EHsc" ^
    -gencode arch=compute_120a,code=sm_120a ^
    -gencode arch=compute_89,code=sm_89 ^
    -gencode arch=compute_86,code=sm_86 ^
    -I"%CUDA_SHIM%" ^
    -I"%REPO_ROOT%\csrc" ^
    -I"%CUDA_PATH%\include" ^
    "%REPO_ROOT%\csrc\aiko_native\aiko_kernels.cu" ^
    -o "%OUT_DIR%\aiko_kernels.dll" ^
    -L"%CUDA_PATH%\lib\x64" -lcudart -lcublasLt

if errorlevel 1 (
    echo [ERROR] aiko_kernels.dll build FAILED!
    exit /b 1
)

echo === Verifying zero LibTorch / Python dependencies ===
dumpbin /nologo /dependents "%OUT_DIR%\aiko_kernels.dll"
echo === Built %OUT_DIR%\aiko_kernels.dll ===
exit /b 0
