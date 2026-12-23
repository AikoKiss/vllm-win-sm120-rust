@echo off
setlocal enabledelayedexpansion

set "REPO_ROOT=%~dp0.."
set "OUT_DIR=%REPO_ROOT%\win-sm120\rust-serve\target\release"
set "OBJ_DIR=%OUT_DIR%\aiko_obj"
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
if not exist "%OBJ_DIR%" mkdir "%OBJ_DIR%"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo [ERROR] vcvars64.bat failed.
    exit /b 1
)

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "CUDA_SHIM=C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120\cuda-shim"
set "CUTLASS_SRC=C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120\vllm-source\.deps\cutlass-src"
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
    echo [ERROR] CUDA 13.4 nvcc not found at %CUDA_PATH%
    exit /b 1
)

set "CUTLASS_SRC_CU=%REPO_ROOT%\csrc\aiko_native\aiko_cutlass_moe_sm120.cu"
set "CUTLASS_OBJ=%OBJ_DIR%\aiko_cutlass_moe_sm120.obj"
set "REBUILD_CUTLASS=1"
if exist "%CUTLASS_OBJ%" (
    for /f %%I in ('powershell -NoProfile -Command "if ((Get-Item '%CUTLASS_OBJ%').LastWriteTimeUtc -ge (Get-Item '%CUTLASS_SRC_CU%').LastWriteTimeUtc) { 0 } else { 1 }"') do set "REBUILD_CUTLASS=%%I"
)

if "%REBUILD_CUTLASS%"=="1" (
    echo === Compiling aiko_cutlass_moe_sm120.obj (SM120a CUTLASS MXFP8xMXFP4 grouped GEMM, ZERO LibTorch^) ===
    "%CUDA_PATH%\bin\nvcc.exe" -O3 -std=c++17 -c --expt-relaxed-constexpr ^
        -DAIKO_NO_TORCH -DAIKO_KERNELS_EXPORTS -DENABLE_NVFP4_SM120=1 -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH ^
        -Xcompiler "/MD /O2 /EHsc /Zc:preprocessor /Zc:__cplusplus /bigobj" ^
        -gencode arch=compute_120a,code=sm_120a ^
        -I"%CUTLASS_SRC%\include" ^
        -I"%CUTLASS_SRC%\tools\util\include" ^
        -I"%CUDA_SHIM%" ^
        -I"%REPO_ROOT%\csrc" ^
        -I"%CUDA_PATH%\include" ^
        "%CUTLASS_SRC_CU%" ^
        -o "%CUTLASS_OBJ%"
    if errorlevel 1 (
        echo [ERROR] aiko_cutlass_moe_sm120.obj compile FAILED!
        exit /b 1
    )
) else (
    echo === Reusing up-to-date %CUTLASS_OBJ% ===
)

set "AIKO_SRC_CU=%REPO_ROOT%\csrc\aiko_native\aiko_kernels.cu"
set "AIKO_OBJ=%OBJ_DIR%\aiko_kernels.obj"
set "REBUILD_AIKO=1"
if exist "%AIKO_OBJ%" (
    for /f %%I in ('powershell -NoProfile -Command "if ((Get-Item '%AIKO_OBJ%').LastWriteTimeUtc -ge (Get-Item '%AIKO_SRC_CU%').LastWriteTimeUtc) { 0 } else { 1 }"') do set "REBUILD_AIKO=%%I"
)

if "%REBUILD_AIKO%"=="1" (
    echo === Compiling aiko_kernels.obj (SM120a/SM89/SM86 pure C-ABI kernels, ZERO LibTorch^) ===
    "%CUDA_PATH%\bin\nvcc.exe" -O3 -std=c++20 -c --use_fast_math ^
        -DAIKO_NO_TORCH -DAIKO_KERNELS_EXPORTS -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH ^
        -Xcompiler "/MD /O2 /EHsc /Zc:preprocessor /Zc:__cplusplus" ^
        -gencode arch=compute_120a,code=sm_120a ^
        -gencode arch=compute_89,code=sm_89 ^
        -gencode arch=compute_86,code=sm_86 ^
        -I"%CUDA_SHIM%" ^
        -I"%REPO_ROOT%\csrc" ^
        -I"%CUDA_PATH%\include" ^
        "%AIKO_SRC_CU%" ^
        -o "%AIKO_OBJ%"
    if errorlevel 1 (
        echo [ERROR] aiko_kernels.obj compile FAILED!
        exit /b 1
    )
) else (
    echo === Reusing up-to-date %AIKO_OBJ% ===
)

echo === Compiling dflash2_kernels.obj (DFlash-2 SM120a/SM89/SM86 pure C-ABI kernels) ===
"%CUDA_PATH%\bin\nvcc.exe" -O3 -std=c++20 -c --use_fast_math ^
    -DAIKO_NO_TORCH -DAIKO_KERNELS_EXPORTS -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH ^
    -Xcompiler "/MD /O2 /EHsc /Zc:preprocessor /Zc:__cplusplus" ^
    -gencode arch=compute_120a,code=sm_120a ^
    -gencode arch=compute_89,code=sm_89 ^
    -gencode arch=compute_86,code=sm_86 ^
    -I"%CUDA_SHIM%" ^
    -I"%REPO_ROOT%\csrc" ^
    -I"%CUDA_PATH%\include" ^
    "%REPO_ROOT%\csrc\aiko_native\dflash2_kernels.cu" ^
    -o "%OBJ_DIR%\dflash2_kernels.obj"
if errorlevel 1 (
    echo [ERROR] dflash2_kernels.obj compile FAILED!
    exit /b 1
)

echo === Compiling qwen4_kernels.obj (Qwen4-35B-A3B SM120 NVFP4 MoE, mHC, PLE, QSA) ===
"%CUDA_PATH%\bin\nvcc.exe" -O3 -std=c++20 -c --use_fast_math ^
    -DAIKO_NO_TORCH -DAIKO_KERNELS_EXPORTS -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH ^
    -Xcompiler "/MD /O2 /EHsc /Zc:preprocessor /Zc:__cplusplus" ^
    -gencode arch=compute_120a,code=sm_120a ^
    -gencode arch=compute_89,code=sm_89 ^
    -gencode arch=compute_86,code=sm_86 ^
    -I"%CUDA_SHIM%" ^
    -I"%REPO_ROOT%\csrc" ^
    -I"%CUDA_PATH%\include" ^
    "%REPO_ROOT%\csrc\aiko_native\qwen4_kernels.cu" ^
    -o "%OBJ_DIR%\qwen4_kernels.obj"
if errorlevel 1 (
    echo [ERROR] qwen4_kernels.obj compile FAILED!
    exit /b 1
)

echo === Linking standalone pure C-ABI aiko_kernels.dll ===
link.exe /nologo /DLL /OUT:"%OUT_DIR%\aiko_kernels.dll" ^
    "%OBJ_DIR%\aiko_kernels.obj" ^
    "%OBJ_DIR%\dflash2_kernels.obj" ^
    "%OBJ_DIR%\qwen4_kernels.obj" ^
    "%CUTLASS_OBJ%" ^
    /LIBPATH:"%CUDA_PATH%\lib\x64" cudart.lib cublasLt.lib
if errorlevel 1 (
    echo [ERROR] aiko_kernels.dll link FAILED!
    exit /b 1
)

echo === Verifying zero LibTorch / Python dependencies ===
dumpbin /nologo /dependents "%OUT_DIR%\aiko_kernels.dll"
echo === Built %OUT_DIR%\aiko_kernels.dll ===
exit /b 0
