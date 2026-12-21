@echo off
setlocal enabledelayedexpansion
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 exit /b 1

set "RUST_REPO=C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120-rust"
set "VENV_DIR=C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120\.venv"
set "PYO3_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1"
set "LIB=C:\Users\lenha\AppData\Roaming\uv\python\cpython-3.13.18-windows-x86_64-none\libs;%LIB%"
set "PATH=%USERPROFILE%\.cargo\bin;%VENV_DIR%\Scripts;%PATH%"

if not defined RUSTFLAGS set "RUSTFLAGS=-C target-cpu=native"
echo === Building standalone pure C-ABI aiko_kernels.dll (ZERO LibTorch, ZERO Python) ===
call "%RUST_REPO%\win-sm120\build_aiko_native_kernels.bat"
if errorlevel 1 exit /b 1

echo === Building unified Rust workspace (aiko-engine-core, aiko-infer, vllm-rust-serve, aiko-py, vllm-rust-driver, vllm-cuda-rt) ===
cargo build --manifest-path "%RUST_REPO%\win-sm120\rust-serve\Cargo.toml" --workspace --release
if errorlevel 1 exit /b 1

echo === Building truenas-kv-server (release) ===
cargo build --manifest-path "%RUST_REPO%\win-sm120\truenas-kv-server\Cargo.toml" --release
if errorlevel 1 exit /b 1

echo === Installing .pyd extensions into repo and .venv ===
copy /y "%RUST_REPO%\win-sm120\rust-serve\target\release\aiko_rust_core.dll" "%RUST_REPO%\vllm\aiko_rust_core.pyd"
if errorlevel 1 exit /b 1
copy /y "%RUST_REPO%\win-sm120\rust-serve\target\release\aiko_rust_core.dll" "%VENV_DIR%\Lib\site-packages\vllm\aiko_rust_core.pyd"
if errorlevel 1 exit /b 1
copy /y "%RUST_REPO%\win-sm120\rust-serve\target\release\vllm_rust_driver.dll" "%RUST_REPO%\vllm\v1\worker\gpu\vllm_rust_driver.pyd"
if errorlevel 1 exit /b 1
copy /y "%RUST_REPO%\win-sm120\rust-serve\target\release\vllm_rust_driver.dll" "%VENV_DIR%\Lib\site-packages\vllm\v1\worker\gpu\vllm_rust_driver.pyd"
if errorlevel 1 exit /b 1
copy /y "%RUST_REPO%\win-sm120\rust-serve\target\release\vllm_cuda_rt.dll" "%RUST_REPO%\vllm\vllm_cuda_rt.dll"
copy /y "%RUST_REPO%\win-sm120\rust-serve\target\release\vllm_cuda_rt.dll" "%VENV_DIR%\Lib\site-packages\vllm\vllm_cuda_rt.dll"

echo === Build ^& install complete! ===
exit /b 0
