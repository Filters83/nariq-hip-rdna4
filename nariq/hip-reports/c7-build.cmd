@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "ROCM_ROOT=%~dp0..\..\.venv-rocm\Lib\site-packages\_rocm_sdk_devel"
set "HIP_PATH=%ROCM_ROOT%"
set "PATH=%ROCM_ROOT%\lib\llvm\bin;%ROCM_ROOT%\bin;%PATH%"
clang++ -O3 -std=c++17 --offload-arch=gfx1201 -x hip -c "%~dp0c7-host-read.hip" -o "%~dp0c7-host-read.obj" || exit /b 2
clang++ "%~dp0c7-host-read.obj" "%ROCM_ROOT%\lib\amdhip64.lib" -o "%~dp0c7-host-read.exe" || exit /b 3
