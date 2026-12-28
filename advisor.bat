@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
title DDZ 欢乐斗地主 AI 军师
echo [DDZ] 正在加载已验收的模型...
if /i "%~1"=="--screen" (
    title DDZ 画面识别
    echo [DDZ] 请将终端放在牌桌旁，保持游戏窗口完整可见。
) else if /i not "%~1"=="--video" (
    echo [DDZ] 0/T/10=10，X=小王，D=大王，undo=撤回，r=重新加载，exit=退出
)
echo.

rem Auto-select native Windows Python vs WSL2:
rem 1. DDZ_PYTHON pointing to a Windows executable/path -> native Windows
rem 2. DDZ_PYTHON pointing to a Linux path -> WSL2 via WSLENV
rem 3. Project-local .venv\Scripts\python.exe -> native Windows
rem 4. Otherwise WSL2 Ubuntu (or native python if WSL is unavailable / DDZ_BACKEND=native)
set "WIN_PY="
if not defined DDZ_PYTHON goto check_local_venv
if exist "%DDZ_PYTHON%" set "WIN_PY=%DDZ_PYTHON%"
if /i "%DDZ_PYTHON%"=="python" set "WIN_PY=python"
if /i "%DDZ_PYTHON:~-4%"==".exe" set "WIN_PY=%DDZ_PYTHON%"
if "%DDZ_PYTHON:~1,1%"==":" set "WIN_PY=%DDZ_PYTHON%"
goto backend_ready

:check_local_venv
if exist "%CD%\.venv\Scripts\python.exe" set "WIN_PY=%CD%\.venv\Scripts\python.exe"
if not defined WIN_PY if /i "%DDZ_BACKEND%"=="native" set "WIN_PY=python"

:backend_ready
if defined WIN_PY goto run_native
where wsl.exe >nul 2>&1
if errorlevel 1 (
    set "WIN_PY=python"
    goto run_native
)

rem WSL only receives Windows variables that are listed in WSLENV.
set "WSLENV=DDZ_PYTHON:DDZ_CHECKPOINT:%WSLENV%"
wsl.exe -d Ubuntu -u root --cd "%CD%" -- bash tools/best.sh %*
set "DDZ_RESULT=%ERRORLEVEL%"
goto after_run

:run_native
if /i not "%WIN_PY%"=="python" if not exist "%WIN_PY%" (
    echo 找不到原生 Windows Python 环境 "%WIN_PY%"。请按 README 在项目根目录创建 .venv，或修正 DDZ_PYTHON 路径。 1>&2
    set "DDZ_RESULT=1"
    goto after_run
)
set "CKPT=%DDZ_CHECKPOINT%"
if not defined CKPT set "CKPT=recommended"
if /i not "%CKPT%"=="recommended" if not exist "%CKPT%" (
    echo 没有找到指定的模型文件 "%CKPT%"，请检查路径或取消 DDZ_CHECKPOINT 设置。 1>&2
    set "DDZ_RESULT=1"
    goto after_run
)
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
"%WIN_PY%" -m ddz.cli.advisor --checkpoint "%CKPT%" %*
set "DDZ_RESULT=%ERRORLEVEL%"

:after_run
echo.
if not "%DDZ_RESULT%"=="0" echo [DDZ] 启动或运行失败，错误码 %DDZ_RESULT%。请保留上方的报错信息。
if defined DDZ_NO_PAUSE goto done
:check_args
if /i "%~1"=="--check-model" goto done
if "%~1"=="" goto wait_key
shift
goto check_args
:wait_key
pause
:done
endlocal & exit /b %DDZ_RESULT%
