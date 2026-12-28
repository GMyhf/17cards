@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
title DDZ Self-Play Trainer (large_v1 / classic_rob_v1)

set "RUN_DIR=runs/classic_large_v1"
set "CKPT_WIN=runs\classic_large_v1\ckpt_latest.pt"
set "RESUME_ARG="

if exist "%CKPT_WIN%" (
    echo [DDZ] 检测到已有存档 %CKPT_WIN%，将无缝断点续炼...
    set "RESUME_ARG=--resume runs/classic_large_v1/ckpt_latest.pt"
) else (
    echo [DDZ] 未检测到已有存档，将从 gen=0 开始新训练...
)

echo [DDZ] 提示: 可随时最小化本窗口；按一次 Ctrl+C 将在本代结束后安全存盘退出。
echo.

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

wsl.exe -d Ubuntu -u root --cd "%CD%" -- /root/.venvs/ddz/bin/python -u -m ddz.cli.train ^
    --config configs/train_default.yaml ^
    --rule classic_rob_v1 ^
    --arch large_v1 ^
    --run-dir %RUN_DIR% ^
    %RESUME_ARG% ^
    --eval-interval 200 ^
    --eval-seeds 30 ^
    --save-interval 100 ^
    --archive-interval 2000 ^
    --snapshot-interval 50 ^
    %*
set "DDZ_RESULT=%ERRORLEVEL%"
goto after_run

:run_native
"%WIN_PY%" -u -m ddz.cli.train ^
    --config configs/train_default.yaml ^
    --rule classic_rob_v1 ^
    --arch large_v1 ^
    --run-dir %RUN_DIR% ^
    %RESUME_ARG% ^
    --eval-interval 200 ^
    --eval-seeds 30 ^
    --save-interval 100 ^
    --archive-interval 2000 ^
    --snapshot-interval 50 ^
    %*
set "DDZ_RESULT=%ERRORLEVEL%"

:after_run
echo.
echo [DDZ] 训练进程已退出 (ExitCode=%DDZ_RESULT%)。
if not defined DDZ_NO_PAUSE pause
endlocal & exit /b %DDZ_RESULT%
