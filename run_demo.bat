@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv\Scripts\python.exe. Complete the Windows setup in README.md.
    popd
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m src.preview %*
set "demo_exit_code=%errorlevel%"
popd
if not "%demo_exit_code%"=="0" pause
exit /b %demo_exit_code%
