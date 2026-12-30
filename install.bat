@echo off
rem Slide AI: installs its private Python in the "python" folder next to this file (about 250 MB, a few minutes,
rem needs Internet once). Nothing is installed on the system; delete the folder to remove it.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install_python.ps1" %2
if errorlevel 1 (
    echo.
    echo Installation failed: see the message above.
    pause
    exit /b 1
)
if not "%1"=="nopause" pause
exit /b 0
