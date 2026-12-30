@echo off
rem Slide AI companion: start it, then play a "... AI python" map and type -ai in the game chat.
rem It opens in a minimised window; close that window to stop it.
cd /d "%~dp0"
if not exist "python\Lib\site-packages\lupa" (
    call "%~dp0install.bat" nopause
    if errorlevel 1 exit /b 1
)
start "Slide AI companion" /min "%~dp0python\python.exe" piloter.py
