@echo off
rem Builds the "... AI python" copies of the maps (close Warcraft III first: it locks the maps it has open).
rem   build_maps.bat                 the maps Slide AI knows, found in Documents\Warcraft III\Maps
rem   build_maps.bat "my map.w3m"    another Max Escape Creation map (or drop the map file on this file)
cd /d "%~dp0"
if not exist "python\Lib\site-packages\lupa" (
    call "%~dp0install.bat" nopause
    if errorlevel 1 exit /b 1
)
"%~dp0python\python.exe" build_bridge_map.py %*
pause
