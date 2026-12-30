@echo off
rem Slide AI: for a computer where the game stutters while the AIs play.
rem The game writes its state 6 to 16 times a second in Documents\Warcraft III\CustomMapData\slide_ai. Each write is
rem scanned by Windows Defender when the file is closed; on some computers that turns a 3 ms write into 30-100 ms.
rem This excludes that one folder from the scan (it only ever holds the state files). It needs administrator rights
rem (a Windows prompt opens). To undo: Windows Security, Virus and threat protection, Exclusions.
net session >nul 2>&1
if errorlevel 1 (
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)
powershell -NoProfile -Command "$d = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'Warcraft III\CustomMapData\slide_ai'; New-Item -ItemType Directory -Force $d | Out-Null; Add-MpPreference -ExclusionPath $d; attrib +I $d; Write-Host 'Excluded from antivirus scanning and from indexing:'; Write-Host $d"
echo.
pause
