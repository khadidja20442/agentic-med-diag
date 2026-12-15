@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-MedGraph.ps1"
set "launcher_status=%ERRORLEVEL%"
echo.
pause
exit /b %launcher_status%
