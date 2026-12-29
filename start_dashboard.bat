@echo off
setlocal
chcp 65001 >nul

cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_dashboard.ps1" %*

set "STATUS=%ERRORLEVEL%"
if not "%STATUS%"=="0" (
    echo.
    echo Dashboard could not start. Review the error above.
    pause
)

exit /b %STATUS%
