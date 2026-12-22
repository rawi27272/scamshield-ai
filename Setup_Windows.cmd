@echo off
setlocal
cd /d "%~dp0"
echo ScamShield AI - Windows setup
echo This will check/install Python 3.12 and Git, create a local Python environment,
echo install project packages, run tests and start ScamShield AI.
echo Installers launched by Windows may request your approval.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" (
    echo.
    echo Setup stopped with an error. Keep this window open and share the error message.
    pause
)
exit /b %RESULT%
