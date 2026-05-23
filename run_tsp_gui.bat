@echo off
setlocal

cd /d "%~dp0"

py -3 --version >nul 2>nul
if not errorlevel 1 (
    py -3 "%~dp0tsp_hands_on.py" %*
    exit /b %errorlevel%
)

python --version >nul 2>nul
if not errorlevel 1 (
    python "%~dp0tsp_hands_on.py" %*
    exit /b %errorlevel%
)

echo Python was not found.
echo Install Python from https://www.python.org/downloads/
echo During installation, check "Add python.exe to PATH".
pause
exit /b 1

endlocal
