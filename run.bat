@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -m venv .venv
    if errorlevel 1 goto :error
)

set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set NUMEXPR_NUM_THREADS=1

echo Starting the Student Support Ticket Classifier...
echo The browser will open automatically when Flask is ready.

rem Wait for the Flask health endpoint, then open the UI in the default browser.
rem This runs in the background so the Python server can start in this window.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "$deadline=(Get-Date).AddMinutes(2); do { try { $response=Invoke-WebRequest -Uri 'http://127.0.0.1:5000/health' -UseBasicParsing -TimeoutSec 2; if ($response.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:5000'; exit 0 } } catch {}; Start-Sleep -Milliseconds 500 } while ((Get-Date) -lt $deadline)"

".venv\Scripts\python.exe" main.py
if errorlevel 1 goto :error
goto :eof

:error
echo Startup failed. Check the error above.
pause
exit /b 1
