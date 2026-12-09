@echo off
rem Train, test and export the denoiser. Extra args go to main.py,
rem e.g. run_training.bat --epochs 10   or   run_training.bat --quick
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo No .venv found. Run setup_venv.bat first.
    pause
    exit /b 1
)
if not exist outputs\logs mkdir outputs\logs
set TF_CPP_MIN_LOG_LEVEL=2
powershell -NoProfile -Command "cmd /c '.venv\Scripts\python.exe -u main.py all %* 2>&1' | Tee-Object -FilePath outputs\logs\console.log"
echo.
echo Done. Log: outputs\logs\console.log
pause
