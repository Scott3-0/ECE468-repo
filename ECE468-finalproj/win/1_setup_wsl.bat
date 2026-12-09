@echo off
rem Double-click: one-time WSL setup (venv with Keras + PyTorch CUDA, dataset build).
cd /d "%~dp0.."
if not exist logs mkdir logs
wsl.exe --cd "%CD%" -e bash -lc "bash setup_wsl.sh 2>&1 | tee logs/setup.log"
pause
