@echo off
rem Double-click: train all experiments (s=8 then s=4) in WSL on the GPU.
rem Keras 3 on the PyTorch backend.
cd /d "%~dp0.."
if not exist logs mkdir logs
wsl.exe --cd "%CD%" -e bash -lc "export KERAS_BACKEND=torch; source .venv/bin/activate && python -u scripts/run_all.py --scales 8 4 2>&1 | tee -a logs/run_all.log; echo RUN_ALL EXITED"
pause
