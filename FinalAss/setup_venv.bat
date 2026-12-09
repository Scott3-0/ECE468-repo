@echo off
rem Create .venv in this folder, install deps, run the tests.
cd /d "%~dp0"
set PY=python
where python >nul 2>nul || set PY=py
if not exist .venv (
    echo Creating .venv ...
    %PY% -m venv .venv || goto :error
)
.venv\Scripts\python -m pip install --upgrade pip || goto :error
.venv\Scripts\python -m pip install -r requirements-dev.txt || goto :error
echo.
echo Running tests ...
.venv\Scripts\python -m pytest || goto :error
echo.
echo Setup done. Use .venv\Scripts\python main.py ...
pause
exit /b 0
:error
echo.
echo Setup FAILED, see the messages above.
pause
exit /b 1
