@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || goto failed
where ofaf >nul 2>&1
if errorlevel 1 goto local
ofaf gui --open
goto finished

:local
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 goto launcher
python -m openfurryaf_data gui --open
goto finished

:launcher
py -3 -m openfurryaf_data gui --open

:finished
if not errorlevel 1 exit /b 0
:failed
echo OpenFurryAF Launcher failed. See the error above.
echo Check Python 3.10 or newer, Pillow and NumPy, or run pip install -e . in this folder.
pause
exit /b 1
