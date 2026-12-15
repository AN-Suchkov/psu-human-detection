@echo off
cd /d "%~dp0"
py -3.12 -m venv .demo-env
if errorlevel 1 goto failed
".demo-env\Scripts\python.exe" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto failed
".demo-env\Scripts\python.exe" -m pip install -r requirements-demo.txt
if errorlevel 1 goto failed
echo Ready. Use START_GPU_WINDOWS.bat
pause
exit /b 0
:failed
echo Setup failed. Use START_WINDOWS.bat for the standalone CPU demo.
pause
exit /b 1
