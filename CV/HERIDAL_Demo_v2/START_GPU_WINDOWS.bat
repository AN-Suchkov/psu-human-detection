@echo off
cd /d "%~dp0"
if not exist ".demo-env\Scripts\python.exe" (
 echo Run SETUP_WINDOWS_GPU.bat once with internet first.
 pause
 exit /b 1
)
".demo-env\Scripts\python.exe" -X utf8 "src\demo_desktop.py"
pause
