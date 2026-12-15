@echo off
cd /d "%~dp0"
if exist "app\HERIDAL_Demo.exe" (
  start "" "app\HERIDAL_Demo.exe"
) else (
  echo Extract the entire archive first. app\HERIDAL_Demo.exe is missing.
  pause
)
