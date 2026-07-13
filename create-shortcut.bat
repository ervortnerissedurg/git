@echo off
setlocal EnableExtensions

cd /d "%~dp0"

set "ROOT=%~dp0"
set "SHORTCUT=%ROOT%Start INKSTONE.lnk"
set "TARGET=%ROOT%start.bat"
set "ICON=%ROOT%assets\INKSTONE.ico"

if not exist "%TARGET%" (
  echo [ERROR] start.bat was not found.
  pause
  exit /b 1
)

if not exist "%ICON%" (
  echo [ERROR] Icon file was not found: assets\INKSTONE.ico
  pause
  exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$wsh = New-Object -ComObject WScript.Shell; " ^
  "$s = $wsh.CreateShortcut('%SHORTCUT%'); " ^
  "$s.TargetPath = '%TARGET%'; " ^
  "$s.WorkingDirectory = '%ROOT%'; " ^
  "$s.IconLocation = '%ICON%'; " ^
  "$s.Description = 'Start INKSTONE Learning Agent'; " ^
  "$s.WindowStyle = 1; " ^
  "$s.Save()"

if errorlevel 1 (
  echo [ERROR] Failed to create shortcut.
  pause
  exit /b 1
)

echo Shortcut created:
echo %SHORTCUT%
pause
