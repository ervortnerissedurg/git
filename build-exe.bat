@echo off
setlocal EnableExtensions

cd /d "%~dp0"
title Build INKSTONE EXE

echo ===============================================
echo  Build INKSTONE single-file executable
echo ===============================================
echo.

set "PYTHON_CMD="
where python >nul 2>nul
if not errorlevel 1 (
  python --version >nul 2>nul
  if not errorlevel 1 set "PYTHON_CMD=python"
)

if not defined PYTHON_CMD (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3 --version >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=py -3"
  )
)

if not defined PYTHON_CMD (
  echo [ERROR] Python was not found on this build machine.
  echo Install Python 3.10 or later, then run this file again.
  echo https://www.python.org/downloads/
  echo.
  pause
  exit /b 1
)

echo [1/6] Checking Python...
%PYTHON_CMD% --version
if errorlevel 1 (
  echo [ERROR] Python cannot run correctly.
  pause
  exit /b 1
)

echo.
echo [2/6] Checking required project files...
if not exist "frontend\dist\index.html" (
  echo [ERROR] frontend\dist\index.html was not found.
  echo Build the frontend first, or use a project copy that already contains frontend\dist.
  pause
  exit /b 1
)
if not exist "data\models\bge-small-zh-v1.5-onnx\onnx\model_quantized.onnx" (
  echo [ERROR] The local ONNX embedding model was not found.
  echo Missing: data\models\bge-small-zh-v1.5-onnx\onnx\model_quantized.onnx
  pause
  exit /b 1
)

echo.
echo.
echo [3/6] Preparing isolated build environment...
if not exist ".build-venv\Scripts\python.exe" (
  %PYTHON_CMD% -m venv .build-venv
  if errorlevel 1 (
    echo [ERROR] Failed to create .build-venv.
    pause
    exit /b 1
  )
)
set "PYTHON_CMD="%CD%\.build-venv\Scripts\python.exe""
%PYTHON_CMD% -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
  echo [ERROR] Failed to prepare pip in .build-venv.
  pause
  exit /b 1
)

echo.
echo [4/6] Installing runtime dependencies...
%PYTHON_CMD% -m pip install -r requirements.txt
if errorlevel 1 (
  echo [ERROR] Failed to install runtime dependencies.
  pause
  exit /b 1
)

echo.
echo [5/6] Installing PyInstaller...
%PYTHON_CMD% -m pip install "pyinstaller>=6.10"
if errorlevel 1 (
  echo [ERROR] Failed to install PyInstaller.
  pause
  exit /b 1
)

echo.
echo [6/6] Building INKSTONE.exe...
%PYTHON_CMD% -m PyInstaller --noconfirm --clean INKSTONE.spec
if errorlevel 1 (
  echo [ERROR] EXE build failed.
  pause
  exit /b 1
)

echo.
echo Build complete:
echo %CD%\dist\INKSTONE.exe
echo.
echo Send this single EXE to another Windows computer and double-click it.
echo The app will create a data folder next to the EXE for config, profile, and knowledge-base files.
echo.
pause
