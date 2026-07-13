@echo off
setlocal EnableExtensions

cd /d "%~dp0"
title INKSTONE Learning Agent Launcher

echo ===============================================
echo  INKSTONE Learning Agent
echo ===============================================
echo.

set "PYTHON_CMD="
set "USING_BUNDLED_PYTHON="

if exist "runtime\python\python.exe" (
  set "PYTHON_CMD="%CD%\runtime\python\python.exe""
  set "USING_BUNDLED_PYTHON=1"
)

if not defined PYTHON_CMD (
  where python >nul 2>nul
  if not errorlevel 1 (
    python --version >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python"
  )
)

if not defined PYTHON_CMD (
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3 --version >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=py -3"
  )
)

if not defined PYTHON_CMD (
  echo [ERROR] No bundled runtime was found and Python was not installed.
  echo.
  echo For sharing with others, run build-exe.bat on your computer first,
  echo then send dist\INKSTONE.exe.
  echo.
  echo For source-code development, install Python 3.10 or later:
  echo https://www.python.org/downloads/
  echo.
  pause
  exit /b 1
)

echo [1/4] Checking Python...
if defined USING_BUNDLED_PYTHON echo Using bundled Python runtime.
%PYTHON_CMD% --version
if errorlevel 1 (
  echo [ERROR] Python cannot run correctly.
  pause
  exit /b 1
)

echo.
echo [2/4] Checking backend dependencies...
%PYTHON_CMD% -c "import fastapi, uvicorn, openai, requests, yaml, pypdf, docx, tokenizers" >nul 2>nul
if errorlevel 1 (
  if defined USING_BUNDLED_PYTHON (
    echo [ERROR] Bundled Python dependencies are incomplete.
    echo Please rebuild the executable with build-exe.bat.
    pause
    exit /b 1
  )
  echo Installing backend dependencies...
  %PYTHON_CMD% -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERROR] Failed to install backend dependencies.
    echo Please check your network and try again.
    pause
    exit /b 1
  )
) else (
  echo Backend dependencies are ready.
)

echo.
echo [3/4] Checking frontend build...
if exist "frontend\dist\index.html" (
  echo frontend\dist found. Node.js is not required for normal running.
) else (
  echo frontend\dist was not found. Node.js is required to build frontend.
  where npm >nul 2>nul
  if errorlevel 1 (
    echo [ERROR] npm was not found and frontend\dist is missing.
    echo Install Node.js or use a release package that includes frontend\dist.
    echo https://nodejs.org/
    pause
    exit /b 1
  )

  pushd frontend
  if not exist "node_modules" (
    echo Installing frontend dependencies...
    call npm install
    if errorlevel 1 (
      popd
      echo [ERROR] Failed to install frontend dependencies.
      pause
      exit /b 1
    )
  )

  echo Building frontend...
  call npm run build
  if errorlevel 1 (
    popd
    echo [ERROR] Frontend build failed.
    pause
    exit /b 1
  )
  popd
)

echo.
echo [4/4] Starting server...
echo The app will open at: http://127.0.0.1:8080
echo Keep the backend window open while using the app.
echo.

netstat -ano | findstr /R /C:":8080 .*LISTENING" >nul 2>nul
if not errorlevel 1 (
  echo Port 8080 is already running. Opening the app directly...
  start http://127.0.0.1:8080
  echo.
  pause
  exit /b 0
)

start "INKSTONE Backend" cmd /k "cd /d ""%~dp0"" && set ""INKSTONE_NO_AUTO_OPEN=1"" && %PYTHON_CMD% server.py"

timeout /t 3 >nul
start http://127.0.0.1:8080

echo Started. If the browser did not open, visit:
echo http://127.0.0.1:8080
echo.
pause
