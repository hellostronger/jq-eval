@echo off
setlocal enabledelayedexpansion

REM ============================================================
REM  JQ-Eval one-click launcher (Windows)
REM  Starts backend API (8000) / Celery worker / frontend (3000),
REM  each in its own console window (close a window to stop it),
REM  then opens the browser when ready. Use stop.bat to stop all.
REM ============================================================

set ROOT=%~dp0
set BACKEND_URL=http://127.0.0.1:8000
set FRONTEND_URL=http://127.0.0.1:3000

echo ============================================
echo   JQ-Eval one-click start
echo ============================================

REM ---- precheck: python venv ----
if not exist "%ROOT%backend\.venv\Scripts\python.exe" (
    echo [X] backend\.venv not found.
    echo     Run: cd backend ^&^& python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

REM ---- precheck: frontend deps ----
if not exist "%ROOT%frontend\node_modules" (
    echo [..] frontend deps missing, running npm install ...
    pushd "%ROOT%frontend"
    call npm install --no-audit --no-fund
    popd
)

REM ---- port checks: skip services already running ----
set SKIP_BACKEND=0
set SKIP_FRONTEND=0
netstat -ano | findstr /R ":8000 .*LISTENING" >nul && (
    echo [!] port 8000 busy, skip backend ^(run stop.bat first to restart^)
    set SKIP_BACKEND=1
)
netstat -ano | findstr /R ":3000 .*LISTENING" >nul && (
    echo [!] port 3000 busy, skip frontend ^(run stop.bat first to restart^)
    set SKIP_FRONTEND=1
)

REM ---- 1. backend API ----
if "%SKIP_BACKEND%"=="0" (
    echo [1/3] starting backend API ^(window: jq-eval-backend^)...
    start "jq-eval-backend" /D "%ROOT%backend" cmd /c "set PYTHONIOENCODING=utf-8&& .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
) else (
    echo [1/3] backend already running, skip
)

REM ---- 2. celery worker (runs eval/invocation async tasks) ----
echo [2/3] starting celery worker ^(window: jq-eval-worker^)...
start "jq-eval-worker" /D "%ROOT%backend" cmd /c "set PYTHONIOENCODING=utf-8&& .venv\Scripts\celery.exe -A app.core.celery_app worker --pool=solo --loglevel=info"

REM ---- 3. frontend ----
if "%SKIP_FRONTEND%"=="0" (
    echo [3/3] starting frontend vite ^(window: jq-eval-frontend^)...
    start "jq-eval-frontend" /D "%ROOT%frontend" cmd /c "set ESBUILD_WORKER_THREADS=1&& node node_modules\vite\bin\vite.js --host 127.0.0.1 --port 3000"
) else (
    echo [3/3] frontend already running, skip
)

REM ---- health check: wait backend up to 60s ----
echo.
echo waiting for backend...
set /a TRIES=0
:wait_backend
set /a TRIES+=1
if %TRIES% gtr 30 (
    echo [X] backend not ready in 60s, check the jq-eval-backend window for errors
    pause
    exit /b 1
)
%SystemRoot%\System32\timeout.exe /t 2 /nobreak >nul
curl -s -o NUL -m 3 %BACKEND_URL%/api/v1/health >nul 2>&1
if errorlevel 1 goto wait_backend
echo [OK] backend ready: %BACKEND_URL%   ^(API docs: %BACKEND_URL%/docs^)

REM ---- health check: wait frontend up to 30s ----
set WAIT_FRONTEND=1
if "%SKIP_FRONTEND%"=="1" set WAIT_FRONTEND=0
if "%WAIT_FRONTEND%"=="1" echo waiting for frontend...
set /a TRIES=0
:wait_frontend
if "%WAIT_FRONTEND%"=="0" goto frontend_done
set /a TRIES+=1
if %TRIES% gtr 15 (
    echo [X] frontend not ready in 30s, check the jq-eval-frontend window for errors
    pause
    exit /b 1
)
%SystemRoot%\System32\timeout.exe /t 2 /nobreak >nul
curl -s -o NUL -m 3 %FRONTEND_URL% >nul 2>&1
if errorlevel 1 goto wait_frontend
:frontend_done
echo [OK] frontend ready: %FRONTEND_URL%

REM ---- open browser ----
start "" %FRONTEND_URL%

echo.
echo ============================================
echo   All ready!
echo   frontend: %FRONTEND_URL%
echo   backend:  %BACKEND_URL%   ^(docs: %BACKEND_URL%/docs^)
echo   stop all: run stop.bat ^(or close the three service windows^)
echo ============================================
echo.
echo You can close this window. Keep the three service windows open.
timeout /t 8 >nul
endlocal
