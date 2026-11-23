@echo off
setlocal

REM ============================================================
REM  JQ-Eval one-click stop (Windows)
REM  Double safety:
REM    1) kill the service windows spawned by start.bat (by title,
REM       including child processes)
REM    2) fallback: kill by command-line signature (covers manually
REM       started or retitled processes). Only matches jq-eval's own
REM       launch signatures - other programs are not touched.
REM ============================================================

echo stopping JQ-Eval local services...

REM ---- 1) kill by window title set in start.bat ----
for %%T in (jq-eval-backend jq-eval-worker jq-eval-frontend) do (
    taskkill /F /T /FI "WINDOWTITLE eq %%T*" >nul 2>&1
)

REM ---- 2) fallback: kill by command line signature ----
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and ($_.CommandLine -match 'uvicorn app\.main:app' -or $_.CommandLine -match 'celery_app.*worker' -or $_.CommandLine -match 'vite\.js --host') } | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }"

REM ---- verify ports released (retry up to 3 times, kill is async) ----
set REMAIN=1
set /a CHECKS=0
:check_ports
set /a CHECKS+=1
%SystemRoot%\System32\timeout.exe /t 2 /nobreak >nul
set REMAIN=0
netstat -ano | findstr /R ":8000 .*LISTENING" >nul && set REMAIN=1
netstat -ano | findstr /R ":3000 .*LISTENING" >nul && set REMAIN=1
if "%REMAIN%"=="1" if %CHECKS% lss 3 goto check_ports
if "%REMAIN%"=="1" (
    echo [!] some ports still busy - another program may own 8000/3000, check manually
) else (
    echo [OK] all services stopped ^(ports 8000/3000 released^)
)
pause
endlocal
