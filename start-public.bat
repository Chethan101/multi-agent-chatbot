@echo off
REM ======================================================================
REM  Nexus - open the app to the INTERNET (mobile data, any Wi-Fi).
REM  Starts the app + a free Cloudflare "quick tunnel" and prints a public
REM  https link. Keep this window open; close it to go offline again.
REM
REM  Needs Cloudflare's free tool "cloudflared" (one-time install):
REM      winget install --id Cloudflare.cloudflared
REM  or download cloudflared-windows-amd64.exe from
REM      https://github.com/cloudflare/cloudflared/releases
REM  and save it as  bin\cloudflared.exe  in this folder.
REM
REM  SECURITY: anyone with the link can reach the app, so set APP_PASSWORD
REM  in .env (this script refuses to start without one).
REM ======================================================================
cd /d "%~dp0"

findstr /b /c:"APP_PASSWORD=" .env >nul 2>&1
if errorlevel 1 (
  echo [!] Add a line  APP_PASSWORD=something-secret  to .env first.
  pause & exit /b 1
)

set CF=
if exist bin\cloudflared.exe set CF=bin\cloudflared.exe
if not defined CF where cloudflared >nul 2>&1 && set CF=cloudflared
if not defined CF (
  echo [!] cloudflared is not installed. Run:  winget install --id Cloudflare.cloudflared
  echo     then start this file again.
  pause & exit /b 1
)

if not exist venv\Scripts\python.exe (
  echo First run: installing packages...
  python -m venv venv
  venv\Scripts\python -m pip install -r requirements.txt
)

venv\Scripts\python public.py "%CF%"
pause
