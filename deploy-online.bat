@echo off
REM ======================================================================
REM  Put Nexus online 24/7 on Hugging Face Spaces (free, https, any device).
REM  Before running: create a free account at https://huggingface.co/join
REM  and a WRITE token at https://huggingface.co/settings/tokens
REM  Run this again any time you change the code to update the online app.
REM ======================================================================
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  echo First run: installing packages...
  python -m venv venv
  venv\Scripts\python -m pip install -r requirements.txt
)

venv\Scripts\hf.exe auth whoami >nul 2>&1
if errorlevel 1 (
  echo.
  echo Log in to Hugging Face: paste your WRITE token when asked ^(it stays hidden^).
  echo When asked "Add token as git credential?" you can answer n.
  echo.
  venv\Scripts\hf.exe auth login
)

venv\Scripts\python deploy_space.py %*
pause
