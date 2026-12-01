@echo off
REM Double-click to start Nexus. Keep this window open while you use the app.
REM Your phone must be on the same Wi-Fi; open the "On your phone" address shown below.
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
  echo First run: creating the virtual environment and installing packages...
  python -m venv venv
  venv\Scripts\python -m pip install -r requirements.txt
)
venv\Scripts\python server.py --port 8000
pause
