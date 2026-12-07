@echo off
cd /d "%~dp0"
echo === TreeChoir interface ===
py -m pip install --quiet flask
start "" http://127.0.0.1:5050
py app.py
pause
