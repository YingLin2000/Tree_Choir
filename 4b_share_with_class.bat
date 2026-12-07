@echo off
cd /d "%~dp0"
echo === TreeChoir: open to classmates on the same Wi-Fi ===
py -m pip install --quiet flask
set TREECHOIR_SHARE=1
start "" http://127.0.0.1:5050/#vote
py app.py
pause
