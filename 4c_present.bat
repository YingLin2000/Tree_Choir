@echo off
rem Presentation mode: opens the site in its own Chrome window that is allowed to play sound
rem as soon as the page loads (normal Chrome waits for the first click).
cd /d "%~dp0"
echo === TreeChoir presentation mode ===
py -m pip install --quiet flask
set TREECHOIR_NOBROWSER=1
start "TreeChoir server" py app.py
timeout /t 3 /nobreak >nul
start "" "C:\Program Files\Google\Chrome\Application\chrome.exe" --user-data-dir="%LOCALAPPDATA%\TreeChoirChrome" --autoplay-policy=no-user-gesture-required --start-maximized --no-first-run http://127.0.0.1:5050/
