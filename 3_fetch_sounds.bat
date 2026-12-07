@echo off
cd /d "%~dp0"
echo === TreeChoir step 3: tree sounds ===
py -m pip install --quiet requests
py fetch_sounds.py %*
echo.
pause
