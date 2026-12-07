@echo off
cd /d "%~dp0"
echo === TreeChoir: collecting trees people already saw faces in ===
py -m pip install --quiet requests
py fetch_faces.py
echo.
pause
