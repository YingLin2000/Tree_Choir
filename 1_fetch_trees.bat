@echo off
cd /d "%~dp0"
echo === TreeChoir: downloading tree photos from iNaturalist ===
py -m pip install --quiet requests
py fetch_inat.py %*
echo.
pause
