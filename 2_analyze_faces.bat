@echo off
cd /d "%~dp0"
echo === TreeChoir step 2: the machine looks for faces ===
py -m pip install --quiet "opencv-python<5" pillow numpy torch transformers
py analyze_faces.py %*
echo.
pause
