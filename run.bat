@echo off
REM ---- FineWeb-Edu GPT : one-click local launch (Windows) ----
cd /d "%~dp0"

if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)
call venv\Scripts\activate

echo Installing dependencies (first run only, may take a few minutes)...
pip install -q -r requirements.txt

echo.
echo Starting server -- open http://127.0.0.1:5000 in your browser
echo (press Ctrl+C in this window to stop)
echo.
python app.py
pause
