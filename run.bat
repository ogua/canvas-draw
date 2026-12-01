@echo off
REM One-click start for Air Canvas on Windows: sets up on first run, then starts the web app.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install --default-timeout=120 -r requirements.txt || goto :error
)

if not exist "models_ml\hand_landmarker.task" (
    echo Downloading the MediaPipe hand model...
    if not exist models_ml mkdir models_ml
    curl -L -o models_ml\hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task || goto :error
)

".venv\Scripts\python.exe" manage.py migrate --noinput || goto :error

echo.
echo Air Canvas is starting at http://127.0.0.1:8000  (press Ctrl+C to stop)
start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" manage.py runserver
goto :eof

:error
echo.
echo Setup failed. See the messages above.
pause
