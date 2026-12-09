@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating Python virtual environment...
  py -3 -m venv .venv
  if errorlevel 1 (
    echo Could not create environment. Install Python 3.10 or newer and try again.
    pause
    exit /b 1
  )
)
call ".venv\Scripts\activate.bat"
echo Installing / checking project dependencies...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Dependency installation failed. Check your internet connection and Python installation.
  pause
  exit /b 1
)
echo Starting HealthRisk AI in your browser...
python -m streamlit run app.py
pause
