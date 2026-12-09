@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run run_app.bat once first to create the Python environment.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
python train_models.py --data "data\diabetes_prediction_dataset.csv"
pause
