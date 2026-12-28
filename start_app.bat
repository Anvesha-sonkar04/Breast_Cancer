@echo off
title Breast Cancer Detection - Localhost Server
cd /d "%~dp0"

set "PYTHON_EXE=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PYTHON_EXE=%USERPROFILE%\anaconda3\python.exe"

if not exist "model\breast_cancer_model.joblib" (
    echo Training model from data\breast-cancer.csv ...
    "%PYTHON_EXE%" train_model.py
    if errorlevel 1 pause & exit /b 1
)

echo.
echo Starting web app at http://localhost:5000
echo Press Ctrl+C in this window to stop the server.
echo.
start "" "http://localhost:5000"
"%PYTHON_EXE%" app.py
pause
