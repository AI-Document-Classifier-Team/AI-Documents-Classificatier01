@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run install_windows.bat
  pause
  exit /b 1
)
set "TESSERACT_CMD=%~dp0tools\tesseract\tesseract.exe"
set "TESSDATA_PREFIX=%~dp0tools\tesseract\tessdata"
".venv\Scripts\python.exe" run_all.py %*
if errorlevel 1 (
  echo.
  echo The project failed. Read the error above.
  pause
  exit /b 1
)
pause
