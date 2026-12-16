@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0Train.local.cmd" call "%~dp0Train.local.cmd"
if not defined VOICE_PYTHON if exist "%~dp0.venv\Scripts\python.exe" set "VOICE_PYTHON=%~dp0.venv\Scripts\python.exe"
if not defined VOICE_PYTHON for %%P in (python.exe) do set "VOICE_PYTHON=%%~$PATH:P"
if not defined SBV2_ROOT set "SBV2_ROOT=%~dp0..\Style-Bert-VITS2"
if not exist "%VOICE_PYTHON%" (
  echo Set VOICE_PYTHON to the Python executable in your JP-Extra environment.
  pause
  exit /b 1
)
for %%F in ("%VOICE_PYTHON%") do set "PY_DIR=%%~dpF"
set "PATH=%PY_DIR%;%PY_DIR%Library\bin;%PY_DIR%Scripts;%PATH%"
set "PYTHONUTF8=1"
"%VOICE_PYTHON%" engine\launch.py %*
set "CODE=%ERRORLEVEL%"
if not defined JP_NONINTERACTIVE pause
exit /b %CODE%
