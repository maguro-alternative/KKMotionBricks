@echo off
rem Start the KKMotionBricks server with the MotionBricks Python. Extra arguments go to server.py (e.g. --port 8770).
setlocal
if "%MOTIONGEN_MOTIONBRICKS%"=="" set "MOTIONGEN_MOTIONBRICKS=C:\motiongen\motionbricks"
if not exist "%MOTIONGEN_MOTIONBRICKS%\.venv\Scripts\python.exe" (
  echo MotionBricks was not found at %MOTIONGEN_MOTIONBRICKS% ^(see README.md, or set MOTIONGEN_MOTIONBRICKS^)
  exit /b 1
)
"%MOTIONGEN_MOTIONBRICKS%\.venv\Scripts\python.exe" "%~dp0server.py" %*
