@echo off
rem Install MotionBricks, its models and its Python environment for the server. Arguments go to install.ps1
rem (e.g. -Target D:\motiongen). Safe to run again.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
exit /b %ERRORLEVEL%
