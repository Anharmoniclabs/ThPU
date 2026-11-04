@echo off
setlocal
set "p=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%p%" (
  "%p%" "%~dp0thpu.py" viewport %*
) else (
  py -3 "%~dp0thpu.py" viewport %*
)
if errorlevel 1 pause
