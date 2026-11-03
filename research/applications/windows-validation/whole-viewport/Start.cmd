@echo off
setlocal
set "pyexe=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%pyexe%" (
  "%pyexe%" "%~dp0test_viewport.py" %*
) else (
  py -3 "%~dp0test_viewport.py" %*
)
set "result=%ERRORLEVEL%"
pause
exit /b %result%
