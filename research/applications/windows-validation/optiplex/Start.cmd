@echo off
setlocal
title ThPU - Blender 5.2 OptiPlex viewport test
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0Launch.ps1"
set "testResult=%ERRORLEVEL%"
echo.
pause
exit /b %testResult%
