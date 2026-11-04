@echo off
setlocal
set "p=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%p%" (
  "%p%" "%~dp0thpu.py" story --prompt "Once upon a time, a little dog" --tokens 48 --tile-attention
) else (
  py -3 "%~dp0thpu.py" story --prompt "Once upon a time, a little dog" --tokens 48 --tile-attention
)
pause
