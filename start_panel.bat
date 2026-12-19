@echo off
rem train-live self-healing launcher: restarts the panel 5s after it exits.
rem Logs go to data\server.log next to this script. Double-click to run.
cd /d "%~dp0"
if not exist data mkdir data
:loop
echo [%date% %time%] panel starting >> data\server.log
python server.py >> data\server.log 2>&1
echo [%date% %time%] panel exited (code %errorlevel%), restart in 5s >> data\server.log
timeout /t 5 /nobreak >nul
goto loop
