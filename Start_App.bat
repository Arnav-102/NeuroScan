@echo off
echo Starting NeuroScan App...
echo.

:: Automatically run the python server in the background
start /B python server.py

:: Wait 2 seconds for server to start
timeout /t 2 /nobreak >nul

:: Open the default web browser to the correct address
start http://localhost:8008

echo Server is running on http://localhost:8008
echo Press any key to stop the server and close this window...
pause >nul

:: Kill the python process running on port 8008 when closing
for /f "tokens=5" %%a in ('netstat -aon ^| find ":8008" ^| find "LISTENING"') do taskkill /f /pid %%a >nul 2>&1
