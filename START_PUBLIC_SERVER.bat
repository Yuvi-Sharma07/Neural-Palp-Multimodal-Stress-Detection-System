@echo off
cd /d "%~dp0"
echo ============================================================
echo    NEURAL PALP - PUBLIC LIVE WEBSITE LAUNCHER
echo    Saves all user data locally on this laptop in user_sessions
echo ============================================================
echo.

echo [0/2] Checking Python packages...
python -c "import torch, torchvision, flask, cv2; assert hasattr(cv2, 'CascadeClassifier')" >nul 2>&1
if errorlevel 1 (
    echo Installing / repairing packages from requirements.txt, this can take a few minutes...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Package install failed. Check that Python is installed and on PATH.
        pause
        exit /b 1
    )
)
echo [OK] Packages ready.
echo.

set "CF_EXE=cloudflared"
where cloudflared >nul 2>&1
if errorlevel 1 goto find_cf
goto start_server

:find_cf
if exist "C:\Program Files (x86)\cloudflared\cloudflared.exe" (
    set "CF_EXE=C:\Program Files (x86)\cloudflared\cloudflared.exe"
    goto start_server
)
if exist "C:\Program Files\cloudflared\cloudflared.exe" (
    set "CF_EXE=C:\Program Files\cloudflared\cloudflared.exe"
    goto start_server
)
if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\cloudflared.exe" (
    set "CF_EXE=%LOCALAPPDATA%\Microsoft\WinGet\Links\cloudflared.exe"
    goto start_server
)
echo [ERROR] cloudflared not found! Run: winget install Cloudflare.cloudflared
pause
exit /b 1

:start_server
echo [1/2] Starting Neural Palp Server in a new window...
start "Neural Palp Server" cmd /k "cd /d ""%~dp0"" && python app.py"

echo Waiting 15 seconds for models to load...
echo The first run also downloads the model file, about 50 MB.
timeout /t 15 /nobreak >nul

echo.
echo [2/2] Opening Public HTTPS Link...
echo Copy the https://xxxx.trycloudflare.com link printed below and share it!
echo Keep BOTH windows open while users test. Data saves in user_sessions\
echo.
"%CF_EXE%" tunnel --protocol http2 --edge-ip-version 4 --url http://127.0.0.1:5000
echo.
pause
