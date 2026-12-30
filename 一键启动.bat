@echo off
title CCTools Launcher
rem ALL-ASCII on purpose: cmd parses .bat in ANSI/GBK codepage. UTF-8 Chinese
rem comments garble into broken syntax = window flashes and dies instantly.
rem Log every step so a flash-exit can be diagnosed from logs\launcher.log
set "LGF=%~dp0logs\launcher.log"
if not exist "%~dp0logs" mkdir "%~dp0logs"
echo [%date% %time%] launcher start > "%LGF%"
cd /d "%~dp0"
echo ============================================
echo   CCTools - environment check and launch
echo ============================================
echo [1/3] Selecting a Python with all dependencies...
echo [%time%] selecting python >> "%LGF%"
rem Pick the FIRST python on PATH that passes the dependency import check.
rem (3.12 sits first on PATH but lacks cv2; 3.13 has everything)
set "PYEXE="
set "PYDIR="
for /f "delims=" %%i in ('where python 2^>nul') do (
    if not defined PYEXE (
        "%%i" -c "import numpy,cv2,onnxruntime,comtypes,mss" >nul 2>&1
        if not errorlevel 1 (
            set "PYEXE=%%i"
            set "PYDIR=%%~dpi"
        )
    )
)
if not defined PYEXE (
    py -3.13 -c "import numpy,cv2,onnxruntime,comtypes,mss" >nul 2>&1
    if not errorlevel 1 (
        for /f "delims=" %%i in ('py -3.13 -c "import sys;print(sys.executable)"') do set "PYEXE=%%i"
        for /f "delims=" %%i in ('py -3.13 -c "import os,sys;print(os.path.dirname(sys.executable))"') do set "PYDIR=%%i"
    )
)
if not defined PYEXE goto no_ready_python
if "%PYDIR:~-1%" neq "\" set "PYDIR=%PYDIR%\"
echo Selected: %PYEXE%
echo [%time%] PYEXE=%PYEXE% >> "%LGF%"
echo [%time%] PYDIR=%PYDIR% >> "%LGF%"
goto gpu_check
:no_ready_python
echo No ready Python found. Checking plain python...
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Install Python 3.10/3.13 and enable "Add to PATH".
    echo [%time%] no python at all >> "%LGF%"
    pause
    exit /b
)
for /f "delims=" %%i in ('where python') do (
    if not defined PYEXE (
        set "PYEXE=%%i"
        set "PYDIR=%%~dpi"
    )
)
echo [ERROR] Dependencies missing, installing via Tsinghua mirror into:
echo         %PYEXE%
"%PYEXE%" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy opencv-python onnxruntime-gpu comtypes mss tensorrt
if %errorlevel% neq 0 (
    echo [ERROR] Dependency install failed. Check your network and rerun.
    echo [%time%] pip install failed >> "%LGF%"
    pause
    exit /b
)
echo Dependencies installed.
echo [%time%] pip install ok >> "%LGF%"
:gpu_check
echo [2/3] Checking NVIDIA GPU...
nvidia-smi >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARNING] NVIDIA GPU or driver not found. GPU inference is required.
    echo [%time%] nvidia-smi not found >> "%LGF%"
    pause
    exit /b
)
echo NVIDIA GPU detected
echo [3/3] Launching CCTools...
rem NEVER use bare "pythonw.exe": PATH lookup hits the FIRST python (3.12,
rem missing deps) whose pythonw exits silently with no window. Always use the
rem selected interpreter's own directory via %PYDIR%.
set "PYW=%PYDIR%pythonw.exe"
echo [%time%] PYW candidate=%PYW% >> "%LGF%"
if exist "%PYW%" (
    if not exist "%PYDIR%CCTools.exe" copy /y "%PYW%" "%PYDIR%CCTools.exe" >nul 2>&1
    if exist "%PYDIR%CCTools.exe" set "PYW=%PYDIR%CCTools.exe"
)
echo [%time%] launching %PYW% main.py >> "%LGF%"
start "" "%PYW%" main.py
rem Poll 20s and judge by the LAST check, not any transient appearance:
rem the UAC flow looks like "process appears, exits itself, (user clicks Yes),
rem elevated process appears". A crash (import error etc) leaves NO process
rem at the end - then rerun in console mode once to show the real traceback.
set /a WAITN=0
:wait_loop
timeout /t 1 /nobreak >nul 2>nul
set /a WAITN+=1
if %WAITN% lss 20 goto wait_loop
tasklist /FI "IMAGENAME eq CCTools.exe" 2>nul | find /I "CCTools.exe" >nul
if %errorlevel% equ 0 goto launched_ok
tasklist /FI "IMAGENAME eq pythonw.exe" 2>nul | find /I "pythonw.exe" >nul
if %errorlevel% equ 0 goto launched_ok
echo [%time%] no process after 20s - console fallback >> "%LGF%"
echo [ERROR] CCTools did not start within 20s. Showing the real error in console mode...
"%PYEXE%" main.py
echo.
echo If the error above is unclear, screenshot it for support.
pause
exit /b
:launched_ok
echo [%time%] process alive - launch ok >> "%LGF%"
echo CCTools is running. This window can be closed.
timeout /t 2 /nobreak >nul 2>nul
