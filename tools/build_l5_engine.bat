@echo off
chcp 65001 >nul
title L5优化引擎编译工具
echo ============================================
echo   L5 优化引擎编译（run段更快）
echo   前提：关闭游戏 / MuMu模拟器等GPU大户
echo ============================================
cd /d "%~dp0..\"
python tools\build_l5_engine.py
echo.
pause
